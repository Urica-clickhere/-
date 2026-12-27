"""A22 v1.1 final turns. Only the allowlisted, redacted payload enters the queues."""
import asyncio
from datetime import datetime, timezone
import json
import os
from uuid import uuid4

import httpx

SCHEMA = "1.0"
DEFAULTS = {
    "member1": ("A22_M1_DIALOGUE_URL", "http://127.0.0.1:8780/api/dialogue-text"),
    "member3": ("A22_M3_DIALOGUE_URL", "http://127.0.0.1:8781/api/dialogue-events"),
}
INTENTS = {"listen", "family", "joy", "wait", "privacy"}
RISKS = {"credential", "identity", "payment", "number", "year"}


def build_dialogue_event(text, response, *, session_id, turn_id, start_ms=None, end_ms=None):
    """Use the full local risk decision before applying the receivers' 2000-char limit."""
    intent = response["intent"]
    risk = response["risk"]
    protected = bool(risk) or intent == "privacy" or bool(response.get("private_ref"))
    return {
        "schema_version": SCHEMA, "event_id": uuid4().hex,
        "session_id": session_id, "turn_id": turn_id,
        "text": None if protected else text[:2000],
        "start_ms": start_ms, "end_ms": end_ms, "words": [],
        "text_valence": None, "text_intensity": None,
        "intent": intent if intent in INTENTS else "listen",
        "risk": [code for code in risk if code in RISKS],
        "privacy_level": "protected" if protected else "normal",
        "reply": None if protected else response["reply"][:2000],
        "is_final": True,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def _setting(name, default, limit):
    try:
        value = type(default)(os.getenv(name, default))
    except ValueError:
        return default
    return value if 0 <= value <= limit else default


class EventPublisher:
    """One bounded FIFO per receiver. A slow receiver never stalls the other or the UI."""
    def __init__(self, *, use_defaults=True):
        self.urls = {name: os.getenv(key, url if use_defaults else "").strip()
                     for name, (key, url) in DEFAULTS.items()}
        self.timeout = _setting("A22_EVENT_TIMEOUT", 2.0, 30) or 2.0
        self.retries = _setting("A22_EVENT_RETRIES", 2, 2)
        self.queues = {name: asyncio.Queue(maxsize=32) for name in self.urls}
        self.reachable = {name: None for name in self.urls}
        self.stats = {name: {"delivered": 0, "failed": 0, "dropped": 0, "retries": 0}
                      for name in self.urls}
        self.tasks = []

    async def __aenter__(self):
        if not any(self.urls.values()):
            return self
        self.client = httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                        timeout=self.timeout)
        self.tasks = [asyncio.create_task(self._worker(name))
                      for name, url in self.urls.items() if url]
        return self

    async def __aexit__(self, *_):
        if not self.tasks:
            return
        try:
            # Allow a final in-flight delivery, but never hang shutdown on an offline peer.
            async with asyncio.timeout(0.5):
                await asyncio.gather(*(queue.join() for queue in self.queues.values()))
        except TimeoutError:
            pass
        finally:
            for task in self.tasks:
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
            await self.client.aclose()
            for name, queue in self.queues.items():
                while not queue.empty():
                    queue.get_nowait()
                    queue.task_done()
                    self.stats[name]["dropped"] += 1

    def status(self):
        return {
            "dependencies": {k: {"reachable": v} for k, v in self.reachable.items()},
            "event_delivery": {k: {**self.stats[k], "configured": bool(url),
                                   "queued": self.queues[k].qsize()}
                               for k, url in self.urls.items()},
        }

    async def _worker(self, name):
        queue = self.queues[name]
        while True:
            body = await queue.get()
            try:
                success = await self._deliver(name, body)
                self.stats[name]["delivered" if success else "failed"] += 1
            except Exception:
                # Never include third-party errors, URLs, or payloads in logs.
                self.stats[name]["failed"] += 1
            finally:
                del body
                queue.task_done()

    async def _deliver(self, name, body):
        for attempt in range(self.retries + 1):
            if attempt:
                self.stats[name]["retries"] += 1
                await asyncio.sleep(0.1 * 2 ** (attempt - 1))
            try:
                async with asyncio.timeout(self.timeout):
                    response = await self.client.post(
                        self.urls[name], content=body,
                        headers={"Content-Type": "application/json; charset=utf-8"})
            except (httpx.TransportError, TimeoutError):
                self.reachable[name] = False
                continue
            self.reachable[name] = True
            if response.is_success:
                # An idempotent duplicate is a successful acknowledgement too.
                ack = response.json()
                return isinstance(ack, dict) and ack.get("ok") is True
            if response.status_code not in (408, 429) and response.status_code < 500:
                return False
        return False


def emit_dialogue_event(publisher, event):
    """Enqueue identical bytes without waiting for HTTP, including during retries."""
    body = json.dumps(event, ensure_ascii=False, allow_nan=False).encode("utf-8")
    for name, url in publisher.urls.items():
        if url:
            try:
                publisher.queues[name].put_nowait(body)
            except asyncio.QueueFull:
                publisher.stats[name]["dropped"] += 1
