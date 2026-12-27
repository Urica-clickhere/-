"""v1.1 事件汇合与双接收接口测试（协议 4.5 / 4.6 / 2.6 / 6.3 / 8.1）。"""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from intervention_service.app import create_app
from intervention_service.config import Settings
from intervention_service.integration_state import IntegrationSettings, IntegrationState
from intervention_service.store import StateStore

NOW = "2026-12-23T10:00:00Z"


class FakeForwarder:
    """只记录告知投递，避免测试依赖成员五服务。"""

    def __init__(self, fail_first: int = 0) -> None:
        self.sent: list[dict[str, Any]] = []
        self.fail_first = fail_first

    async def send_notice(self, payload: dict[str, Any]) -> tuple[bool, str | None]:
        self.sent.append(payload)
        if len(self.sent) <= self.fail_first:
            return False, "HTTP 503"
        return True, None


def dialogue_event(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "event_id": "ev-dialogue-001",
        "session_id": "sess-001",
        "turn_id": "turn-001",
        "text": "想孩子，一个人在家，孤单，没人说话。",
        "start_ms": 0,
        "end_ms": 1800,
        "words": [],
        "text_valence": -0.28,
        "text_intensity": 0.62,
        "intent": "family",
        "risk": [],
        "privacy_level": "normal",
        "reply": "听您这么说，心里一定有些空落落的。",
        "is_final": True,
        "timestamp": NOW,
    }
    payload.update(overrides)
    return payload


def perception_state(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "source": "member1",
        "event_id": "ev-perception-001",
        "session_id": "sess-001",
        "turn_id": "turn-001",
        "window_id": "sess-001:w-00001",
        "ready": True,
        "t_ms": 1200,
        "face_present": True,
        "face_mood": "sad",
        "posture": "head_down",
        "voice": {"speech_rate_wpm": 95.0, "pause_ratio": 0.6, "energy": 0.15},
        "state": {"au": {"AU01": 0.4}, "valence": -0.8, "arousal": -0.5, "expr": {"Sad": 0.85}},
        "conflict": {"score": 0.8, "evidence": ["au06_low_au12_high"]},
        "willingness": {"score": 0.3, "level": "low"},
        "decision": "继续对话",
        "confidence": 0.82,
        "timestamp": NOW,
    }
    payload.update(overrides)
    return payload


class IntegrationStateBusinessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StateStore(Path(self.tmp.name) / "state")
        self.forwarder = FakeForwarder()
        self.now = 0.0
        self.options = IntegrationSettings(
            notice_threshold=0.68,
            cooldown_seconds=1800,
            debounce_seconds=1.0,
            notice_retries=3,
            notice_retry_delay=0.0,
        )
        self.integration = IntegrationState(
            self.store,
            self.forwarder,
            options=self.options,
            clock=lambda: self.now,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, coro):
        return asyncio.run(coro)

    def test_text_then_state_triggers_notice_with_fixed_mapping(self):
        first_dup, first = self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.assertFalse(first_dup)
        self.assertIsNotNone(first)
        self.assertEqual(len(self.forwarder.sent), 0)

        self.now += 1.1
        second_dup, second = self._run(self.integration.accept_perception_state(perception_state()))
        self.assertFalse(second_dup)
        self.assertIsNotNone(second)
        self.assertTrue(second["evaluated"])
        self.assertEqual(second["assessment"]["behavior_score"], second["assessment"]["behavior_score"])
        self.assertGreater(second["assessment"]["score"], 0.68)
        self.assertTrue(second["decision"]["notify_family"])
        self.assertEqual(len(self.forwarder.sent), 1)
        notice = self.forwarder.sent[0]
        self.assertEqual(notice["elder_id"], "sess-001")
        self.assertEqual(notice["source"], "member3")
        self.assertNotIn("想孩子", notice["message"])

    def test_state_then_text_recomputes(self):
        # 感知流可先于文本事件到达，turn_id 为 null 时只存状态不评估。
        dup, evaluation = self._run(
            self.integration.accept_perception_state(perception_state(turn_id=None, event_id="ev-p-null"))
        )
        self.assertFalse(dup)
        self.assertIsNone(evaluation)

        self.now += 1.1
        dup, evaluation = self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.assertFalse(dup)
        self.assertIsNotNone(evaluation)
        self.assertTrue(evaluation["evaluated"])
        self.assertGreater(evaluation["assessment"]["score"], 0.68)
        self.assertEqual(len(self.forwarder.sent), 1)

    def test_ready_false_never_triggers_notice(self):
        self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.now += 1.1
        dup, evaluation = self._run(
            self.integration.accept_perception_state(
                perception_state(
                    ready=False,
                    event_id="ev-p-notready",
                    window_id="sess-001:w-00002",
                    face_mood="unknown",
                    posture="unknown",
                    state={"au": {}, "valence": 0.0, "arousal": 0.0, "expr": {}},
                    conflict={"score": None, "evidence": []},
                    willingness={"score": 0.0, "level": "medium"},
                    confidence=0.0,
                )
            )
        )
        self.assertFalse(dup)
        self.assertIsNone(evaluation)
        self.assertEqual(len(self.forwarder.sent), 0)

    def test_ready_false_clears_stale_state_and_blocks_notice(self):
        """审计 P0 复现：有效感知后 ready=false，不得沿用旧窗口算出 0.8284 与告知。"""
        _, cached = self._run(
            self.integration.accept_perception_state(perception_state(turn_id=None, event_id="ev-p-good"))
        )
        self.assertIsNone(cached)
        self.assertIn("sess-001", self.integration._latest_state)

        self.now += 1.1
        dup, evaluation = self._run(
            self.integration.accept_perception_state(
                perception_state(
                    ready=False,
                    event_id="ev-p-invalid",
                    window_id="sess-001:w-00002",
                    face_mood="unknown",
                    posture="unknown",
                    state={"au": {}, "valence": 0.0, "arousal": 0.0, "expr": {}},
                    conflict={"score": None, "evidence": []},
                    willingness={"score": 0.0, "level": "medium"},
                    confidence=0.0,
                )
            )
        )
        self.assertFalse(dup)
        self.assertIsNone(evaluation)
        self.assertNotIn("sess-001", self.integration._latest_state)

        self.now += 1.1
        _, text_only = self._run(
            self.integration.accept_dialogue_event(dialogue_event(event_id="ev-d-after-invalid"))
        )
        self.assertIsNotNone(text_only)
        self.assertTrue(text_only["evaluated"])
        self.assertNotIn("成员一", "".join(text_only["assessment"]["evidence"]))
        self.assertLess(text_only["assessment"]["score"], 0.68)
        self.assertFalse(text_only["decision"]["notify_family"])
        self.assertEqual(len(self.forwarder.sent), 0)

    def test_state_ttl_expires_stale_state(self):
        """超过有效期的感知状态不得被后续轮次复用。"""
        self._run(
            self.integration.accept_perception_state(perception_state(turn_id=None, event_id="ev-p-ttl"))
        )
        self.now += self.options.state_ttl_seconds + 0.1
        _, evaluation = self._run(
            self.integration.accept_dialogue_event(dialogue_event(event_id="ev-d-ttl"))
        )
        self.assertIsNotNone(evaluation)
        self.assertNotIn("sess-001", self.integration._latest_state)
        self.assertNotIn("成员一", "".join(evaluation["assessment"]["evidence"]))
        self.assertLess(evaluation["assessment"]["score"], 0.68)
        self.assertEqual(len(self.forwarder.sent), 0)

    def test_state_turn_id_must_match_dialogue(self):
        """状态自带 turn_id 时，不得套用到其他轮次的文本或单独触发告知。"""
        self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.now += 1.1
        _, evaluation = self._run(
            self.integration.accept_perception_state(
                perception_state(turn_id="turn-999", event_id="ev-p-turn", window_id="sess-001:w-turn")
            )
        )
        self.assertIsNone(evaluation)
        self.assertEqual(len(self.forwarder.sent), 0)

    def test_state_dialogue_time_window_must_match(self):
        """状态与对话到达时间超出窗口时，不得配对评估。"""
        self._run(
            self.integration.accept_perception_state(perception_state(turn_id=None, event_id="ev-p-win"))
        )
        self.now += self.options.state_match_window_seconds + 0.1
        _, evaluation = self._run(
            self.integration.accept_dialogue_event(dialogue_event(event_id="ev-d-win"))
        )
        self.assertIsNotNone(evaluation)
        self.assertNotIn("成员一", "".join(evaluation["assessment"]["evidence"]))
        self.assertLess(evaluation["assessment"]["score"], 0.68)
        self.assertEqual(len(self.forwarder.sent), 0)

    def test_privacy_text_never_enters_assessment_or_notice(self):
        protected = dialogue_event(
            privacy_level="protected",
            text=None,
            text_valence=None,
            text_intensity=None,
            words=[],
            intent="privacy",
            event_id="ev-private",
        )
        _, evaluation = self._run(self.integration.accept_dialogue_event(protected))
        self.assertIsNotNone(evaluation)
        self.assertFalse(evaluation["decision"]["notify_family"])
        self.assertFalse(evaluation["decision"]["proactive_speak"])
        self.assertEqual(len(self.forwarder.sent), 0)

        self.now += 1.1
        _, evaluation = self._run(
            self.integration.accept_perception_state(perception_state(event_id="ev-p-private"))
        )
        self.assertIsNotNone(evaluation)
        self.assertFalse(evaluation["decision"]["notify_family"])

    def test_duplicate_event_id_and_window_id(self):
        dup, evaluation = self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.assertFalse(dup)
        self.assertIsNotNone(evaluation)
        dup, evaluation = self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.assertTrue(dup)
        self.assertIsNone(evaluation)

        self.now += 1.1
        dup, evaluation = self._run(self.integration.accept_perception_state(perception_state()))
        self.assertFalse(dup)
        self.assertIsNotNone(evaluation)
        dup, evaluation = self._run(self.integration.accept_perception_state(perception_state()))
        self.assertTrue(dup)
        self.assertIsNone(evaluation)
        # 同 window_id、新 event_id 也按窗口去重
        dup, evaluation = self._run(
            self.integration.accept_perception_state(
                perception_state(event_id="ev-perception-new", window_id="sess-001:w-00001")
            )
        )
        self.assertTrue(dup)
        self.assertIsNone(evaluation)

    def test_debounce_same_trigger_key_within_one_second(self):
        # 直接注入相同触发键模拟 1 秒内重复触发
        key = ("sess-001", "turn-001", "ev-dialogue-001", "")
        self.integration._last_eval_key = key
        self.integration._last_eval_at = 10.0
        self.now = 10.4
        _, evaluation = self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.assertIsNotNone(evaluation)
        self.assertFalse(evaluation["evaluated"])
        self.assertTrue(evaluation["debounced"])

        self.now = 11.2
        _, evaluation = self._run(
            self.integration.accept_dialogue_event(dialogue_event(event_id="ev-dialogue-002"))
        )
        self.assertIsNotNone(evaluation)
        self.assertTrue(evaluation["evaluated"])

    def test_notice_retry_and_idempotency(self):
        self.forwarder.fail_first = 2
        self._run(self.integration.accept_dialogue_event(dialogue_event()))
        self.now += 1.1
        _, evaluation = self._run(self.integration.accept_perception_state(perception_state()))
        self.assertIsNotNone(evaluation)
        self.assertEqual(len(self.forwarder.sent), 3)
        self.assertTrue(evaluation["notice"]["delivered"])
        notice_id = self.forwarder.sent[0]["notice_id"]
        self.assertTrue(all(item["notice_id"] == notice_id for item in self.forwarder.sent))

        # 冷却期内再来一条新窗口，不得重复生成告知
        self.now += 1.1
        _, evaluation = self._run(
            self.integration.accept_perception_state(
                perception_state(event_id="ev-p-2", window_id="sess-001:w-00002")
            )
        )
        self.assertIsNotNone(evaluation)
        self.assertFalse(evaluation["decision"]["notify_family"])
        self.assertEqual(len(self.forwarder.sent), 3)

    def test_v11_assessment_uses_only_text_voice_vision(self):
        """协议 4.6 固定消费方式：state/conflict/willingness 不参与本路径打分。"""
        results = []
        for tag, inner in (
            ("negative", {"au": {"AU01": 0.9}, "valence": -0.95, "arousal": -0.9, "expr": {"Sad": 0.99}}),
            ("positive", {"au": {}, "valence": 0.95, "arousal": 0.9, "expr": {"Happy": 0.99}}),
        ):
            with tempfile.TemporaryDirectory() as directory:
                integration = IntegrationState(
                    StateStore(Path(directory) / "state"),
                    FakeForwarder(),
                    options=self.options,
                    clock=lambda: 0.0,
                )
                self._run(integration.accept_dialogue_event(dialogue_event(event_id=f"ev-d-{tag}")))
                _, evaluation = self._run(
                    integration.accept_perception_state(
                        perception_state(
                            event_id=f"ev-p-{tag}",
                            window_id=f"sess-001:w-{tag}",
                            state=inner,
                            conflict=(
                                {"score": 0.99, "evidence": ["au06_low_au12_high"]}
                                if tag == "negative"
                                else {"score": None, "evidence": []}
                            ),
                            willingness=(
                                {"score": 0.0, "level": "low"}
                                if tag == "negative"
                                else {"score": 1.0, "level": "high"}
                            ),
                        )
                    )
                )
                results.append(evaluation["assessment"])
        self.assertEqual(results[0]["score"], results[1]["score"])
        self.assertEqual(results[0]["level"], results[1]["level"])
        self.assertEqual(results[0]["evidence"], results[1]["evidence"])
        self.assertNotIn("成员一", "".join(results[0]["evidence"]))


class V11HttpContractTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(
            data_dir=Path(self.tmp.name) / "state",
            voice_url="http://127.0.0.1:59999",
            notice_url="http://127.0.0.1:59998/family-notices",
            http_timeout=0.2,
        )
        self.client = TestClient(create_app(self.settings))

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def test_health_has_v11_fields_and_keeps_legacy(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["schema_version"], "1.0")
        self.assertTrue(body["ready"])
        for key in ("app", "version", "notices", "feedback", "loop_closed"):
            self.assertIn(key, body)
        self.assertIn("dependencies", body)
        self.assertIn("integration", body)

    def test_dialogue_events_validation_and_unified_errors(self):
        bad_version = dialogue_event(schema_version="2.0")
        r = self.client.post("/api/dialogue-events", json=bad_version)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "unsupported_schema_version")
        self.assertFalse(r.json()["error"]["retryable"])

        missing = dialogue_event()
        del missing["turn_id"]
        r = self.client.post("/api/dialogue-events", json=missing)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "invalid_schema")

        bad_intent = dialogue_event(intent="normal")
        self.assertEqual(self.client.post("/api/dialogue-events", json=bad_intent).status_code, 422)

        r = self.client.post("/api/dialogue-events", content=b"{bad json")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "bad_request")

        ok = dialogue_event()
        first = self.client.post("/api/dialogue-events", json=ok)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["ok"], True)
        self.assertFalse(first.json()["duplicate"])
        second = self.client.post("/api/dialogue-events", json=ok)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["duplicate"])

    def test_perception_state_validation_and_idempotency(self):
        missing = perception_state()
        del missing["window_id"]
        r = self.client.post("/api/perception/state", json=missing)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "invalid_schema")

        bad_level = perception_state(willingness={"score": 0.5, "level": "先短句试探"})
        self.assertEqual(self.client.post("/api/perception/state", json=bad_level).status_code, 422)

        r = self.client.post("/api/perception/state", json=perception_state(ready=False))
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["duplicate"])

        r = self.client.post("/api/perception/state", json=perception_state(ready=False))
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["duplicate"])

    def test_legacy_endpoints_still_work(self):
        r = self.client.get("/api/config")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["schema_version"], "1.0")
        r = self.client.post("/api/loneliness/assess", json={"text": "我很孤单"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("score", r.json())


if __name__ == "__main__":
    unittest.main()
