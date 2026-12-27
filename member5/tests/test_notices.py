from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from capture_service.app import create_app
from capture_service.store import StoreError
from tests.helpers import make_settings, notice_payload, stub_http


class NoticeAndFeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)

    def make_client(self, **overrides) -> TestClient:
        app = create_app(make_settings(self.data_dir, **overrides))
        return self.enterContext(TestClient(app))

    def create_notice(self, client: TestClient, notice_id: str = "n-001", **extra) -> dict:
        response = client.post("/family-notices", json=notice_payload(notice_id, **extra))
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_create_list_read_and_expired_flag(self):
        client = self.make_client()
        old = self.create_notice(client, "n-old", expires_at="2020-01-01T00:00:00+00:00")
        self.assertTrue(old["expired"])
        self.assertEqual(old["status"], "unread")
        self.assertIsNone(old["read_at"])
        self.assertIsNotNone(old["received_at"])
        self.assertEqual(old["elder_id"], "e-001")

        fresh = self.create_notice(client, "n-new", elder_id="e-002")
        self.assertFalse(fresh["expired"])

        listed = client.get("/family-notices").json()
        self.assertEqual(listed["count"], 2)
        self.assertEqual({item["notice_id"] for item in listed["notices"]}, {"n-old", "n-new"})
        for item in listed["notices"]:
            self.assertEqual(item["feedback"], [])

        filtered = client.get("/family-notices", params={"elder_id": "e-002"}).json()
        self.assertEqual(filtered["count"], 1)
        self.assertEqual(filtered["notices"][0]["notice_id"], "n-new")

        detail = client.get("/family-notices/n-old").json()
        self.assertEqual(detail["notice"]["notice_id"], "n-old")
        self.assertEqual(detail["feedback"], [])

        read = client.post("/family-notices/n-old/read")
        self.assertEqual(read.status_code, 200)
        payload = read.json()
        self.assertEqual(payload["status"], "read")
        self.assertIsNotNone(payload["read_at"])
        read_again = client.post("/family-notices/n-old/read").json()
        self.assertEqual(read_again["read_at"], payload["read_at"])

        self.assertEqual(client.get("/family-notices", params={"status": "unread"}).json()["count"], 1)
        self.assertEqual(client.get("/family-notices", params={"status": "read"}).json()["count"], 1)
        self.assertEqual(client.get("/family-notices", params={"status": "bogus"}).status_code, 422)
        self.assertEqual(client.get("/family-notices/missing").status_code, 404)
        self.assertEqual(client.post("/family-notices/missing/read").status_code, 404)

    def test_idempotency_validation_and_conflict(self):
        client = self.make_client()
        payload = notice_payload("n-dup")
        first = client.post("/family-notices", json=payload)
        self.assertEqual(first.status_code, 201)
        second = client.post("/family-notices", json=payload)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["notice_id"], "n-dup")
        self.assertEqual(second.json()["received_at"], first.json()["received_at"])

        conflict = client.post("/family-notices", json=notice_payload("n-dup", title="换一个标题"))
        self.assertEqual(conflict.status_code, 409)

        missing = notice_payload("n-missing")
        missing.pop("notice_id")
        self.assertEqual(client.post("/family-notices", json=missing).status_code, 422)

        bad_id = notice_payload("bad id!")
        self.assertEqual(client.post("/family-notices", json=bad_id).status_code, 422)

        extra = notice_payload("n-extra", unexpected=1)
        self.assertEqual(client.post("/family-notices", json=extra).status_code, 422)

        bad_level = notice_payload("n-level", level="urgent")
        self.assertEqual(client.post("/family-notices", json=bad_level).status_code, 422)

        long_title = notice_payload("n-title", title="长" * 81)
        self.assertEqual(client.post("/family-notices", json=long_title).status_code, 422)

        self.assertEqual(
            client.post("/family-notices", content=b"not json", headers={"Content-Type": "application/json"}).status_code,
            422,
        )
        oversized = notice_payload("n-big", message="x" * 20000)
        self.assertEqual(client.post("/family-notices", json=oversized).status_code, 413)

    def test_feedback_without_callback(self):
        client = self.make_client()
        self.create_notice(client, "n-001")

        first = client.post("/family-notices/n-001/feedback", json={"action": "helpful", "note": "   "})
        self.assertEqual(first.status_code, 201, first.text)
        body = first.json()
        self.assertEqual(body["feedback"]["action"], "helpful")
        self.assertIsNone(body["feedback"]["note"])
        self.assertEqual(body["feedback"]["callback"]["status"], "not_configured")
        self.assertEqual(body["notice"]["status"], "read")
        self.assertEqual(body["notice"]["feedback_count"], 1)

        second = client.post(
            "/family-notices/n-001/feedback", json={"action": "not_helpful", "note": "已经联系过了"}
        )
        self.assertEqual(second.status_code, 201)
        self.assertEqual(second.json()["feedback"]["note"], "已经联系过了")

        detail = client.get("/family-notices/n-001").json()
        self.assertEqual(len(detail["feedback"]), 2)
        self.assertEqual([item["action"] for item in detail["feedback"]], ["helpful", "not_helpful"])
        self.assertEqual(detail["notice"]["feedback_count"], 2)

        stats = client.get("/api/feedback/stats").json()
        self.assertEqual(stats["notices"], {"total": 1, "unread": 0, "read": 1})
        self.assertEqual(stats["feedback"], {"total": 2, "helpful": 1, "not_helpful": 1})
        self.assertEqual(stats["callbacks"]["not_configured"], 2)
        self.assertFalse(stats["callback_configured"])

        self.assertEqual(
            client.post("/family-notices/missing/feedback", json={"action": "helpful"}).status_code, 404
        )
        self.assertEqual(
            client.post("/family-notices/n-001/feedback", json={"action": "read"}).status_code, 422
        )
        self.assertEqual(
            client.post("/family-notices/n-001/feedback", json={"action": "helpful", "note": "长" * 201}).status_code,
            422,
        )
        self.assertEqual(
            client.post(
                "/family-notices/n-001/feedback", json={"action": "helpful", "extra": 1}
            ).status_code,
            422,
        )
        feedback_id = detail["feedback"][0]["feedback_id"]
        self.assertEqual(client.post(f"/api/feedback/{feedback_id}/callback/retry").status_code, 409)
        self.assertEqual(client.post("/api/feedback/missing/callback/retry").status_code, 404)

    def test_persistence_across_restart(self):
        with TestClient(create_app(make_settings(self.data_dir))) as client:
            self.create_notice(client, "n-persist")
            response = client.post(
                "/family-notices/n-persist/feedback", json={"action": "helpful", "note": "好"}
            )
            self.assertEqual(response.status_code, 201)
        state_file = self.data_dir / "state.json"
        self.assertTrue(state_file.exists())
        stored = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertIn("n-persist", stored["notices"])
        self.assertEqual(len(stored["feedback"]), 1)

        with TestClient(create_app(make_settings(self.data_dir))) as client:
            listed = client.get("/family-notices").json()
            self.assertEqual(listed["count"], 1)
            self.assertEqual(listed["notices"][0]["status"], "read")
            self.assertEqual(len(listed["notices"][0]["feedback"]), 1)
            self.assertEqual(listed["notices"][0]["feedback"][0]["note"], "好")
            stats = client.get("/api/feedback/stats").json()
            self.assertEqual(stats["feedback"]["total"], 1)

    def test_corrupt_state_file_is_reported(self):
        (self.data_dir / "state.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(StoreError):
            create_app(make_settings(self.data_dir))
        (self.data_dir / "state.json").write_text('{"notices": [], "feedback": {}}', encoding="utf-8")
        with self.assertRaises(StoreError):
            create_app(make_settings(self.data_dir))

    def test_callback_success(self):
        with stub_http() as (url, calls, _):
            client = self.make_client(callback_url=url)
            self.create_notice(client, "n-cb")
            response = client.post(
                "/family-notices/n-cb/feedback", json={"action": "helpful", "note": "已打电话问候"}
            )
            self.assertEqual(response.status_code, 201, response.text)
            feedback = response.json()["feedback"]
            self.assertEqual(feedback["callback"]["status"], "sent")
            self.assertEqual(feedback["callback"]["attempts"], 1)
            self.assertIsNone(feedback["callback"]["last_error"])

            self.assertEqual(len(calls), 1)
            payload = calls[0]["payload"]
            self.assertEqual(payload["event"], "family_feedback")
            self.assertEqual(payload["source"], "member5")
            self.assertEqual(payload["notice_id"], "n-cb")
            self.assertEqual(payload["feedback_id"], feedback["feedback_id"])
            self.assertEqual(payload["elder_id"], "e-001")
            self.assertEqual(payload["action"], "helpful")
            self.assertEqual(payload["note"], "已打电话问候")
            self.assertIn("created_at", payload)

            retry = client.post(f"/api/feedback/{feedback['feedback_id']}/callback/retry")
            self.assertEqual(retry.status_code, 200)
            self.assertFalse(retry.json()["retried"])
            self.assertEqual(len(calls), 1)
            stats = client.get("/api/feedback/stats").json()
            self.assertEqual(stats["callbacks"]["sent"], 1)
            self.assertEqual(stats["callbacks"]["pending"], 0)

    def test_callback_retries_until_success(self):
        with stub_http(codes=[500, 200]) as (url, calls, _):
            client = self.make_client(
                callback_url=url, callback_max_attempts=3, callback_retry_seconds=0.05
            )
            self.create_notice(client, "n-retry")
            response = client.post(
                "/family-notices/n-retry/feedback", json={"action": "not_helpful", "note": "重复了"}
            )
            self.assertEqual(response.status_code, 201, response.text)
            callback = response.json()["feedback"]["callback"]
            self.assertEqual(callback["status"], "pending")
            self.assertEqual(callback["attempts"], 1)
            self.assertIn("HTTP 500", callback["last_error"])

            deadline = time.monotonic() + 4.0
            current = callback
            while time.monotonic() < deadline:
                detail = client.get("/family-notices/n-retry").json()
                current = detail["feedback"][0]["callback"]
                if current["status"] == "sent":
                    break
                time.sleep(0.05)
            self.assertEqual(current["status"], "sent", current)
            self.assertEqual(current["attempts"], 2, current)
            self.assertIsNone(current["last_error"])
            self.assertGreaterEqual(len(calls), 2)
            stats = client.get("/api/feedback/stats").json()
            self.assertEqual(stats["callbacks"]["sent"], 1)
            self.assertEqual(stats["callbacks"]["pending"], 0)

    def test_callback_failure_and_manual_retry(self):
        codes = [500]
        with stub_http(codes=codes) as (url, calls, _):
            client = self.make_client(
                callback_url=url, callback_max_attempts=1, callback_retry_seconds=0.05
            )
            self.create_notice(client, "n-fail")
            response = client.post(
                "/family-notices/n-fail/feedback", json={"action": "helpful"}
            )
            self.assertEqual(response.status_code, 201)
            feedback = response.json()["feedback"]
            self.assertEqual(feedback["callback"]["status"], "failed")
            self.assertEqual(feedback["callback"]["attempts"], 1)
            self.assertIn("HTTP 500", feedback["callback"]["last_error"])

            time.sleep(0.15)
            self.assertEqual(len(calls), 1)  # 后台不会对已耗尽次数的记录继续重试

            failed_retry = client.post(f"/api/feedback/{feedback['feedback_id']}/callback/retry")
            self.assertEqual(failed_retry.status_code, 200)
            self.assertTrue(failed_retry.json()["retried"])
            self.assertEqual(failed_retry.json()["feedback"]["callback"]["status"], "failed")
            self.assertEqual(failed_retry.json()["feedback"]["callback"]["attempts"], 1)

            codes[:] = [200]
            ok_retry = client.post(f"/api/feedback/{feedback['feedback_id']}/callback/retry")
            self.assertEqual(ok_retry.status_code, 200)
            self.assertTrue(ok_retry.json()["retried"])
            self.assertEqual(ok_retry.json()["feedback"]["callback"]["status"], "sent")
            self.assertEqual(ok_retry.json()["feedback"]["callback"]["attempts"], 1)
            stats = client.get("/api/feedback/stats").json()
            self.assertEqual(stats["callbacks"]["sent"], 1)
            self.assertEqual(stats["callbacks"]["failed"], 0)

    def test_callback_ignores_environment_proxy(self):
        proxy = "http://127.0.0.1:1"
        env = {
            "HTTP_PROXY": proxy,
            "HTTPS_PROXY": proxy,
            "ALL_PROXY": proxy,
            "http_proxy": proxy,
            "https_proxy": proxy,
            "all_proxy": proxy,
        }
        with patch.dict(os.environ, env, clear=False):
            with stub_http() as (url, calls, _):
                client = self.make_client(callback_url=url)
                self.create_notice(client, "n-proxy")
                response = client.post(
                    "/family-notices/n-proxy/feedback", json={"action": "helpful"}
                )
                self.assertEqual(response.status_code, 201, response.text)
                self.assertEqual(response.json()["feedback"]["callback"]["status"], "sent")
                self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
