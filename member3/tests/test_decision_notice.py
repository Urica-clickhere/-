"""干预决策与家属告知生成。"""
from __future__ import annotations

import unittest

from intervention_service.decision import decide
from intervention_service.notice import build_notice, make_notice_id


class DecisionNoticeTest(unittest.TestCase):
    def test_low_score_no_action(self):
        decision = decide({"score": 0.1, "kind": "other", "contradiction": False})
        self.assertFalse(decision.proactive_speak)
        self.assertFalse(decision.notify_family)
        self.assertEqual(decision.action, "none")

    def test_high_score_actions(self):
        decision = decide(
            {"score": 0.9, "kind": "missing_family", "contradiction": False},
            notice_threshold=0.68,
        )
        self.assertTrue(decision.proactive_speak)
        self.assertTrue(decision.notify_family)
        self.assertEqual(decision.action, "encourage_contact")

    def test_cooldown(self):
        decision = decide(
            {"score": 0.9, "kind": "low_mood", "contradiction": False},
            last_notice_at="2026-12-21T12:00:00+00:00",
            now=__import__("datetime").datetime(2026, 12, 21, 12, 10, tzinfo=__import__("datetime").timezone.utc),
            cooldown_seconds=1800,
        )
        self.assertTrue(decision.proactive_speak)
        self.assertFalse(decision.notify_family)
        self.assertIn("冷却", decision.reason)

    def test_risk_suppresses(self):
        decision = decide({"score": 0.9, "kind": "low_mood", "contradiction": False}, risk="privacy")
        self.assertFalse(decision.proactive_speak)
        self.assertFalse(decision.notify_family)

    def test_notice_payload_contract(self):
        notice = build_notice(
            {"score": 0.9, "kind": "missing_family", "contradiction": False},
            elder_id="elder-001",
            now=__import__("datetime").datetime(2026, 12, 21, 12, 0, tzinfo=__import__("datetime").timezone.utc),
        )
        required = {"notice_id", "elder_id", "kind", "level", "title", "message", "suggested_action", "created_at", "expires_at", "source"}
        self.assertTrue(required.issubset(notice))
        self.assertEqual(notice["elder_id"], "elder-001")
        self.assertEqual(notice["level"], "high")
        self.assertEqual(notice["source"], "member3")
        self.assertLessEqual(len(notice["message"]), 500)
        self.assertLessEqual(len(notice["title"]), 80)
        self.assertIn("想", notice["message"])

    def test_notice_id_stable(self):
        self.assertEqual(make_notice_id("e1", "loneliness", "2026-12-21T12:30:00+00:00"),
                         make_notice_id("e1", "loneliness", "2026-12-21T12:59:00+00:00"))
        self.assertNotEqual(make_notice_id("e1", "loneliness", "2026-12-21T12:00:00+00:00"),
                            make_notice_id("e1", "loneliness", "2026-12-21T13:00:00+00:00"))


if __name__ == "__main__":
    unittest.main()
