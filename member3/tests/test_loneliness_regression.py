"""情绪/孤独文本线索归一化固定回归集。

每次修改 loneliness.py 的线索词表、权重、排除规则或融合公式后，
必须全量通过本文件，防止为修单条样例引入整体漂移。
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from intervention_service.loneliness import assess_loneliness

FIXTURE = Path(__file__).with_name("fixtures") / "loneliness_regression.json"


def load_cases() -> list[dict]:
    with FIXTURE.open(encoding="utf-8") as fh:
        return json.load(fh)["cases"]


class LonelinessRegressionTest(unittest.TestCase):
    def test_fixture_cases(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 40, "回归集规模不应缩水")
        for case in cases:
            with self.subTest(case=case["id"], text=case["text"]):
                result = assess_loneliness(
                    case["text"],
                    voice=case.get("voice"),
                    vision=case.get("vision"),
                )
                expect = case["expect"]
                evidence = " ".join(result["evidence"])
                for key in ("text_score", "score"):
                    low, high = expect.get(f"{key}_min"), expect.get(f"{key}_max")
                    if low is not None:
                        self.assertGreaterEqual(result[key], low, f"{key} 低于下限")
                    if high is not None:
                        self.assertLessEqual(result[key], high, f"{key} 高于上限")
                if "kind" in expect:
                    self.assertEqual(result["kind"], expect["kind"])
                if "level" in expect:
                    self.assertEqual(result["level"], expect["level"])
                if "contradiction" in expect:
                    self.assertEqual(result["contradiction"], expect["contradiction"])
                if "positive_words" in expect:
                    self.assertEqual(result["positive_words"], expect["positive_words"])
                for cue in expect.get("hits", []):
                    self.assertIn(f"]:{cue}", evidence, f"应命中线索 {cue}")
                for cue in expect.get("excludes", []):
                    self.assertNotIn(f"]:{cue}", evidence, f"应排除线索 {cue}")

    def test_fixture_groups_complete(self):
        groups = {case["group"] for case in load_cases()}
        self.assertEqual(
            groups,
            {"neutral", "positive", "strong", "euphemism", "negation", "reference", "stacking", "multimodal"},
        )


if __name__ == "__main__":
    unittest.main()
