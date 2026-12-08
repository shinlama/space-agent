from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.place_discovery import DEFAULT_PLACE_ID
from modules.research_scoring import (
    DEFAULT_FACTOR_SCORES_PARQUET, DEFAULT_PLACE_SCORES_PARQUET, DEFAULT_SCORED_EVIDENCE_PARQUET,
    SENTIMENT_VALUES, merge_neutral_counts, normalize_sentiment_keys,
)
from modules.research_ui import factor_score_table, load_demo_data, load_scored_evidence


def sentiment_enums(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "sentiment_hint" and isinstance(item, dict) and "enum" in item:
                yield item["enum"]
            yield from sentiment_enums(item)
    elif isinstance(value, list):
        for item in value:
            yield from sentiment_enums(item)


class EvaluationDirectionTests(unittest.TestCase):
    def test_three_canonical_directions(self):
        self.assertEqual(SENTIMENT_VALUES, {"positive": 1., "neutral": 0., "negative": -1.})
        result = normalize_sentiment_keys(pd.Series(["positive", "neutral", "mixed", "negative", " MIXED "]))
        self.assertEqual(result.tolist(), ["positive", "neutral", "neutral", "negative", "neutral"])

    def test_legacy_counts_merge_once_without_mutating_source(self):
        source = pd.DataFrame({"neutral_count": [2, 0], "mixed_count": [3, 1], "factor_score": [.7, 0.]})
        original = source.copy(deep=True)
        result = merge_neutral_counts(source)
        self.assertEqual(result.neutral_count.tolist(), [5, 1])
        self.assertNotIn("mixed_count", result)
        pd.testing.assert_frame_equal(source, original)
        pd.testing.assert_frame_equal(merge_neutral_counts(result), result)

    def test_all_loaded_counts_and_scores_remain_consistent(self):
        raw = pd.read_parquet(DEFAULT_FACTOR_SCORES_PARQUET)
        factors, places = load_demo_data(str(DEFAULT_FACTOR_SCORES_PARQUET), str(DEFAULT_PLACE_SCORES_PARQUET))
        pd.testing.assert_series_equal(raw.factor_score, factors.factor_score)
        pd.testing.assert_series_equal(raw.neutral_count + raw.mixed_count, factors.neutral_count, check_names=False)
        self.assertNotIn("mixed_count", factors)
        self.assertNotIn("mixed_count", places)
        pd.testing.assert_series_equal(factors.positive_count + factors.neutral_count + factors.negative_count, factors.mention_count, check_names=False)
        self.assertEqual(int(places.mapped_evidence_count.sum()), 648463)
        display = factor_score_table(factors[factors.place_id.eq(DEFAULT_PLACE_ID)])
        self.assertNotIn("Mixed", display.columns)
        self.assertEqual(display.set_index("Factor").loc["Aesthetics", "Neutral"], 102)

    def test_current_evidence_and_exports_have_only_three_labels(self):
        raw = pd.read_parquet(DEFAULT_SCORED_EVIDENCE_PARQUET, filters=[("place_id", "=", DEFAULT_PLACE_ID)])
        current = load_scored_evidence(DEFAULT_PLACE_ID)
        self.assertEqual(len(raw), len(current))
        pd.testing.assert_series_equal(raw.sentiment_value, current.sentiment_value)
        self.assertEqual(int(current.sentiment_key.eq("neutral").sum()), int(raw.sentiment_value.eq(0).sum()))
        self.assertEqual(set(current.sentiment_label), {"Positive", "Neutral", "Negative"})
        self.assertNotIn("mixed", set(current.sentiment_key))

    def test_reference_schema_and_evidence_filter(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertEqual(app.selectbox(key="evidence_sentiment").options, ["All directions", "Positive", "Neutral", "Negative"])
        app.get("button_group")[0].set_value(["Place profile"])
        app.selectbox(key="evidence_sentiment").set_value("neutral").run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertEqual(set(app.dataframe[1].value["Evaluation direction"]), {"Neutral"})

    def test_future_json_schema_has_only_three_directions(self):
        schema = json.loads((ROOT / "schemas" / "placeness_mapping.schema.json").read_text(encoding="utf-8"))
        enums = list(sentiment_enums(schema))
        self.assertTrue(enums)
        for enum in enums:
            self.assertEqual(set(enum), {"positive", "neutral", "negative"})
        tree = ast.parse((ROOT / "scripts" / "map_factors_openai_batch.py").read_text(encoding="utf-8"))
        lists = [n for n in ast.walk(tree) if isinstance(n, ast.List) and all(isinstance(x, ast.Constant) for x in n.elts)]
        enums = [[x.value for x in n.elts] for n in lists if any(x.value == "positive" for x in n.elts)]
        self.assertTrue(enums)
        for enum in enums:
            self.assertEqual(set(enum), {"positive", "neutral", "negative"})


if __name__ == "__main__":
    unittest.main()
