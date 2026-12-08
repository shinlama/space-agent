from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.place_discovery import (
    DEFAULT_PLACE_ID, build_discovery_table, filter_places, place_label,
    preference_contributions, rank_preferences,
)
from modules.research_scoring import FACTOR_ORDER


def sample_places():
    rows = []
    for name, openness, comfort, phrases in [("a", .8, -.2, 10), ("b", .4, .6, 20), ("c", 1., None, 30)]:
        row = {"place_id": name, "source_cafe_name": name, "district": "D", "neighborhood": "N",
               "review_count": 15, "search_text": name, "place_number": len(rows) + 1}
        for f in FACTOR_ORDER:
            row[f], row[f"{f}__count"] = float("nan"), 0
        row.update({"개방성": openness, "쾌적성": comfort, "개방성__count": phrases, "쾌적성__count": phrases if comfort is not None else 0})
        rows.append(row)
    return pd.DataFrame(rows)


class PlaceDiscoveryTests(unittest.TestCase):
    def test_preference_mean_does_not_modify_research_scores(self):
        source = sample_places()
        before = source.copy(deep=True)
        ranked = rank_preferences(source, {"개방성": 2, "쾌적성": 1})
        self.assertEqual(ranked.place_id.tolist(), ["a", "b"])
        self.assertAlmostEqual(ranked.iloc[0].match_score, (2*.8-.2)/3)
        pd.testing.assert_frame_equal(source, before)

    def test_weight_scaling_invariance(self):
        source = sample_places()
        a = rank_preferences(source, {"개방성": 2, "쾌적성": 1})
        b = rank_preferences(source, {"개방성": 4, "쾌적성": 2})
        pd.testing.assert_series_equal(a.match_score, b.match_score)

    def test_missing_active_factors_excluded_but_inactive_factors_ignored(self):
        both = rank_preferences(sample_places(), {"개방성": 1, "쾌적성": 1})
        only_open = rank_preferences(sample_places(), {"개방성": 1, "쾌적성": 0})
        self.assertNotIn("c", both.place_id.tolist())
        self.assertEqual(only_open.iloc[0].place_id, "c")

    def test_zero_score_is_not_missing(self):
        source = sample_places()
        source.loc[source.place_id.eq("a"), "쾌적성"] = 0.
        ranked = rank_preferences(source, {"쾌적성": 1})
        self.assertEqual(ranked.set_index("place_id").loc["a", "match_score"], 0.)

    def test_evidence_minimum_for_every_active_factor(self):
        ranked = rank_preferences(sample_places(), {"개방성": 1, "쾌적성": 1}, min_evidence=15)
        self.assertEqual(ranked.place_id.tolist(), ["b"])

    def test_invalid_weights(self):
        for weights in ({}, {"개방성": 0}, {"개방성": -1}, {"개방성": float("nan")}, {"개방성": float("inf")}, {"unknown": 1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                rank_preferences(sample_places(), weights)

    def test_conjunctive_search(self):
        result = filter_places(sample_places(), thresholds={"개방성": .3, "쾌적성": .5}, min_evidence=5)
        self.assertEqual(result.place_id.tolist(), ["b"])
        self.assertTrue(filter_places(sample_places(), districts=["another"]).empty)
        self.assertTrue(filter_places(sample_places(), neighborhoods=["another"]).empty)
        self.assertTrue(filter_places(sample_places(), min_reviews=20).empty)

    def test_literal_case_insensitive_query(self):
        places = sample_places()
        places.loc[0, "search_text"] = "onion seongsu (a+b)"
        self.assertEqual(filter_places(places, query="ONION").place_id.tolist(), ["a"])
        self.assertEqual(filter_places(places, query="(a+b)").place_id.tolist(), ["a"])

    def test_invalid_thresholds(self):
        for thresholds in ({"unknown": 0}, {"개방성": 1.1}, {"개방성": float("nan")}):
            with self.assertRaises(ValueError):
                filter_places(sample_places(), thresholds=thresholds)

    def test_contributions_sum_to_match_index(self):
        weights = {"개방성": 2, "쾌적성": 1}
        result = rank_preferences(sample_places(), weights)
        self.assertAlmostEqual(preference_contributions(result.iloc[0], weights).Contribution.sum(), result.iloc[0].match_score)

    def test_reference_alias_and_anonymous_case(self):
        row = {"place_id": DEFAULT_PLACE_ID, "source_cafe_name": "source", "place_number": 1}
        self.assertEqual(place_label(row), "Onion Seongsu")
        self.assertEqual(place_label(row, anonymize=True), "Cafe A")

    def test_duplicate_keys_rejected(self):
        places = pd.DataFrame([{"place_id": "a", "cafe_name": "a", "source_cafe_name": "a", "district": "d", "neighborhood": "n", "address": "a", "mapped_evidence_count": 2, "mentioned_factor_count": 1}])
        factor = pd.DataFrame([{"place_id": "a", "factor": "개방성", "factor_score": 1, "mention_count": 1}] * 2)
        with self.assertRaises(ValueError):
            build_discovery_table(factor, places, pd.Series({"a": 1}))


if __name__ == "__main__":
    unittest.main()
