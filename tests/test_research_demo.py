from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.place_discovery import DEFAULT_PLACE_ID, FACTOR_LABELS, PREFERENCE_PROFILES, filter_places, rank_preferences
from modules.research_scoring import (
    DEFAULT_FACTOR_SCORES_PARQUET, DEFAULT_MAPPING_CSV, DEFAULT_PLACE_SCORES_PARQUET,
    DEFAULT_SCORED_EVIDENCE_PARQUET, FACTOR_ORDER, complete_factor_table, compute_factor_scores, score_mapped_evidence,
)
from modules.research_ui import factor_profile_svg, load_demo_data, load_place_index, result_labels, result_table


class ResearchDatasetTests(unittest.TestCase):
    def test_confirmed_dataset_and_phrase_means(self):
        self.assertEqual(DEFAULT_MAPPING_CSV.parent.name, "openai_batch_full_gpt54nano_v6")
        summary = json.loads((DEFAULT_SCORED_EVIDENCE_PARQUET.parent / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["model"], "gpt-5.4-nano")
        evidence = pd.read_parquet(DEFAULT_SCORED_EVIDENCE_PARQUET, columns=["place_id", "review_index", "factor", "sentiment_value"])
        self.assertEqual((len(evidence), evidence.review_index.nunique(), evidence.place_id.nunique()), (648463, 263888, 10978))
        self.assertEqual(summary["factor_counts"], evidence.factor.value_counts().to_dict())
        expected = evidence.groupby(["place_id", "factor"])["sentiment_value"].mean()
        actual = pd.read_parquet(DEFAULT_FACTOR_SCORES_PARQUET).set_index(["place_id", "factor"])["factor_score"]
        pd.testing.assert_series_equal(expected.sort_index(), actual.sort_index(), check_names=False, check_dtype=False)

    def test_onion_matches_manuscript_table(self):
        factors = pd.read_parquet(DEFAULT_FACTOR_SCORES_PARQUET)
        onion = factors[factors.place_id.eq(DEFAULT_PLACE_ID)].set_index("factor")
        expected = {"심미성": (890, .753), "개방성": (232, .720), "감각적 경험": (86, .081),
                    "접근성": (173, -.104), "쾌적성": (384, -.349), "활동성": (520, .056),
                    "상호작용성": (192, .464), "상징성": (548, .721), "기억 및 선호": (446, .504), "지역 정체성": (121, .446)}
        for factor, (count, value) in expected.items():
            self.assertEqual(onion.loc[factor, "mention_count"], count)
            self.assertEqual(round(onion.loc[factor, "factor_score"], 3), value)
        self.assertEqual(int(onion.mention_count.sum()), 3592)
        evidence = pd.read_parquet(DEFAULT_SCORED_EVIDENCE_PARQUET, filters=[("place_id", "=", DEFAULT_PLACE_ID)])
        self.assertEqual(evidence.review_index.nunique(), 1172)

    def test_neutral_and_unmapped_with_historical_labels(self):
        mapping = pd.DataFrame([
            {"place_id": "sample", "cafe_name": "sample", "source_cafe_name": "sample", "district": "sample",
             "neighborhood": "sample", "address": "sample", "factor": "개방성", "sentiment_hint": label,
             "confidence": 1.0, "evidence": label, "sentence": label, "reason": "", "review_text": label}
            for label in ["positive", "negative", "neutral", "mixed"]
        ])
        factors = compute_factor_scores(score_mapped_evidence(mapping))
        table = complete_factor_table(factors, "sample").set_index("factor")
        self.assertEqual(table.loc["개방성", "factor_score"], 0)
        self.assertEqual(table.loc["개방성", "mention_count"], 4)
        self.assertEqual(table.loc["개방성", "neutral_count"], 2)
        self.assertNotIn("mixed_count", table.columns)
        self.assertTrue(pd.isna(table.loc["지역 정체성", "factor_score"]))
        self.assertEqual(table.loc["지역 정체성", "mention_count"], 0)
        svg = factor_profile_svg(table.reset_index(), "A & B").decode()
        self.assertIn("A &amp; B", svg)
        self.assertIn("Not available", svg)
        self.assertIn("+0.000", svg)

    def test_loader_discards_legacy_composites(self):
        with tempfile.TemporaryDirectory() as folder:
            f, p = Path(folder) / "factor.parquet", Path(folder) / "place.parquet"
            pd.DataFrame([{"factor_score": .75, "mention_share": .1, "weighted_score": .075}]).to_parquet(f)
            pd.DataFrame([{"mapped_evidence_count": 4, "placeness_score": .075, "mean_factor_score": .75}]).to_parquet(p)
            factors, places = load_demo_data.__wrapped__(str(f), str(p))
            self.assertEqual(list(factors.columns), ["factor_score"])
            self.assertEqual(list(places.columns), ["mapped_evidence_count"])


class ResearchInterfaceTests(unittest.TestCase):
    def app(self, view="profile"):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.query_params["view"] = view
        app.run()
        self.clean(app)
        return app

    def clean(self, app):
        self.assertFalse(app.exception, [e.message for e in app.exception])
        # Streamlit 1.48's test serializer expects a list even for single-selection segments.
        groups = app.get("button_group")
        if groups and isinstance(groups[0].value, str):
            groups[0].set_value([groups[0].value])

    def switch(self, app, view):
        app.get("button_group")[0].set_value([view]).run()
        self.clean(app)

    def test_default_is_onion_english_profile(self):
        app = self.app()
        self.assertEqual(app.selectbox(key="sidebar_place").value, DEFAULT_PLACE_ID)
        self.assertEqual(app.selectbox(key="sidebar_district").value, "성동구")
        self.assertIn("Onion Seongsu", [v.value for v in app.subheader])
        self.assertEqual([m.value for m in app.metric[:3]], ["1,172", "3,592", "10 / 10"])
        table = app.dataframe[0].value.set_index("Factor")
        self.assertEqual(len(table), 10)
        self.assertAlmostEqual(table.loc["Aesthetics", "Factor score"], 670/890)
        app.toggle(key="anonymize").set_value(True).run()
        self.clean(app)
        self.assertIn("Cafe A", [v.value for v in app.subheader])

    def test_deep_link_and_district_change(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.query_params["place"] = "MA0101202307A0064816"
        app.run()
        self.clean(app)
        self.assertEqual(app.selectbox(key="sidebar_place").value, "MA0101202307A0064816")
        app.selectbox(key="sidebar_district").set_value("강남구").run()
        self.clean(app)
        self.assertEqual(app.selectbox(key="sidebar_district").value, "강남구")

    def test_search_filters_and_open_profile(self):
        app = self.app("search")
        app.multiselect(key="search_factors").set_value([]).run()
        self.clean(app)
        app.text_input(key="search_name").set_value("Onion Seongsu").run()
        self.clean(app)
        self.assertEqual(len(app.dataframe[0].value), 1)
        self.assertEqual(app.selectbox(key="search_result").value, DEFAULT_PLACE_ID)
        app.button(key="search_result_open").click().run()
        self.clean(app)
        self.assertIn("Onion Seongsu", [v.value for v in app.subheader])

    def test_matching_priorities_and_persistence(self):
        app = self.app("matching")
        self.assertNotIn("Match index", app.dataframe[0].value)
        app.selectbox(key="preference_preset").set_value("Local character and meaning").run()
        self.clean(app)
        expected = PREFERENCE_PROFILES["Local character and meaning"]
        for factor in FACTOR_ORDER:
            self.assertEqual(app.slider(key=f"priority_{factor}").value, expected.get(factor, 0))
        app.slider(key="priority_지역 정체성").set_value(5).run()
        self.clean(app)
        self.assertEqual(app.selectbox(key="preference_preset").value, "Custom priorities")
        self.switch(app, "Place profile")
        self.switch(app, "Preference matching")
        self.assertEqual(app.slider(key="priority_지역 정체성").value, 5)

    def test_matching_anonymization_preserves_ranking_and_selection(self):
        app = self.app("matching")
        original = app.dataframe[0].value.copy()
        selected_id = app.selectbox(key="match_result").value
        original_options = app.selectbox(key="match_result").options
        self.assertFalse(app.toggle(key="match_anonymize").value)

        app.toggle(key="match_anonymize").set_value(True).run()
        self.clean(app)
        anonymous = app.dataframe[0].value
        self.assertEqual(anonymous["Place"].tolist(), [f"Cafe {number}" for number in range(1, len(anonymous) + 1)])
        pd.testing.assert_frame_equal(original.drop(columns="Place"), anonymous.drop(columns="Place"))
        self.assertEqual(app.selectbox(key="match_result_anonymous").value, selected_id)
        self.assertTrue(app.selectbox(key="match_result_anonymous").options[0].startswith("Cafe 1 / "))
        self.assertEqual(app.selectbox(key="sidebar_place_anonymous").value, DEFAULT_PLACE_ID)
        self.assertIn("Cafe A", app.selectbox(key="sidebar_place_anonymous").options)
        self.assertTrue(app.toggle(key="anonymize").value)
        self.assertEqual(app.query_params["anonymize"], ["1"])

        self.switch(app, "Place profile")
        self.switch(app, "Preference matching")
        self.assertTrue(app.toggle(key="match_anonymize").value)
        self.assertEqual(app.dataframe[0].value["Place"].tolist(), anonymous["Place"].tolist())

        app.toggle(key="anonymize").set_value(False).run()
        self.clean(app)
        self.assertFalse(app.toggle(key="match_anonymize").value)
        pd.testing.assert_frame_equal(app.dataframe[0].value, original)
        self.assertEqual(app.selectbox(key="match_result").options, original_options)

        app.toggle(key="match_anonymize").set_value(True).run()
        self.clean(app)
        ranked = rank_preferences(filter_places(load_place_index(), min_reviews=10),
                                  PREFERENCE_PROFILES["Work and study"], min_evidence=10)
        app.selectbox(key="match_result_anonymous").set_value(ranked.iloc[1]["place_id"]).run()
        self.clean(app)
        selected_anonymous_id = app.selectbox(key="match_result_anonymous").value
        self.assertNotEqual(selected_anonymous_id, selected_id)
        app.toggle(key="match_anonymize").set_value(False).run()
        self.clean(app)
        self.assertEqual(app.selectbox(key="match_result").value, selected_anonymous_id)

    def test_numbered_matching_exports_keep_scores_without_changing_source(self):
        rows = pd.DataFrame([
            {"place_id": DEFAULT_PLACE_ID, "source_cafe_name": "Onion", "place_number": 2,
             "district": "성동구", "review_count": 100, "match_score": .75,
             "minimum_factor_evidence": 10, "개방성": .75},
            {"place_id": "other", "source_cafe_name": "Other cafe", "place_number": 1,
             "district": "마포구", "review_count": 50, "match_score": .25,
             "minimum_factor_evidence": 12, "개방성": .25},
        ], index=[8, 3])
        original = rows.copy(deep=True)
        table = result_table(rows, ["개방성"], True, match=True)
        self.assertEqual(table["Place"].tolist(), ["Cafe 1", "Cafe 2"])
        self.assertEqual(table["Match index"].tolist(), [.75, .25])
        self.assertEqual(result_labels(rows, True, numbered=True)[DEFAULT_PLACE_ID], "Cafe 1")
        self.assertEqual(result_labels(rows, True)[DEFAULT_PLACE_ID], "Cafe A")
        pd.testing.assert_frame_equal(rows, original)

    def test_empty_matching_and_search(self):
        app = self.app("matching")
        app.selectbox(key="preference_preset").set_value("Custom priorities").run()
        self.clean(app)
        self.assertIn("No active factor priorities.", [x.value for x in app.info])
        self.switch(app, "Place search")
        app.text_input(key="search_name").set_value("not-an-existing-place-9531").run()
        self.clean(app)
        self.assertTrue(app.info)

    def test_comparison_and_schema_views(self):
        app = self.app("comparison")
        self.assertEqual(app.multiselect(key="comparison_places").value[0], DEFAULT_PLACE_ID)
        self.assertEqual(len(app.dataframe[0].value), 10)
        self.switch(app, "Reference schema")
        self.assertEqual(set(app.dataframe[0].value["Factor"]), set(FACTOR_LABELS.values()))
        self.assertEqual(app.table[0].value["Evaluation direction"].tolist(), ["Positive", "Neutral", "Negative"])
        self.assertNotIn("mixed", "\n".join(x.value for x in app.caption).lower())


if __name__ == "__main__":
    unittest.main()
