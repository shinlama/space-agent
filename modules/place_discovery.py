from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import pandas as pd

from modules.research_scoring import FACTOR_CATEGORIES, FACTOR_ORDER


DEFAULT_PLACE_ID = "MA0101202502A0074235"
REFERENCE_PLACES = {
    DEFAULT_PLACE_ID: ("Onion Seongsu", "Cafe A"),
    "MA0101202307A0064816": ("Cheongsudang", "Cafe B"),
    "MA0106202201A2364024": ("Starbucks Gangnam Ogeori", "Cafe C"),
}
FACTOR_LABELS = dict(zip(FACTOR_ORDER, [
    "Aesthetics", "Openness", "Sensory Experience", "Accessibility", "Comfort",
    "Activity", "Sociability", "Symbolism", "Memory and Preference", "Local Identity",
]))
CATEGORY_LABELS = dict(zip(FACTOR_CATEGORIES, [
    "Physical characteristics", "Activity-related characteristics", "Meaning-related characteristics",
]))
DISTRICT_LABELS = {
    "강남구": "Gangnam-gu", "강동구": "Gangdong-gu", "강북구": "Gangbuk-gu",
    "강서구": "Gangseo-gu", "관악구": "Gwanak-gu", "광진구": "Gwangjin-gu",
    "구로구": "Guro-gu", "금천구": "Geumcheon-gu", "노원구": "Nowon-gu",
    "도봉구": "Dobong-gu", "동대문구": "Dongdaemun-gu", "동작구": "Dongjak-gu",
    "마포구": "Mapo-gu", "서대문구": "Seodaemun-gu", "서초구": "Seocho-gu",
    "성동구": "Seongdong-gu", "성북구": "Seongbuk-gu", "송파구": "Songpa-gu",
    "양천구": "Yangcheon-gu", "영등포구": "Yeongdeungpo-gu", "용산구": "Yongsan-gu",
    "은평구": "Eunpyeong-gu", "종로구": "Jongno-gu", "중구": "Jung-gu", "중랑구": "Jungnang-gu",
}
NEIGHBORHOOD_LABELS = {
    "성수2가3동": "Seongsu 2-ga 3-dong", "종로1.2.3.4가동": "Jongno 1-4-ga-dong",
    "역삼1동": "Yeoksam 1-dong",
}
FACTOR_DEFINITIONS = {
    "심미성": "Perceived visual quality of spatial form, materials, colour, and interior composition.",
    "개방성": "Perceived spaciousness, enclosure, sightlines, windows, and visual connection to the exterior.",
    "감각적 경험": "Auditory, olfactory, visual, and tactile conditions experienced in the space.",
    "접근성": "Ease of reaching, locating, and entering the place, including transport and parking.",
    "쾌적성": "Physical comfort during a stay, including seating, thermal conditions, ventilation, cleanliness, and crowding.",
    "활동성": "Spatial support for activities such as working, studying, resting, dining, and meeting.",
    "상호작용성": "Interpersonal interaction, gathering, and social connection associated with the setting.",
    "상징성": "Distinctive design features, concepts, images, and symbolic meanings associated with the place.",
    "기억 및 선호": "Personal memories, affective associations, preferences, and intentions to revisit.",
    "지역 정체성": "Perceived connections to local history, culture, landscape, community, and built character.",
}
PREFERENCE_PROFILES = {
    "Work and study": {"개방성": 2, "접근성": 2, "쾌적성": 3, "활동성": 3},
    "Conversation and gathering": {"개방성": 2, "쾌적성": 2, "활동성": 3, "상호작용성": 3},
    "Visual and sensory character": {"심미성": 3, "감각적 경험": 2, "쾌적성": 1, "상징성": 3},
    "Local character and meaning": {"심미성": 1, "상징성": 3, "기억 및 선호": 2, "지역 정체성": 3},
    "Custom priorities": {},
}


def district_label(value: str) -> str:
    return DISTRICT_LABELS.get(str(value), str(value))


def neighborhood_label(value: str) -> str:
    return NEIGHBORHOOD_LABELS.get(str(value), str(value))


def place_label(row: Mapping, anonymize: bool = False) -> str:
    identifier = str(row["place_id"])
    if identifier in REFERENCE_PLACES:
        return REFERENCE_PLACES[identifier][1 if anonymize else 0]
    if anonymize:
        return f"Place {int(row['place_number']):05d}"
    name = str(row["source_cafe_name"])
    return f"{name} (P{int(row['place_number']):05d})"


def build_discovery_table(
    factor_scores: pd.DataFrame, place_scores: pd.DataFrame, review_counts: pd.Series,
) -> pd.DataFrame:
    keys = ["place_id", "cafe_name", "source_cafe_name", "district", "neighborhood", "address",
            "mapped_evidence_count", "mentioned_factor_count"]
    places = place_scores[keys].copy().sort_values("place_id").reset_index(drop=True)
    if places["place_id"].duplicated().any() or factor_scores.duplicated(["place_id", "factor"]).any():
        raise ValueError("Place and factor records must have unique identifiers.")
    places["place_number"] = range(1, len(places) + 1)
    places["review_count"] = places["place_id"].map(review_counts).fillna(0).astype(int)
    scores = factor_scores.pivot(index="place_id", columns="factor", values="factor_score").reindex(columns=FACTOR_ORDER)
    counts = factor_scores.pivot(index="place_id", columns="factor", values="mention_count").reindex(columns=FACTOR_ORDER).fillna(0)
    counts.columns = [f"{factor}__count" for factor in FACTOR_ORDER]
    result = places.join(scores, on="place_id").join(counts, on="place_id")
    result[counts.columns] = result[counts.columns].fillna(0).astype(int)
    result["search_text"] = result.apply(
        lambda row: " ".join([str(row["source_cafe_name"]), str(row["cafe_name"]), place_label(row),
                              district_label(row["district"]), str(row["neighborhood"])]).casefold(), axis=1,
    )
    return result


def filter_places(
    places: pd.DataFrame, *, districts: Sequence[str] = (), neighborhoods: Sequence[str] = (),
    query: str = "", min_reviews: int = 0, thresholds: Mapping[str, float] | None = None,
    min_evidence: int = 1,
) -> pd.DataFrame:
    if min_reviews < 0 or min_evidence < 1:
        raise ValueError("Review limits must be non-negative and evidence limits at least one.")
    mask = places["review_count"].ge(min_reviews)
    if districts:
        mask &= places["district"].isin(districts)
    if neighborhoods:
        mask &= places["neighborhood"].isin(neighborhoods)
    if query.strip():
        mask &= places["search_text"].str.contains(query.strip().casefold(), regex=False, na=False)
    for factor, threshold in (thresholds or {}).items():
        if factor not in FACTOR_ORDER or not math.isfinite(threshold) or not -1 <= threshold <= 1:
            raise ValueError("Invalid factor threshold.")
        mask &= places[factor].notna() & places[factor].ge(threshold)
        mask &= places[f"{factor}__count"].ge(min_evidence)
    return places.loc[mask].copy()


def rank_preferences(
    places: pd.DataFrame, weights: Mapping[str, float], *, min_evidence: int = 1,
) -> pd.DataFrame:
    if min_evidence < 1:
        raise ValueError("Evidence limit must be at least one.")
    for factor, weight in weights.items():
        if factor not in FACTOR_ORDER or not math.isfinite(weight) or weight < 0:
            raise ValueError("Priorities must be finite, non-negative factor weights.")
    active = {factor: float(weights[factor]) for factor in FACTOR_ORDER if weights.get(factor, 0) > 0}
    if not active:
        raise ValueError("At least one factor must have a positive priority.")
    factors = list(active)
    count_columns = [f"{factor}__count" for factor in factors]
    eligible = places[factors].notna().all(axis=1) & places[count_columns].ge(min_evidence).all(axis=1)
    result = places.loc[eligible].copy()
    total_weight = sum(active.values())
    result["match_score"] = sum(result[factor] * weight for factor, weight in active.items()) / total_weight
    result["minimum_factor_evidence"] = result[count_columns].min(axis=1)
    result["matched_factor_count"] = len(active)
    return result.sort_values(
        ["match_score", "minimum_factor_evidence", "review_count", "place_id"],
        ascending=[False, False, False, True], kind="stable",
    ).reset_index(drop=True)


def preference_contributions(row: Mapping, weights: Mapping[str, float]) -> pd.DataFrame:
    active = {factor: float(weight) for factor, weight in weights.items() if weight > 0}
    total = sum(active.values())
    return pd.DataFrame([
        {"Factor": FACTOR_LABELS[factor], "Factor score": row[factor], "Priority": weight,
         "Contribution": row[factor] * weight / total, "Evidence phrases": row[f"{factor}__count"]}
        for factor, weight in active.items()
    ])
