from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.place_discovery import (
    CATEGORY_LABELS, DEFAULT_PLACE_ID, FACTOR_DEFINITIONS, FACTOR_LABELS,
    PREFERENCE_PROFILES, REFERENCE_PLACES, build_discovery_table, district_label,
    filter_places, neighborhood_label, place_label, preference_contributions, rank_preferences,
)
from modules.research_scoring import (
    DEFAULT_FACTOR_SCORES_PARQUET, DEFAULT_PLACE_SCORES_PARQUET,
    DEFAULT_SCORED_EVIDENCE_PARQUET, FACTOR_CATEGORIES, FACTOR_ORDER, complete_factor_table,
    merge_neutral_counts, normalize_sentiment_keys,
)

ROOT = Path(__file__).resolve().parents[1]
SCORING_CACHE_VERSION = "english_research_tools_three_directions_20261209"
VIEWS = {"profile": "Place profile", "search": "Place search", "matching": "Preference matching",
         "comparison": "Case comparison", "schema": "Reference schema"}
CATEGORY_COLORS = dict(zip(FACTOR_CATEGORIES, ["#357FA9", "#278577", "#BE8736"]))
CASE_COLORS = ["#326F9C", "#247F72", "#BE713A", "#6B6680"]
FACTOR_CATEGORY = {f: c for c, factors in FACTOR_CATEGORIES.items() for f in factors}
SENTIMENT_LABELS = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}


@st.cache_resource(show_spinner="Loading the research dataset...")
def load_demo_data(factor_parquet: str, place_parquet: str, version: str = SCORING_CACHE_VERSION):
    return (
        merge_neutral_counts(pd.read_parquet(factor_parquet)).drop(columns=["mention_share", "weighted_score"], errors="ignore"),
        merge_neutral_counts(pd.read_parquet(place_parquet)).drop(columns=["placeness_score", "mean_factor_score"], errors="ignore"),
    )


@st.cache_resource(show_spinner="Preparing the place index...")
def load_place_index(version: str = SCORING_CACHE_VERSION):
    factors, places = load_demo_data(str(DEFAULT_FACTOR_SCORES_PARQUET), str(DEFAULT_PLACE_SCORES_PARQUET), version)
    keys = pd.read_parquet(DEFAULT_SCORED_EVIDENCE_PARQUET, columns=["place_id", "review_index"])
    return build_discovery_table(factors, places, keys.groupby("place_id")["review_index"].nunique())


@st.cache_data(show_spinner=False, max_entries=24)
def load_scored_evidence(place_id: str, version: str = SCORING_CACHE_VERSION):
    rows = pd.read_parquet(DEFAULT_SCORED_EVIDENCE_PARQUET, filters=[("place_id", "=", place_id)])
    rows["sentiment_key"] = normalize_sentiment_keys(rows["sentiment_key"])
    rows["sentiment_label"] = rows["sentiment_key"].map(SENTIMENT_LABELS)
    return rows


@st.cache_data(show_spinner=False)
def load_summary(path: str) -> dict:
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def remember_workspace():
    saved = st.session_state.setdefault("_view_state", {})
    for key, value in st.session_state.items():
        if (key.startswith(("search_", "match_", "priority_", "evidence_"))
                or key in ("preference_preset", "comparison_places")) and not key.endswith("_open"):
            saved[key] = value


def inject_css():
    st.markdown("""<style>
      .block-container { max-width: 1460px; padding-top: 1.65rem; padding-bottom: 3rem; }
      h1 { font-size: 1.7rem !important; line-height: 1.3 !important; letter-spacing: 0 !important; }
      h2 { font-size: 1.35rem !important; line-height: 1.35 !important; letter-spacing: 0 !important; }
      h3 { font-size: 1.1rem !important; letter-spacing: 0 !important; }
      [data-testid="stMetricLabel"] { font-size: .85rem; }
      [data-testid="stMetricValue"] { font-size: 1.65rem; }
      [data-testid="stSidebar"] { background: #F5F6F7; border-right: 1px solid #E0E3E5; }
      [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { border-radius: 5px; }
      .source-review { border-left: 3px solid #357FA9; padding: .7rem 1rem;
        background: #F5F7F8; color: #20272C; line-height: 1.75; white-space: pre-wrap; overflow-wrap: anywhere; }
      .source-review mark { background: #F8E9AB; color: #20272C; padding: 0 2px; }
      @media (max-width: 640px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.1rem; }
        [data-testid="stMetricValue"] { font-size: 1.4rem; }
        [data-testid="stPlotlyChart"] .modebar { display: none !important; }
        .st-key-profile_metrics [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: .7rem; }
        .st-key-profile_metrics [data-testid="stColumn"] { min-width: 0 !important; flex: 1 1 0 !important; width: 0 !important; }
        .st-key-profile_metrics [data-testid="stMetricLabel"] p { white-space: normal; font-size: .73rem; }
      }
    </style>""", unsafe_allow_html=True)


def factor_profile_chart(table: pd.DataFrame) -> go.Figure:
    chart = go.Figure()
    for category, factors in FACTOR_CATEGORIES.items():
        rows = table.set_index("factor").reindex(factors)
        values = [None if pd.isna(v) else float(v) for v in rows["factor_score"]]
        chart.add_bar(
            name=CATEGORY_LABELS[category].replace(" characteristics", ""), orientation="h",
            y=[FACTOR_LABELS[f] for f in factors], x=values, marker_color=CATEGORY_COLORS[category], width=.62,
            text=["" if v is None else f"{v:+.3f}" for v in values],
            textposition=["inside" if v is not None and abs(v) >= .80 else "outside" for v in values],
            cliponaxis=False,
            textfont=dict(size=12), insidetextfont=dict(color="white"), outsidetextfont=dict(color="#283239"),
            customdata=rows["mention_count"].fillna(0).astype(int).tolist(),
            hovertemplate="%{y}<br>Factor score: %{x:+.3f}<br>Evidence phrases: %{customdata:,}<extra></extra>",
        )
    chart.update_layout(
        height=510, barmode="overlay", template="plotly_white",
        font=dict(family="Times New Roman, Georgia, serif", color="#283239", size=13),
        margin=dict(l=10, r=55, t=58, b=40), legend=dict(orientation="h", x=0, y=1.14, font=dict(size=12)),
        xaxis=dict(title="Placeness factor score", range=[-1, 1], tickvals=[-1, -.5, 0, .5, 1],
                   gridcolor="#E3E6E8", zeroline=True, zerolinecolor="#66717A"),
        yaxis=dict(title=None, categoryorder="array", categoryarray=[FACTOR_LABELS[f] for f in FACTOR_ORDER],
                   autorange="reversed", automargin=True, tickfont=dict(size=13)),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    return chart


def factor_profile_svg(table: pd.DataFrame, title: str) -> bytes:
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="590" viewBox="0 0 1000 590">',
             '<rect width="1000" height="590" fill="white"/>',
             '<g font-family="Times New Roman, Georgia, serif" fill="#20272C">',
             f'<text x="500" y="30" text-anchor="middle" font-size="20">{html.escape(title)}</text>']
    left, right, top, step = 210, 950, 105, 41
    zero = (left + right) / 2
    for tick in [-1, -.5, 0, .5, 1]:
        x = left + (tick + 1) * (right - left) / 2
        stroke = "#66717A" if tick == 0 else "#E3E6E8"
        parts.append(f'<line x1="{x}" x2="{x}" y1="80" y2="520" stroke="{stroke}"/>')
        parts.append(f'<text x="{x}" y="542" text-anchor="middle" font-size="14">{tick:g}</text>')
    for index, (category, label) in enumerate(CATEGORY_LABELS.items()):
        x = 215 + index * 245
        parts.append(f'<rect x="{x}" y="52" width="13" height="13" fill="{CATEGORY_COLORS[category]}"/>')
        parts.append(f'<text x="{x + 20}" y="63" font-size="14">{label.replace(" characteristics", "")}</text>')
    rows = table.set_index("factor")
    for index, factor in enumerate(FACTOR_ORDER):
        y = top + index * step
        parts.append(f'<text x="195" y="{y + 5}" text-anchor="end" font-size="16">{FACTOR_LABELS[factor]}</text>')
        value = rows.loc[factor, "factor_score"]
        if pd.isna(value):
            parts.append(f'<text x="{zero + 8}" y="{y + 5}" font-size="14" fill="#66717A">Not available</text>')
            continue
        x = zero + float(value) * (right - left) / 2
        parts.append(f'<rect x="{min(x, zero)}" y="{y - 11}" width="{abs(x - zero)}" height="23" fill="{CATEGORY_COLORS[FACTOR_CATEGORY[factor]]}"/>')
        inside = abs(value) >= .8
        text_x = x + (-8 if value >= 0 else 8) if inside else x + (8 if value >= 0 else -8)
        anchor = ("end" if value >= 0 else "start") if inside else ("start" if value >= 0 else "end")
        color = "white" if inside else "#20272C"
        parts.append(f'<text x="{text_x}" y="{y + 5}" text-anchor="{anchor}" fill="{color}" font-size="15">{value:+.3f}</text>')
    parts.append('<text x="580" y="575" text-anchor="middle" font-size="16">Placeness factor score</text></g></svg>')
    return "".join(parts).encode("utf-8")


def factor_score_table(table: pd.DataFrame) -> pd.DataFrame:
    table = merge_neutral_counts(table)
    display = table[["factor_category", "factor", "mention_count", "positive_count", "neutral_count", "negative_count", "factor_score"]].copy()
    display["factor_category"] = display["factor_category"].map(CATEGORY_LABELS)
    display["factor"] = display["factor"].map(FACTOR_LABELS)
    for col in ["mention_count", "positive_count", "neutral_count", "negative_count"]:
        display[col] = display[col].fillna(0).astype(int)
    return display.rename(columns={"factor_category": "Dimension", "factor": "Factor", "mention_count": "Evidence phrases",
                                   "positive_count": "Positive", "neutral_count": "Neutral",
                                   "negative_count": "Negative", "factor_score": "Factor score"})


def open_place(place_id: str, index: pd.DataFrame):
    remember_workspace()
    row = index.loc[index["place_id"].eq(place_id)].iloc[0]
    st.session_state["sidebar_district"] = row["district"]
    st.session_state["sidebar_place"] = place_id
    st.session_state["workspace"] = VIEWS["profile"]
    st.query_params["place"], st.query_params["view"] = place_id, "profile"


def render_evidence(place_id: str):
    evidence = load_scored_evidence(place_id)
    c1, c2 = st.columns(2)
    factor = c1.selectbox("Factor", [None] + FACTOR_ORDER, format_func=lambda f: "All factors" if f is None else FACTOR_LABELS[f], key="evidence_factor")
    sentiment = c2.selectbox("Evaluation direction", [None] + list(SENTIMENT_LABELS), format_func=lambda s: "All directions" if s is None else SENTIMENT_LABELS[s], key="evidence_sentiment")
    rows = evidence.copy()
    if factor:
        rows = rows[rows["factor"].eq(factor)]
    if sentiment:
        rows = rows[rows["sentiment_key"].eq(sentiment)]
    if rows.empty:
        st.info("No review evidence meets these conditions.")
        return
    reviews = rows.groupby("review_index").agg(review_text=("review_text", "first"), phrases=("factor", "size")).sort_values(["phrases", "review_index"], ascending=[False, True])
    if st.session_state.get("evidence_review") not in reviews.index:
        st.session_state["evidence_review"] = reviews.index[0]
    review_id = st.selectbox("Original review", reviews.index.tolist(), format_func=lambda k: f"Review {k} / {int(reviews.loc[k, 'phrases'])} phrase-factor assignments", key="evidence_review")
    selected = rows[rows["review_index"].eq(review_id)]
    text = str(selected["review_text"].iloc[0])
    # Only verbatim occurrences are highlighted; paraphrases never replace original text.
    ranges = []
    for phrase in selected["evidence"].dropna().astype(str).unique():
        start = text.find(phrase)
        if phrase and start >= 0:
            ranges.append((start, start + len(phrase)))
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    output, cursor = [], 0
    for start, end in merged:
        output.extend([html.escape(text[cursor:start]), f"<mark>{html.escape(text[start:end])}</mark>"])
        cursor = end
    output.append(html.escape(text[cursor:]))
    st.caption("Original review text (Korean)")
    st.markdown(f'<div class="source-review">{"".join(output)}</div>', unsafe_allow_html=True)
    display = selected[["evidence", "factor", "sentiment_key", "sentiment_value"]].copy()
    display["factor"] = display["factor"].map(FACTOR_LABELS)
    display["sentiment_key"] = display["sentiment_key"].map(SENTIMENT_LABELS)
    display = display.rename(columns={"evidence": "Evidence phrase (Korean)", "factor": "Mapped factor", "sentiment_key": "Evaluation direction", "sentiment_value": "Phrase value"})
    st.dataframe(display, hide_index=True, use_container_width=True)
    export = evidence.assign(factor=evidence["factor"].map(FACTOR_LABELS), sentiment_label=evidence["sentiment_key"].map(SENTIMENT_LABELS))
    st.download_button("Evidence CSV", csv_bytes(export), file_name=f"{place_id}_evidence.csv", mime="text/csv", icon=":material/download:")


def render_profile(factors, index, place_id, anonymize):
    place = index.loc[index["place_id"].eq(place_id)].iloc[0]
    title = place_label(place, anonymize)
    st.subheader(title)
    st.caption(f"{district_label(place['district'])} / {neighborhood_label(place['neighborhood'])} / Seoul")
    with st.container(key="profile_metrics"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Mapped reviews", f"{int(place['review_count']):,}")
        c2.metric("Phrase-factor assignments", f"{int(place['mapped_evidence_count']):,}")
        c3.metric("Factors with evidence", f"{int(place['mentioned_factor_count'])} / {len(FACTOR_ORDER)}")
    table = complete_factor_table(factors, place["cafe_name"])
    st.plotly_chart(factor_profile_chart(table), use_container_width=True,
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": f"{place_id}_factor_profile"}})
    st.caption("Review-based evaluation direction. Missing evidence is not a zero score.")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("Figure SVG", factor_profile_svg(table, title), file_name=f"{place_id}_factor_profile.svg", mime="image/svg+xml", icon=":material/download:")
    display = factor_score_table(table)
    c2.download_button("Scores CSV", csv_bytes(display), file_name=f"{place_id}_factor_scores.csv", mime="text/csv", icon=":material/download:")
    scores_tab, evidence_tab = st.tabs(["Factor scores", "Review evidence"])
    with scores_tab:
        st.dataframe(display, hide_index=True, use_container_width=True, column_config={"Factor score": st.column_config.NumberColumn(format="%+.3f")})
    with evidence_tab:
        render_evidence(place_id)


def result_labels(rows, anonymize, numbered=False):
    return {
        str(row["place_id"]): f"Cafe {number}" if anonymize and numbered else place_label(row, anonymize)
        for number, (_, row) in enumerate(rows.iterrows(), start=1)
    }


def result_table(rows, factors, anonymize, match=False):
    labels = result_labels(rows, anonymize, numbered=match)
    display = pd.DataFrame({"Place": rows["place_id"].astype(str).map(labels),
                            "District": rows["district"].map(district_label), "Mapped reviews": rows["review_count"].astype(int)})
    if match:
        display.insert(0, "Match index", rows["match_score"])
        display["Minimum factor evidence"] = rows["minimum_factor_evidence"].astype(int)
    for factor in factors:
        display[FACTOR_LABELS[factor]] = rows[factor]
    return display.reset_index(drop=True)


def remember_place_selection(widget_key, saved_key):
    st.session_state[saved_key] = st.session_state[widget_key]


def result_selection(rows, index, anonymize, key, numbered=False):
    lookup = rows.set_index("place_id", drop=False)
    labels = result_labels(rows, anonymize, numbered=numbered)
    saved_key = f"_{key}_selected"
    st.session_state.setdefault(saved_key, st.session_state.get(key))
    if st.session_state[saved_key] not in lookup.index:
        st.session_state[saved_key] = str(rows.iloc[0]["place_id"])
    # Remount the selector so a cached name cannot remain visible after anonymizing.
    widget_key = f"{key}_anonymous" if anonymize else key
    st.session_state[widget_key] = st.session_state[saved_key]
    chosen = st.selectbox("Result place", rows["place_id"].tolist(), format_func=lambda k: f"{labels[str(k)]} / {district_label(lookup.loc[k, 'district'])}",
                          key=widget_key, on_change=remember_place_selection, args=(widget_key, saved_key))
    st.button("Open place profile", icon=":material/arrow_forward:", key=f"{key}_open", on_click=open_place, args=(chosen, index))
    return chosen


def render_search(index, anonymize):
    st.subheader("Place search")
    c1, c2, c3 = st.columns([2, 2, 1])
    districts = c1.multiselect("Districts", sorted(index["district"].unique(), key=district_label), format_func=district_label, key="search_districts")
    local = index[index["district"].isin(districts)] if districts else index
    if "search_neighborhoods" in st.session_state:
        st.session_state["search_neighborhoods"] = [n for n in st.session_state["search_neighborhoods"] if n in set(local["neighborhood"])]
    neighborhoods = c2.multiselect("Neighborhoods", sorted(local["neighborhood"].unique()), format_func=neighborhood_label, key="search_neighborhoods")
    min_reviews = c3.number_input("Minimum mapped reviews", min_value=0, max_value=2000, value=10, step=5, key="search_reviews")
    query = st.text_input("Place name", placeholder="Onion Seongsu", key="search_name")
    selected = st.multiselect("Required factors", FACTOR_ORDER, default=["개방성", "쾌적성"], format_func=FACTOR_LABELS.get, key="search_factors")
    thresholds = {}
    cols = st.columns(3)
    for position, factor in enumerate(selected):
        thresholds[factor] = cols[position % 3].slider(f"Minimum {FACTOR_LABELS[factor]}", -1.0, 1.0, 0.0, .05, key=f"threshold_{factor}")
    c1, c2 = st.columns(2)
    min_evidence = c1.number_input("Minimum phrases per required factor", min_value=1, max_value=1000, value=10, step=1, key="search_evidence")
    if st.session_state.get("search_sort") not in (selected or FACTOR_ORDER):
        st.session_state["search_sort"] = (selected or FACTOR_ORDER)[0]
    sort_factor = c2.selectbox("Sort by factor", selected or FACTOR_ORDER, format_func=FACTOR_LABELS.get, key="search_sort")
    results = filter_places(index, districts=districts, neighborhoods=neighborhoods, query=query, min_reviews=min_reviews, thresholds=thresholds, min_evidence=min_evidence)
    results = results.sort_values([sort_factor, "review_count", "place_id"], ascending=[False, False, True], na_position="last")
    st.divider()
    st.subheader(f"{len(results):,} matching places")
    if results.empty:
        st.info("No places meet all current conditions.")
        return
    shown = results.head(100)
    fields = selected or [sort_factor]
    st.dataframe(result_table(shown, fields, anonymize), use_container_width=True, hide_index=True, height=370,
                 column_config={FACTOR_LABELS[f]: st.column_config.NumberColumn(format="%+.3f") for f in fields})
    export = result_table(results, fields, anonymize).assign(place_id=results["place_id"].to_numpy())
    st.download_button("All matching places CSV", csv_bytes(export), file_name="place_search_results.csv", mime="text/csv", icon=":material/download:")
    result_selection(shown, index, anonymize, "search_result")


def apply_preset():
    profile = PREFERENCE_PROFILES[st.session_state["preference_preset"]]
    for factor in FACTOR_ORDER:
        st.session_state[f"priority_{factor}"] = int(profile.get(factor, 0))


def mark_custom():
    st.session_state["preference_preset"] = "Custom priorities"


def sync_matching_anonymize():
    st.session_state["anonymize"] = st.session_state["match_anonymize"]


def render_matching(index, anonymize):
    st.subheader("Preference matching")
    c1, c2, c3 = st.columns([2, 1, 1])
    districts = c1.multiselect("Districts", sorted(index["district"].unique(), key=district_label), format_func=district_label, key="match_districts")
    min_reviews = c2.number_input("Minimum mapped reviews", 0, 2000, 10, 5, key="match_reviews")
    min_evidence = c3.number_input("Minimum phrases per factor", 1, 1000, 10, 1, key="match_evidence")
    controls, results_col = st.columns([1, 2.6], gap="large")
    with controls:
        st.selectbox("Preference profile", list(PREFERENCE_PROFILES), key="preference_preset", on_change=apply_preset,
                     help="Illustrative, researcher-defined priorities. These profiles have not been validated as measures of activity suitability.")
        weights = {}
        for factor in FACTOR_ORDER:
            st.session_state.setdefault(f"priority_{factor}", PREFERENCE_PROFILES["Work and study"].get(factor, 0))
            weights[factor] = st.slider(FACTOR_LABELS[factor], 0, 5, key=f"priority_{factor}", on_change=mark_custom)
    with results_col:
        if not any(weights.values()):
            st.info("No active factor priorities.")
            return
        candidates = filter_places(index, districts=districts, min_reviews=min_reviews)
        results = rank_preferences(candidates, weights, min_evidence=min_evidence)
        st.metric("Eligible places", f"{len(results):,}")
        st.session_state["match_anonymize"] = anonymize
        st.toggle("Anonymize cafe names", key="match_anonymize", on_change=sync_matching_anonymize)
        st.caption("Preference-based ranking, not an overall placeness score or a validated suitability measure.")
        if results.empty:
            st.info("No places have sufficient evidence for every active factor.")
            return
        active = [f for f in FACTOR_ORDER if weights[f] > 0]
        shown = results.head(50)
        configs = {FACTOR_LABELS[f]: st.column_config.NumberColumn(format="%+.3f") for f in active}
        display = result_table(shown, active, anonymize, match=True).drop(columns="Match index")
        st.dataframe(display, hide_index=True, use_container_width=True, height=395, column_config=configs)
        chosen = result_selection(shown, index, anonymize, "match_result", numbered=True)
        with st.expander("Matching calculation"):
            st.latex(r"M(p;w)=\frac{\sum_{i\in A}w_i S_i(p)}{\sum_{i\in A}w_i},\quad A=\{i:w_i>0\}")
            st.dataframe(preference_contributions(results.set_index("place_id").loc[chosen], weights), hide_index=True, use_container_width=True)
            st.caption("All active factors require a non-missing score and the specified minimum phrase count. Phrase counts are not statistical confidence estimates.")
        export = result_table(results, active, anonymize, match=True).assign(place_id=results["place_id"].to_numpy())
        st.download_button("Matching results CSV", csv_bytes(export), file_name="preference_matches.csv", mime="text/csv", icon=":material/download:")
        query = {"method": "preference_weighted_mean_of_factor_scores", "districts": districts,
                 "minimum_mapped_reviews": min_reviews, "minimum_factor_phrases": min_evidence,
                 "priorities": {FACTOR_LABELS[f]: w for f, w in weights.items()}, "dataset": "gpt54nano_v6", "validated_suitability_model": False}
        st.download_button("Query JSON", json.dumps(query, indent=2), file_name="preference_query.json", mime="application/json", icon=":material/download:")


def render_comparison(factors, index, anonymize):
    st.subheader("Case comparison")
    lookup = index.set_index("place_id", drop=False)
    defaults = [key for key in REFERENCE_PLACES if key in lookup.index]
    ids = st.multiselect("Places", index["place_id"].tolist(), default=defaults, max_selections=4,
                         format_func=lambda k: f"{place_label(lookup.loc[k], anonymize)} / {district_label(lookup.loc[k, 'district'])}", key="comparison_places")
    if not ids:
        st.info("No comparison places selected.")
        return
    chart, exports = go.Figure(), []
    for number, identifier in enumerate(ids):
        place = lookup.loc[identifier]
        table = complete_factor_table(factors, place["cafe_name"])
        chart.add_bar(name=place_label(place, anonymize), orientation="h",
                      y=[FACTOR_LABELS[f] for f in table["factor"]], x=table["factor_score"].where(table["factor_score"].notna(), None).tolist(),
                      marker_color=CASE_COLORS[number], customdata=table["mention_count"].fillna(0).astype(int),
                      hovertemplate="%{y}<br>Factor score: %{x:+.3f}<br>Evidence phrases: %{customdata:,}<extra>%{fullData.name}</extra>")
        exports.append(factor_score_table(table).assign(Place=place_label(place, anonymize), place_id=identifier))
    chart.update_layout(template="plotly_white", barmode="group", height=690,
                        font=dict(family="Times New Roman, Georgia, serif", size=13, color="#283239"),
                        margin=dict(l=10, r=20, t=60, b=45), legend=dict(orientation="h", y=1.12, x=0),
                        xaxis=dict(title="Placeness factor score", range=[-1, 1], tickvals=[-1, -.5, 0, .5, 1], zerolinecolor="#66717A", gridcolor="#E3E6E8"),
                        yaxis=dict(title=None, categoryorder="array", categoryarray=[FACTOR_LABELS[f] for f in FACTOR_ORDER], autorange="reversed", automargin=True))
    st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": "case_comparison"}})
    export = pd.concat(exports, ignore_index=True)
    wide = export.pivot(index="Factor", columns="Place", values="Factor score").reindex([FACTOR_LABELS[f] for f in FACTOR_ORDER])
    st.dataframe(wide, use_container_width=True, column_config={place_label(lookup.loc[k], anonymize): st.column_config.NumberColumn(format="%+.3f") for k in ids})
    st.caption("Scores summarize different review samples. Missing values remain unscored; differences do not establish causal effects of spatial design.")
    st.download_button("Comparison CSV", csv_bytes(export), file_name="case_comparison.csv", mime="text/csv", icon=":material/download:")


def render_schema():
    st.subheader("Reference schema")
    rows = [{"Dimension": CATEGORY_LABELS[c], "Factor": FACTOR_LABELS[f], "Definition": FACTOR_DEFINITIONS[f]}
            for c, factors in FACTOR_CATEGORIES.items() for f in factors]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=425)
    st.subheader("Factor score")
    st.latex(r"S_i(p)=\frac{1}{m_i(p)}\sum_{j=1}^{m_i(p)}v_{i,j},\qquad m_i(p)>0")
    st.table(pd.DataFrame({"Evaluation direction": ["Positive", "Neutral", "Negative"], "Phrase value": [1, 0, -1]}))
    st.caption("Each phrase-factor assignment contributes equally. Neutral denotes no clear positive or negative evaluation direction and receives zero. An absent factor has no score. The ten factor scores are not combined into a universal placeness index.")
    st.subheader("Study record")
    st.write("Source places: Small Enterprise and Market Service, Public Data Portal (October 2025). Review source: Google Maps. Mapping and evaluation-direction model: GPT-5.4-nano, v6.")
    st.write("Scope: coffee-shop and bakery-related establishments in Seoul. Original review text is retained in Korean. Proper names without a verified English alias remain in their source language.")
    st.caption("The prototype supports exploratory comparison and preference matching. Independent validation and decision-support effectiveness remain research tasks.")
    st.link_button("Public Data Portal", "https://www.data.go.kr/data/15083033/fileData.do", icon=":material/open_in_new:")


def main():
    st.set_page_config(page_title="Placeness Research Explorer", layout="wide", initial_sidebar_state="auto")
    inject_css()
    for key, value in st.session_state.get("_view_state", {}).items():
        if key not in st.session_state:
            st.session_state[key] = value
    paths = (DEFAULT_FACTOR_SCORES_PARQUET, DEFAULT_PLACE_SCORES_PARQUET, DEFAULT_SCORED_EVIDENCE_PARQUET)
    if any(not path.exists() for path in paths):
        st.error("The research dataset is unavailable.")
        return
    factors, _ = load_demo_data(str(DEFAULT_FACTOR_SCORES_PARQUET), str(DEFAULT_PLACE_SCORES_PARQUET))
    index = load_place_index()
    if index.empty:
        st.info("No analyzed places are available.")
        return
    lookup = index.set_index("place_id", drop=False)
    requested = st.query_params.get("place", DEFAULT_PLACE_ID)
    initial_id = requested if requested in lookup.index else (DEFAULT_PLACE_ID if DEFAULT_PLACE_ID in lookup.index else str(index.iloc[0]["place_id"]))
    st.session_state.setdefault("sidebar_district", lookup.loc[initial_id, "district"])
    st.session_state.setdefault("sidebar_place", initial_id)
    st.session_state.setdefault("workspace", VIEWS.get(st.query_params.get("view", "profile"), VIEWS["profile"]))
    st.session_state.setdefault("anonymize", st.query_params.get("anonymize", "0") == "1")
    summary = load_summary(str(DEFAULT_SCORED_EVIDENCE_PARQUET.parent / "summary.json"))
    source = load_summary(str(ROOT / "data" / "google_reviews_clear_mismatch_v6.summary.json"))
    with st.sidebar:
        st.header("Study dataset")
        st.metric("Analyzed places", f"{len(index):,}")
        st.metric("Mapped reviews", f"{int(summary.get('mapped_reviews', index['review_count'].sum())):,}")
        st.metric("Phrase-factor assignments", f"{int(summary.get('mapping_rows', index['mapped_evidence_count'].sum())):,}")
        st.caption(f"{summary.get('model', 'GPT-5.4-nano')} / v6")
        with st.expander("Source dataset"):
            st.write(f"Collected places: {int(source.get('output_places', 0)):,}")
            st.write(f"Collected reviews: {int(source.get('output_rows', 0)):,}")
        st.divider()
        st.subheader("Selected place")
        districts = sorted(index["district"].unique(), key=district_label)
        district = st.selectbox("District", districts, format_func=district_label, key="sidebar_district")
        district_places = index[index["district"].eq(district)].sort_values(["mapped_evidence_count", "place_id"], ascending=[False, True])
        ids = district_places["place_id"].tolist()
        if st.session_state["sidebar_place"] not in ids:
            st.session_state["sidebar_place"] = ids[0]
        anonymize = st.toggle("Anonymize place names", key="anonymize")
        place_widget_key = "sidebar_place_anonymous" if anonymize else "sidebar_place"
        st.session_state[place_widget_key] = st.session_state["sidebar_place"]
        selected_id = st.selectbox("Place", ids, format_func=lambda k: place_label(lookup.loc[k], anonymize),
                                   key=place_widget_key, on_change=remember_place_selection,
                                   args=(place_widget_key, "sidebar_place"))
        st.caption("Research prototype / exploratory use")
    st.title("Placeness Research Explorer")
    st.caption("Seoul cafe review dataset / Factor-level spatial evaluations")
    view = st.segmented_control("Workspace", list(VIEWS.values()), key="workspace", label_visibility="collapsed", on_change=remember_workspace) or VIEWS["profile"]
    st.query_params["place"] = selected_id
    st.query_params["view"] = next(key for key, value in VIEWS.items() if value == view)
    st.query_params["anonymize"] = "1" if anonymize else "0"
    st.divider()
    if view == VIEWS["profile"]:
        render_profile(factors, index, selected_id, anonymize)
    elif view == VIEWS["search"]:
        render_search(index, anonymize)
    elif view == VIEWS["matching"]:
        render_matching(index, anonymize)
    elif view == VIEWS["comparison"]:
        render_comparison(factors, index, anonymize)
    else:
        render_schema()
