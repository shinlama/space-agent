# space-agent

## Active Research Demo Dataset

The English Streamlit research prototype uses the **GPT-5.4-nano v6** mapping results.
This dataset was confirmed as the research baseline on 2026-10-14.

- Mapping source: `outputs/openai_batch_full_gpt54nano_v6/placeness_mapping_sentences.csv`
- Deployment data: `demo_outputs/gpt54nano_v6/`
- Mapped reviews: 263,888 across 10,978 places
- Phrase-factor assignments: 648,463

The original `llm_factor_mapping_sentences_full.csv` contains older GPT-4o-mini
results and is retained only as an archive. The demo does not load it or fall
back to it. Restoring an older interface does not change the mapping dataset.

The interface separates factor mapping from scoring. Factor scores are the
arithmetic mean of phrase values: positive +1, neutral 0, negative -1.
Unmapped factors have no score. Mention proportions and legacy phrase-share
weighted scores are not used in the research factor profiles. User priorities
in the separate preference-matching view do not modify the factor scores.

## Run and Verify

```powershell
python -m streamlit run app.py
python -m unittest discover -s tests -p test_research_demo.py
```

The tracked Parquet files are sufficient to run the deployed demo. To rebuild
them locally, the full mapping source CSV must be available:

```powershell
python scripts/build_demo_scoring_data.py
```

Rebuilding these files calculates scores from existing mappings; it does not
call an LLM or generate new factor assignments.

## Research Interface

The default place is **Onion Seongsu**, identified by `MA0101202502A0074235`.
Its stored establishment name is `어니언컴퍼니`, at 8, Achasan-ro 9-gil,
Seongdong-gu, Seoul. The profile contains 1,172 mapped reviews and 3,592
phrase-factor assignments, matching the single-place calculation example.
Anonymization consistently displays this place as **Cafe A**.

- **Place profile**: ten factor scores, sentiment counts, original review evidence,
  publication SVG, and CSV exports.
- **Place search**: district, neighborhood, name, factor thresholds, minimum mapped
  reviews, and minimum phrase counts. All selected factor conditions must hold.
- **Preference matching**: adjustable priorities and a separate preference-match
  index, with per-factor contributions and a reproducible query export.
- **Case comparison**: up to four places on the same factor scale. Default cases
  are Onion Seongsu, Cheongsudang, and Starbucks Gangnam Ogeori.
- **Reference schema**: factor definitions, scoring rules, data provenance, and scope.

Interface labels, factor names, and chart axes are English. Original review text
is retained in Korean; proper names without an established English alias remain
in their source language. No review translations are generated or substituted.

### Matching Rule and Research Boundary

For active priorities `A = {i: w_i > 0}`, the preference-match index is
`M(p; w) = sum(w_i * S_i(p)) / sum(w_i)` over `i` in `A`.
Only places with a non-missing score and the chosen minimum phrase count for
**every active factor** are eligible. Missing evidence is never imputed as zero.
Ties are ordered by minimum active-factor evidence, mapped reviews, then place ID.

This is an explicit, user-controlled decision-support calculation, not a new
overall placeness score, an LLM recommendation, or a validated prediction of
activity suitability. Preference presets are illustrative researcher-defined
priorities. Minimum evidence counts are safeguards against very small samples,
not statistical confidence estimates. Results retain the existing dataset's
mapping and place-assignment limitations; this UI update does not recrawl,
relabel, or independently validate the underlying data.

Shareable query parameters are `place`, `view` (`profile`, `search`, `matching`,
`comparison`, or `schema`), and `anonymize` (`0` or `1`). For example:
`?place=MA0101202502A0074235&view=profile&anonymize=1`.
Filters and priorities persist while switching workspaces in the same session.

Run all research tests with `python -m unittest discover -s tests -v`.

## Evaluation Terminology

As of 2026-12-09, use only **Positive, Neutral, Negative** in the interface,
manuscripts, figures, tables, exports, and future classification outputs.
Neutral denotes no clear positive or negative evaluation direction and has a
phrase value of zero. Historical zero-valued classifications and their counts
are consolidated under Neutral on load; source archives remain unchanged.
This consolidation does not change factor scores, evidence totals, or rankings.
