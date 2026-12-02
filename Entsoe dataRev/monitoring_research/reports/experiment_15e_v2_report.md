# Experiment 15e — Configurable forecast alert attribution and evaluation

## Data and scope (REVISED v2 — raw alerts first)

Configured domain: **Electricity price, Italy North, LEAR v3**. Historical inputs were used in chronological order; original source files were not modified.

This implementation does NOT generate detector alerts. It groups SAVED RAW alert days into episodes independently of the configurable notification cooldown. Previous 15e outputs are preserved; revised output names include `_v2`.

Daily observations: **470**. RAW alert days (method-days): **568**. Episode groups: **25**. Post-cooldown notifications: **107**. Methods: **ADWIN, CUSUM, EWMA, Fixed P95, Page-Hinkley**.

Reference ends: **2026-02-28**. Evaluation starts: **2026-03-01**.

## Evidence

Higher score means worse performance: **CRPS (EUR/MWh, lower is better)**. Reference-only terciles define difficulty regimes, and each evaluation day is compared with the reference median and 90th-percentile score for its regime. This is DESCRIPTIVE: it does not prove market difficulty caused changes.

Benchmark-relative skill is only calculated if **a compatible score for a probabilistic benchmark** is provided; a separate point MAE forecast is not interchangeable with CRPS.

PI80 coverage deviation is contextual evidence, not a stand-alone significance test: interval width and the number of forecast targets should be considered.

## Ground truth

**NO INDEPENDENT VERIFIED LABELS SUPPLIED. TRUE/FALSE ALARM COUNTS AND DETECTOR RANKINGS ARE NOT CALCULATED.** The episode table is contextual evidence only.

If annotating events, supply `start_date,end_date,label,source,definition,reviewer`, with label `event` or `verified_normal`. Independently establish labels without using the detector alerts as the definition; annotate both event periods and verified normal periods.

## Outputs

- `tables/experiment_15e_v2_raw_alert_calendar.csv`: every evaluation date per detector with raw_alert, independently reapplied cooldown notification and saved 15d notification for comparison.
- `tables/experiment_15e_v2_method_summary.csv`: raw alert days, episodes, notifications per method.
- `tables/experiment_15e_v2_daily_evidence.csv`: domain-neutral adjusted daily loss.
- `tables/experiment_15e_v2_episode_evidence_UNVERIFIED.csv`: contextual evidence by method/episode.
- `figures/experiment_15e_*.png`: diagnostic plots.
- `tables/experiment_15e_v2_verified_*.csv`: only if external labels supplied.

## Important safeguards

- Reference regime boundaries are set using reference data only.
- Do not use the same evaluation outcomes to retune thresholds and claim independent test performance.
- Realized difficulty (e.g. actual daily price volatility) is for **retrospective** assessment. Forecast-time alerting must use predictors known at issue time.
- No new classifier is fitted; evidence thresholds are user-configurable descriptive rules, not validated causal explanations.
- The stacked detector evidence comparison uses existing P90/coverage/skill flags and matched pre versus during/after score and difficulty changes. Performance concern is supported by a P90 or skill flag; coverage-only concern is inconclusive. Possible difficulty-driven episodes require rising difficulty and raw loss but non-increasing adjusted loss. No strong supporting evidence requires no flags and non-increasing raw and adjusted loss. Other or insufficient evidence is inconclusive. These categories do not establish false positives or detector rankings.
- Outputs: `tables/experiment_15e_v2_detector_evidence_comparison.csv` and `figures/experiment_15e_v2_detector_evidence_comparison.png`.
- A reference-based threshold does not certify that the reference period was free of degradation.
