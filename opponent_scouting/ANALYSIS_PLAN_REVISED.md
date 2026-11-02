# Revised Analysis Plan: Does Structural Influence Tell an Opponent How an Offense Will Reorganize?

Status: plan only. No outcome analysis has been run. This revision incorporates the six required changes. Section 1 reports the one computation run for this revision, the verification of the feasibility statistics.

**Central question.** Does Structural Influence give an opponent information about how an offense will reorganize that conventional player statistics and simple removal of the absent player's activity do not provide?

**Hypothesis hierarchy.**

| Tier | Tests | Role |
|---|---|---|
| Primary (confirmatory, Holm-corrected as one family) | P1 play-type mix forecast; P2 play-type relationship forecast; P3 incremental validity for the magnitude of reorganization | Answer the central question |
| Secondary | S1 offensive predictability (with label sensitivity); S2 value of early post-absence film; S3 offensive efficiency; S4 defensive attention | Reported in full, not used to answer the central question |
| Descriptive | D1 which relationships change, predicted versus unexpected, within-spell stability | Context |

---

## 1. Verification of the feasibility statistics (required change 6)

**Script:** `verify_feasibility_stats.py`. **Log:** `%TEMP%\supp_audit\verify_feasibility_stats.log`.

**Sample:** the 148 pre-absence spells from the "When a Hub Sits" case study (`case_study\pool_outcomes_with_confounds.csv`), covering 28 franchises and 65 team-seasons.

**Definitions:**
- **pre_init_share:** the absent player's initiations divided by his team's initiations, across the 8 play types, using INITIATED edges, over the pre-absence window. That window is the games he played for that team earlier in the same season.
- **L_pre:** pre-absence Structural Influence, computed with 200-draw fingerprints.
- **D_real:** balanced realized displacement between the pre-absence window and the spell (40 replicates × 80 draws). Each replicate compares m pre-absence games with m spell games, where m = min(spell games, floor(pre games / 2)).
- **Partial Spearman:** the Pearson correlation of the residuals of rank(x) and rank(y), each from an OLS regression on the ranks of the controls.

**Uncertainty:** a franchise cluster bootstrap (2,000 draws, seed 39) and a franchise-block permutation of D_real (2,000 permutations, seed 38, two-sided). The permutation floor is p = 0.0005.

| Statistic | Estimate | 95% CI | Perm. p |
|---|---|---|---|
| S1: Spearman(pre_init_share, D_real) | **+0.029** | [−0.108, +0.178] | 0.73 |
| S2: partial Spearman(L_pre, D_real \| pre_init_share, n_spell, n_pre) | **+0.369** | [+0.209, +0.494] | 0.0005 |
| S3: partial Spearman(pre_init_share, D_real \| L_pre, n_spell, n_pre) | −0.116 | [−0.259, +0.043] | 0.19 |
| S4: Spearman(pre_init_share, L_pre) | +0.332 | [+0.151, +0.487] | n/a |

Both reported values reproduce exactly.

**Caveats:**
- These are in-sample correlations on spells already analyzed in "When a Hub Sits." They are not held-out forecasts. P3 below is the held-out version.
- n_spell is not known when an absence begins. In S2 it is a size control, not a forecast input. P3 does not use it.
- Initiation share is the only conventional control in S2. Usage, minutes, points and on/off are added in P3.

---

## 2. Data, sample, and integrity checks

### Sample

The 148 spells, with the eligibility rule unchanged from the case study:
- A spell is at least 15 consecutive known team games absent, after the player's first game for that team.
- The pre-absence window has at least 20 games and at least 50 initiations by the player.
- Both partitions pass the registered inclusion rule.
- The earliest eligible spell per player-team-season is used.
- Seasons are 2022-23 to 2024-25, regular season only.

### Definitions held fixed

The play-type set, fingerprint, shuffle null, cosine distance, Structural Influence, and absence definition are all unchanged.

### Inputs (read-only)

| Purpose | Source |
|---|---|
| Fingerprints and Structural Influence | `full_edges.parquet` (INITIATED edges) |
| Possession-level play type, initiator, points, outcome | `poss_all.parquet` + `poss_meta.parquet` (fields `pt`, `ini`, `pts`, `outcome`, `src`, `conf`) |
| On-court presence, lineups | `twoway_possessions_by_id.parquet` |
| Usage components (FGA, FTA, turnovers) by player ID; shot value, distance, x/y location | raw `pbp_v3_*.json` (`personId`, `actionType`, `shotResult`, `shotValue`, `shotDistance`, `xLegacy`, `yLegacy`) |
| Minutes by player ID | raw `rotation_*.json` stints |
| Pregame official inactive list | raw `boxscore_*.json`, `InactivePlayers` |
| Defensive matchup time, switches | raw `matchups_*.json` |
| Dates, home and away | `games.parquet` |

### Integrity checks (step 0, run before any outcome is computed; any failure stops the run and is reported)

- **I1. Label agreement.** Per game × team × play type, compare `full_edges` counts with counts aggregated from `poss_meta.pt` by initiator. If agreement is below 95% of initiations, every quantity in this study is rebuilt from `poss_meta` (including L_pre), and the change is documented.
- **I2. Coverage.** For every spell, the share of pre-absence and evaluation games with raw play-by-play, rotation and box-summary files. Spells below 90% coverage in either window are listed and excluded from the conventional-feature models only.
- **I3. Name and ID integrity.** All joins use player IDs. Abbreviated names are used only for display.
- **I4. Identical evaluation sets.** For each spell, a hash of the evaluation possession IDs is stored, and every forecast is scored on exactly that set.
- **I5. Valid forecasts.** Every forecast is a proper probability distribution with no zero mass after smoothing.

---

## 3. Forecast targets and evaluation splits (required change 5)

### Game indexing

The spell's known games are indexed 1 to n_s in date order (n_s ≥ 15). Unknown games (missing or sparse lineup data) are skipped and not indexed.

### Splits

| Segment | Games | Use |
|---|---|---|
| Pre-absence window | All games the player played for the team before the spell | Builds every pre-absence forecast and every conventional feature |
| Early segment | Spell games 1 to 5 | **Never used to build or evaluate a pre-absence forecast in the primary tests.** Used only by the updated forecasts in S2, which incorporate the first k = 1 to 5 games |
| **Evaluation set E** | Spell games 6 to n_s (at least 10 games) | All primary scoring. **Identical possessions for every forecast and every k** |
| Robustness | Spell games 1 to n_s | Pre-absence forecasts re-scored on all spell games, secondary |

### Leakage controls

- **Leave-one-franchise-out (LOFO).** Any learned parameter is estimated without the franchise being evaluated, in any season. When spells from franchise f are scored, parameters come only from other franchises' pre-absence windows and evaluation sets. This also removes overlap within a team-season, where one player's spell games are another player's pre-absence games.
- **Features.** Every predictor is computed from the spell's pre-absence window, or for game-level availability, from information published before that game. Spell length, co-absence and any spell-period statistic are never predictors.
- **Fixed regularization.** Learned models use a fixed ridge penalty (1.0 on standardized features, standardization computed within the training fold). No hyperparameter is tuned on evaluation data.
- **Repeated games.** The spell, not the possession or game, is the unit of evaluation. Each spell's score is the mean over its evaluation possessions. Summaries average spells equally. Inference resamples or permutes franchises.

### Targets

- **T1, play-type mix:** the probability assigned to each evaluation possession's play type (8 categories).
- **T2, play-type relationships:** the unit-length 28-cell fingerprint of the evaluation games. A spell enters T2 only if its evaluation games pass the registered inclusion rule. The number of spells excluded is reported.
- **T3, initiator distribution (secondary, S2 only):** the probability assigned to each evaluation possession's initiator among the players available for that game.

---

## 4. Forecasts (required changes 1 and 2)

**Notation:**
- B_pre: players × 8 initiation matrix over the pre-absence window; p is the absent player.
- mix(B): column sums of B divided by the total.
- unit(A): the 28 off-diagonal cells of fingerprint A divided by their Euclidean norm.
- A_pre: the fingerprint of B_pre. A_loo: the fingerprint of B_pre with row p set to zero.
- All mixes are smoothed as 0.995·mix + 0.005/8.

### T1: play-type mix forecasts (scored on identical evaluation possessions)

| Forecast | Definition | Information used |
|---|---|---|
| **F0 Pre-absence mix** | mix(B_pre) | Team pre-absence distribution |
| **F1 Mechanical removal baseline** | mix(B_pre with row p zeroed) | Absent player's initiations only |
| **F1+ Mechanical removal, all inactive** | For each evaluation game, mix(B_pre with the rows of p and every player on that game's pregame inactive list zeroed) | Adds the official pregame inactive list |
| **F2 Learned conventional** | normalize(F1+ + γ·(F0 − F1+)), where γ = sigmoid(θᵀx_conv) | Partial retention of the absent player's play types, learned LOFO from conventional features x_conv (Section 5) |
| **F2L Conventional + scalar SI** | As F2, with L_pre added to x_conv | Isolates the value of the Structural Influence *magnitude* |
| **F3 SI-informed (primary SI forecast)** | normalize(F2L ⊙ exp(β·c)), where c_k = Σ_j [unit(A_loo) − unit(A_pre)]_kj, centered to mean zero across the 8 types, and β = β0 + β1·L_pre, learned LOFO | Adds the *predicted change in each play type's relationships*. A type whose total association is predicted to rise after the removal (more shared initiators among those who remain) is allowed to become more or less frequent, with the sign and size learned rather than assumed |
| F3b (secondary SI variant) | The absent player's pre-absence volume in type k is redistributed across types j in proportion to exp(η·unit(A_loo)_kj); η is learned LOFO | An alternative pre-specified way to use relationships. Reported but not part of the primary test |

**Why F3 differs from mechanical removal.** Mechanical removal changes only marginal frequencies. The leave-one-out fingerprint describes how the remaining initiators' play types relate to one another. That is information about which types are run by the same players and are therefore likely to be substituted together, which mechanical removal does not contain. F3 tests whether that relational information improves the point forecast of the marginal mix. Nothing is assumed about whether it can.

### T2: play-type relationship forecasts (scored as cosine distance to unit(A_eval))

| Forecast | Definition |
|---|---|
| **G0 No relationship change (mechanical baseline)** | unit(A_pre). Frequencies may change, relationships do not |
| **G1 SI leave-one-out** | unit(A_loo) |
| G2 Learned conventional blend | unit((1−λ)·unit(A_pre) + λ·unit(A_loo)), with λ = sigmoid(φᵀx_conv), learned LOFO |
| G3 Learned blend with SI | As G2, with L_pre added to the features |

A noise floor is reported for context: the cosine distance between fingerprints of two disjoint pre-absence samples of the same size as E.

---

## 5. Conventional features (required change 2)

All are computed per spell from the pre-absence window only, keyed by player ID.

| Feature | Definition | Source |
|---|---|---|
| Initiation share | Player's initiations / team initiations, 8 types | `full_edges` |
| Usage rate | (FGA + 0.44·FTA + TOV) by the player / same team total during his on-court seconds | `pbp_v3` + `rotation` |
| Minutes per game | Sum of rotation stint durations / games played | `rotation` |
| Points per game | Points credited to the player / games played | `pbp_v3` |
| On/off offense | Team points per possession with the player on court minus off court | Lineup possessions |
| On/off net | On/off offense minus on/off points allowed per defensive possession | Lineup possessions |
| Pre-absence games | n_pre | Window |
| Pregame inactive load (game-level, T1 only) | Pre-absence initiation share of teammates on that game's pregame inactive list | `boxscore` `InactivePlayers` |

x_conv = {initiation share, usage, minutes, points, on/off offense, on/off net, log n_pre}. The pregame inactive load enters F1+ directly.

---

## 6. Primary tests and pass/fail criteria

The three primary tests form one family with Holm correction at α = 0.05. A test **passes** only if (a) its point estimate favors Structural Influence, (b) the franchise cluster-bootstrap 95% interval excludes zero, and (c) its Holm-adjusted permutation p-value is below 0.05. A result can pass statistically and still be practically negligible, so each test also reports a pre-specified practical measure.

### P1. Does Structural Influence improve the forecast of the post-absence play-type mix?

- **Statistic:** spell-level Δ_P1 = LL(F2) − LL(F3), where LL is the mean natural-log loss over the spell's evaluation possessions. Positive favors Structural Influence. Summary: the unweighted mean over spells.
- **Inference:** franchise cluster bootstrap (2,000) for the interval. Franchise-level sign-flip permutation (10,000) of franchise-mean Δ for p.
- **Practical measure:** gap closure = [LL(F2) − LL(F3)] / [LL(F2) − LL(oracle)], where the oracle is the evaluation set's own empirical mix (an in-sample upper bound). Practically meaningful if gap closure ≥ 10%.
- **Decomposition (reported, not tested):** F1 vs F0, F1+ vs F1, F2 vs F1+, F2L vs F2 (scalar magnitude), F3 vs F2L (relationship content), F3b vs F2L.
- **Pre-specified heterogeneity:** Spearman(Δ_P1, L_pre), expected positive if relationship information matters most where load is high.

### P2. Does the leave-one-out predict post-absence relationships better than assuming no relationship change?

- **Statistic:** spell-level Δ_P2 = cos_dist(G0, A_eval) − cos_dist(G1, A_eval). Positive favors Structural Influence.
- **Inference:** as in P1.
- **Practical measure:** the share of spells where G1 beats G0, and Δ_P2 relative to the noise floor.
- **Reported:** G3 vs G2, which tests whether the magnitude of Structural Influence tells a forecaster how far to move from G0 toward G1 beyond what conventional features tell it.
- **Pre-specified heterogeneity:** Spearman(Δ_P2, L_pre).

### P3. Does Structural Influence predict the magnitude of reorganization beyond conventional statistics, out of sample?

- **Outcomes (spell level, from evaluation games):**
  - Y1: realized structural displacement, 1 − cos(unit(A_pre), unit(A_eval)), size-adjusted by subtracting the spell's own noise median (two disjoint pre-absence samples of size |E|).
  - Y2: forecast staleness, LL(F2) on the evaluation set minus the cross-fitted log-loss of F0 on held-out pre-absence games (5 folds by game). This measures how much worse the best conventional scouting forecast becomes after the absence.
- **Models:** ridge regression with LOFO predictions. Model C uses x_conv. Model C+SI uses x_conv + L_pre.
- **Statistic:** ΔR²_oos = out-of-sample R²(C+SI) − R²(C), and Δρ_oos, the change in out-of-sample Spearman between predictions and outcomes.
- **Inference:** a franchise-block permutation of L_pre (1,000 permutations), re-running the full LOFO procedure each time, gives p. A franchise cluster bootstrap of the LOFO predictions gives the interval.
- **Primary outcome:** Y1. Y2 is reported with the same criteria as a co-primary sensitivity analysis, outside the Holm family.

---

## 7. Secondary tests

### S1. Offensive predictability, with label-contamination controls (required change 3)

**Forecastability (operational definition of predictability).** For each period (pre-absence window or spell), compute the leave-one-game-out log-loss of each game's play types under the mix of the period's other games. To equalize sample size, the pre-absence period uses only its most recent n_s games. Then:
- ΔPred = spell − pre. Negative means the offense became more predictable from in-period film.
- **Test:** Spearman(ΔPred, L_pre), size-partial and controlling for initiation share. Franchise permutation and bootstrap as above.

Reported descriptors, not interpreted as predictability:
- Play-type entropy.
- Initiator Herfindahl index.
- Game-to-game Jensen-Shannon volatility.

**Label checks.** All are reported for S1, and the first, second and fifth are also applied to P1 and P2.
1. **Season-specific estimates** for 2022-23, 2023-24 and 2024-25 separately. The 2024-25 labels come 82.5% from the inferrer, against 0% in 2022-24 (verified). A result driven by one label regime is reported as such.
2. **Label-regime shift check.** Per spell, the change from pre-absence to spell in label-source shares (`proxy_calibrated`, `foul_tendency_relabeled`, `inferrer`), mean label confidence, and the share of untyped possessions (`OTHER` or blank). Their correlation with L_pre is reported, and they are added as covariates in a sensitivity model.
3. **Reliable-label subsets:**
   - (a) possessions with label confidence ≥ 0.75 (top quartile in every season);
   - (b) excluding the confidence bands where pick-and-roll labels are outcome-dependent (0.35 and 0.48).
4. **Collapsed taxonomy.** Pick-and-roll, drive and pull-up are merged into one on-ball creation category (6 categories). This neutralizes the outcome-dependent pick-and-roll assignment.
5. **Label-free analogs.**
   - Forecastability of shot location, using 5 zones from `pbp_v3` distance, value and x/y: rim under 4 ft, short 4 to 14 ft, mid-range, corner 3, above-the-break 3.
   - Forecastability of initiator identity.

The pre-calibration label field (`pt_pre`) is mostly empty or `OTHER` (verified), so it cannot serve as an alternative label set. That limitation is stated, not worked around.

**S1 passes** only if the full-sample criterion is met and the sign is the same in all three seasons, in the collapsed taxonomy, and in at least one label-free analog.

### S2. Value of early post-absence film

Updated forecasts U_k for k = 1 to 5 use a Dirichlet update: prior = forecast F (F2 or F3), with concentration κ learned LOFO, plus the counts from spell games 1 to k. Every U_k is scored on the same evaluation set E.

Reported:
- The gain LL(F) − LL(U_k) by k.
- Whether the gain rises with L_pre (Spearman, size-partial).
- Whether an F3 prior still beats an F2 prior after k games.

The same procedure is applied to T3, the initiator distribution, with mechanical removal of p and the inactive players as the prior. **No Structural Influence initiator forecast is pre-specified, because the earlier profile-based absorber forecast failed. T3 tests only how fast film should replace the pre-absence report.**

### S3. Offensive efficiency (secondary; not central)

**Outcomes, label-free:**
- Points per possession (all possessions, `poss_all`).
- Turnover rate.
- Free-throw possession rate.
- Expected points per shot (league-season make probability by shot value and distance bin).
- Shot-making residual.

**Model:**
- Spell-level change (evaluation games minus pre-absence games) regressed on L_pre and x_conv.
- Opponent strength: each opponent's points allowed per possession in its games before that date.
- Home share and rest days.
- Franchise cluster bootstrap and permutation.
- Robustness: the 986 player-season pool (present versus absent games), not time-ordered.

**Power statement:** with 148 spells, a spell-level correlation below about 0.23 is unlikely to be detected. Prior estimates of the structure-to-efficiency link are below 0.08 in absolute value.

### S4. Defensive attention (secondary; never described as exploitation)

From the matchup files, per offensive player and game: attention share, meaning the share of opponents' total matchup time spent on him, and switches onto him.

Reported:
- The correlation, across a team's players, between change in initiation share and change in attention share (pre-absence to evaluation games).
- How fast attention converges (games 1 to 5 versus 6 onward).
- Whether L_pre moderates either.

The association between attention reallocation and opponent points per possession is listed as exploratory and confounded by opponent quality. **Matchup time is evidence of where defenders were assigned, not of whether the assignment worked.**

---

## 8. Descriptive analysis D1

- Mean absolute realized change by cell, separately for spells above and below the median L_pre.
- **Predicted and unexpected components:** the realized change (evaluation games) is projected onto the predicted change, and the share of squared length left in the residual is reported, along with its rank correlation with L_pre.
- **Within-spell stability:** the cosine distance between fingerprints of the first and second halves of the evaluation games, minus the same split of the pre-absence window.

---

## 9. Case studies

**Rule (fixed before any outcome):** the two highest-L_pre spells not among the 11 cases in the "When a Hub Sits" appendix, plus the unused spells nearest the 50th and 25th percentiles of L_pre. Each case reports:
- F0 to F3 log-loss on its evaluation set;
- G0 and G1 distances;
- its forecastability change;
- label-regime shift;
- efficiency and attention outcomes.

---

## 10. What would answer the central question

| Result | Interpretation |
|---|---|
| P1 or P2 passes, with practical measures met | Structural Influence improves a held-out forecast of how the offense will be organized, beyond mechanical removal and conventional statistics |
| P3 passes, P1 and P2 fail | It tells an opponent *how much* to distrust its pre-absence scouting report, but not *what* will replace it |
| P1, P2 and P3 all fail | No evidence that it adds forecasting information beyond conventional statistics and mechanical removal, despite its in-sample association with realized displacement |
| S3 or S4 results | Reported as secondary either way. They cannot by themselves answer the central question or support a claim of exploitation |

---

## 11. Compute and outputs

- **Runtime:** parsing raw play-by-play and rotation files for three seasons takes a few minutes. Fingerprints for 148 evaluation sets plus the noise floors take a few minutes. LOFO fits and permutations are fast. Estimated total under 20 minutes, with progress printed at each stage.
- **Scripts (to be written):**
  - `step0_integrity.py`
  - `build_features.py`
  - `primary_forecasts.py` (P1, P2, P3)
  - `secondary_tests.py` (S1 to S4, D1)
  - `cases.py`
- **Outputs:** CSV per stage, hashes of the evaluation sets, and a results report.

Nothing in Sections 2 to 9 has been executed.
