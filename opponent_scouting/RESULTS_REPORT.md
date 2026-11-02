# Can Structural Influence Identify Offensive Vulnerabilities for Opponent Scouting? Results

**Central question.** Does Structural Influence give an opponent information about how an offense will reorganize that conventional player statistics and simple removal of the absent player's activity do not provide?

**Answer.** Not in a form an opponent can use for play-type scouting.
- Structural Influence does not improve a held-out forecast of what the offense will run (P1) or which play types will be run together (P2).
- It shows a borderline signal for *how much* the offense will reorganize (P3). That signal passes the permutation test but fails the pre-registered bootstrap criterion, so it is not established.
- Every secondary result that does reach significance is either explained by the play-type labels, conventional information, or early film, or it fails its own pass rule.

Plan documents: `ANALYSIS_PLAN_REVISED.md` and `PLAN_ADDENDUM.md` (temporal leakage, inactive-list timing, and the gap-closure definition, all fixed before execution).

---

## 1. Sample and integrity

**Sample:**
- 148 pre-absence spells, 28 franchises, 2022-23 to 2024-25 (51, 43 and 54 spells by season).
- The evaluation set is spell games 6 onward: 2,909 team-games and 260,630 typed possessions. Every forecast is scored on identical possessions (counts hash `be4c0cfb7c2f5dbb`; game-list hash `2624744e7c83c877`).

**Integrity checks (all passed):**

| Check | Result |
|---|---|
| I1 label agreement, `full_edges` vs `poss_meta` | 99.1% (threshold 95%), so `full_edges` was kept |
| I2 coverage of spell team-games | play-by-play and rotation 100%; matchups 99.9%; possession labels 100% |
| I3 absent-player IDs found in rotation and play-by-play | 100% |
| I4 identical evaluation sets | hashed, as above |
| I5 valid forecasts | every forecast checked to be a proper distribution with no zero mass |

**Conventional features (pre-absence window, means):**
- Initiation share 0.103; usage 0.197.
- 23.7 minutes and 11.5 points per game.
- On/off offense +0.003 and on/off net −0.002 points per possession.

---

## 2. Primary tests (Holm family)

| Test | Estimate (favors SI if positive) | 95% CI | Perm. p | Holm p | Practical measure | Pass |
|---|---|---|---|---|---|---|
| **P1** play-type mix, LL(F2) − LL(F3) | +0.00002 | [−0.00007, +0.00009] | 0.72 | 0.87 | gap closure **0.08%** [−0.43%, +0.48%] vs 10% threshold | **No** |
| **P2** relationships, dist(G0) − dist(G1) | +0.0032 | [−0.0050, +0.0106] | 0.44 | 0.87 | G1 beats G0 in **49%** of spells | **No** |
| **P3** displacement magnitude, ΔR²_oos (C+SI minus C) | +0.035 | [−0.058, +0.117] | 0.010 | **0.030** | R²_oos 0.121 to 0.156; Δρ +0.02 | **No** (CI includes 0) |

### P1: play-type mix

Mean spell log-loss on the evaluation possessions:

| Forecast | Log-loss |
|---|---|
| F0 pre-absence mix | 1.87114 |
| F1 mechanical removal | 1.87105 |
| F2 learned conventional | 1.87048 |
| F2L + scalar SI | 1.87048 |
| F3 + SI relationships | 1.87047 |
| F3b redistribution variant | 1.87576 |
| Oracle (evaluation set's own mix) | 1.85217 |

The whole attainable range between the plain pre-absence mix and the in-sample ceiling is 0.019 nats, about 1%. Within that range:
- Mechanical removal of the absent player gains nothing (+0.00009, p = 0.80).
- Learned partial retention of the absent player's play types gains a little (+0.00057 [+0.00028, +0.00090], p = 0.002).
- Neither the magnitude of Structural Influence (F2L) nor its relationship content (F3) adds anything.
- The redistribution variant F3b is significantly worse than F2L (−0.0053, p = 0.0001).

Heterogeneity: Spearman(Δ_P1, L_pre) = +0.04.

### P2: relationship structure

- All 148 evaluation sets pass the inclusion rule.
- Mean distance to the evaluation fingerprint: G0 (no change) 0.145; G1 (leave-one-out) 0.141; noise floor 0.085.
- Learning how far to move from G0 toward G1 does not benefit from Structural Influence (G3 vs G2: +0.00001, p = 0.90).
- Spearman(Δ_P2, L_pre) = +0.10.

### P3: magnitude of reorganization

- **Y1 (structural displacement, primary).** Adding L_pre to the conventional features raises out-of-sample R² from 0.121 to 0.156. The permutation p is 0.010 (Holm 0.030), but the franchise bootstrap interval includes zero, so the pre-registered rule is not met.
- **Y2 (forecast staleness, co-primary sensitivity).** No gain: ΔR² −0.016 [−0.124, +0.053], p = 0.71.

---

## 3. Sensitivity analyses (outside the Holm family)

**Forward chaining.** 2023-24 is trained on 2022-23, and 2024-25 is trained on 2022-23 and 2023-24. That scores 97 spells; the 51 spells from 2022-23 cannot be scored.

| Test | Forward chaining | LOFO on the same 97 spells |
|---|---|---|
| P1 | −0.00002 [−0.00025, +0.00016], gap closure −0.10% | −0.00002 [−0.00016, +0.00009] |
| P2 (no learned parameters) | +0.0047 [−0.0058, +0.0133] | identical |
| G3 vs G2 | −0.00007 [−0.00024, +0.00012] | n/a |
| P3 Y1, ΔR²_oos | +0.044 [−0.036, +0.131] (R² −0.024 to +0.020) | n/a |
| P3 Y2, ΔR²_oos | +0.042 [−0.017, +0.111] | n/a |

Forward chaining does not change any conclusion. The P3 point estimate has the same sign and size as under LOFO, so the borderline magnitude signal is not an artifact of training on later seasons. It is also not significant.

**Post-game inactive record (F1+, pregame timing unverified).**
- Removing every player on the box-score inactive list does not beat removing the absent player alone: LL(F1) − LL(F1+) = −0.0007 [−0.0027, +0.0016].
- Rebuilding the F2-to-F3 chain on F1+ leaves P1 null: +0.00005 [−0.00003, +0.00012], p = 0.20.

**Label checks for P1 and P2:**

| Check | P1 | P2 |
|---|---|---|
| 2022-23 | +0.00007, p 0.25 | +0.0005, p 0.93 |
| 2023-24 | +0.00007, p 0.44 | +0.0104, p 0.18 |
| 2024-25 | −0.00008, p 0.37 | +0.0002, p 0.98 |
| Regime-adjusted mean | +0.00002 | +0.0032 |
| Collapsed taxonomy (PNR, DRIVE and PULL_UP merged) | −0.000004, p 0.90 | n/a |

**Label-regime finding (new).** In 2024-25 the share of inferrer-generated labels falls by **42 percentage points on average** (sd 28) between a player's pre-absence games and his absence games. In 2022-23 and 2023-24 the change is zero. The 2024-25 labeling source therefore changes within the season. Any 2024-25 comparison of play-type labels across dates mixes offensive change with labeling change. It does not alter the conclusions above, because P1 and P2 are null in every season, but it matters for any future use of these labels.

---

## 4. Secondary tests

### S1: offensive predictability (fails its pass rule)

Leave-one-game-out log-loss, spell minus pre-absence (negative means more predictable). Partial Spearman with L_pre, controlling for initiation share and window length:

| Version | ρ | 95% CI | p |
|---|---|---|---|
| All labels | **−0.187** | [−0.344, −0.041] | 0.024 |
| 2022-23 / 2023-24 / 2024-25 | −0.154 / −0.389 / −0.199 | | 0.28 / 0.015 / 0.14 |
| With regime-shift covariates | −0.196 | [−0.363, −0.050] | 0.023 |
| Labels with confidence ≥ 0.75 | −0.070 | [−0.229, +0.085] | 0.43 |
| Excluding confidence 0.35 and 0.48 | −0.159 | [−0.324, −0.008] | 0.056 |
| Collapsed taxonomy | −0.155 | [−0.318, −0.003] | 0.063 |
| **Label-free: shot zones** | **+0.062** | [−0.111, +0.234] | 0.46 |
| **Label-free: initiator identity** | **+0.131** | [−0.044, +0.300] | 0.12 |

The play-type labels say high-Structural-Influence absences make offenses more predictable. Both label-free measures have the opposite sign, and the effect disappears in high-confidence labels. Under the pre-registered rule S1 fails. The most defensible reading is that the apparent predictability gain is carried by how possessions are labeled, not by observable changes in where shots come from or who initiates.

### S2: value of early film

**Play types:**
- Updating with spell games 1 to 5 improves the forecast only slightly (+0.0003 after one game, +0.0023 after five, prior concentration about 1,000 possessions).
- An F3 prior never beats an F2 prior (k = 1 to 5: all differences about 0.00002, p ≥ 0.14).
- The gain does not rise with L_pre (partial ρ between 0.00 and +0.10).

**Initiators (T3):**
- Early film is very informative: the log-loss gain is **0.134 after one game, 0.201 after two, 0.233 after three, 0.269 after four, 0.309 after five**.
- The gain does not rise with Structural Influence (partial ρ −0.02 to −0.11).

The pre-absence report's picture of *who* initiates goes stale immediately. Its picture of *what* gets run does not.

### S3: efficiency (secondary; minimum detectable ρ about 0.23)

Spell minus pre-absence change, partial Spearman with L_pre, controlling for conventional features, opponent strength, home share and rest:

| Outcome | ρ | 95% CI | p |
|---|---|---|---|
| Points per possession | −0.040 | [−0.212, +0.166] | 0.62 |
| Turnover rate | +0.033 | [−0.168, +0.252] | 0.70 |
| Free-throw possession rate | +0.161 | [−0.046, +0.333] | 0.061 |
| Expected points per shot | −0.073 | [−0.257, +0.120] | 0.40 |
| Shot-making residual | +0.091 | [−0.079, +0.280] | 0.30 |

Robustness pool (915 player-seasons, present versus absent games, season-level L with look-ahead): partial ρ(L, ΔPPP | opponent) = −0.087. No efficiency effect is detected.

### S4: defensive attention (matchup time; not evidence of exploitation)

- Across a team's players, the change in initiation share and the change in attention share are almost perfectly aligned: mean within-team ρ = +0.92 [+0.91, +0.93]. Much of this is mechanical, because players who play and initiate more also accumulate more matchup time. It shows that defensive assignments track the new usage, not that defenses anticipated it.
- Attention in games 1 to 5 already resembles attention in games 6 onward (mean ρ = +0.54 [+0.49, +0.58]).
- Moderation by L_pre is weak: −0.169 [−0.316, +0.001], p = 0.044 for alignment; −0.059, p = 0.45 for convergence.
- Exploratory and confounded: Spearman(alignment, ΔPPP) = −0.17.

---

## 5. Descriptive (D1)

- **Which relationships change.** The largest mean absolute cell changes, among high-L spells, are SPOT_UP~CUT (0.191), POST_UP~SPOT_UP (0.165), DRIVE~CUT (0.131) and DRIVE~POST_UP (0.126). Every cell changes more in high-L spells than in low-L spells.
- **Predicted vs unexpected.** Projected onto the leave-one-out prediction, a median **94%** of the realized change's squared length is unexpected. The mean cosine between predicted and realized change is +0.18. The predicted share is larger when L_pre is larger: ρ(unexpected share, L_pre) = −0.27 and ρ(cosine, L_pre) = +0.17.
- **Within-spell stability.** Absence periods are less stable than pre-absence periods: the first-half versus second-half fingerprint distance is +0.052 higher [+0.023, +0.086], p = 0.002. This is unrelated to L_pre (ρ = +0.07).

---

## 6. Case studies (rule fixed in advance)

| | D. Ayton (POR 2024-25) | J. Embiid (PHI 2023-24) | H. Jones (NOP 2024-25) | J. Richardson (MIA 2023-24) |
|---|---|---|---|---|
| Rule | highest L_pre not previously studied | second highest | nearest median | nearest 25th percentile |
| L_pre | 0.138 | 0.118 | 0.014 | 0.007 |
| Initiation share | 0.111 | 0.273 | 0.091 | 0.088 |
| Evaluation games / possessions | 23 / 2,047 | 19 / 1,669 | 39 / 3,481 | 18 / 1,622 |
| LL F0 / F1 / F2 / F3 | 1.859 / **1.839** / 1.847 / 1.848 | 1.879 / **1.862** / 1.865 / 1.864 | 1.866 / 1.868 / 1.866 / 1.866 | 1.880 / 1.879 / 1.880 / 1.879 |
| LL oracle | 1.814 | 1.849 | 1.832 | 1.873 |
| dist G0 → G1 (noise) | 0.355 → **0.259** (0.044) | 0.629 → **0.461** (0.071) | 0.088 → 0.101 (0.097) | 0.164 → 0.172 (0.048) |
| Y1 displacement | 0.311 | 0.559 | −0.008 | 0.117 |
| Change in inferrer label share | −0.47 | 0 | −0.20 | 0 |
| Predictability change, labels / zones / initiators | −0.071 / −0.063 / +0.160 | −0.036 / −0.042 / +0.180 | +0.016 / −0.011 / −0.023 | +0.015 / +0.011 / +0.046 |
| ΔPPP | +0.003 | −0.090 | +0.010 | +0.005 |
| Unexpected share of change | 0.73 | 0.73 | 0.99 | 1.00 |

**Reading:**
- In the two high-load cases the leave-one-out moved the relationship forecast well toward what happened. The G1 improvement over G0 was 0.10 and 0.17, several times the noise floor. About a quarter of the realized change lay in the predicted direction.
- In both cases simple mechanical removal (F1) was the best play-type mix forecast. The learned retention model and Structural Influence each made it slightly worse.
- In the median and low cases nothing moved and no forecast helped.
- The Ayton case falls inside the 2024-25 label shift (inferrer share −0.47), so its play-type changes are partly labeling changes.
- These four cases fit the pooled finding: Structural Influence flags the absences after which the structure changes a lot, and in those cases it gets part of the direction right. The pooled P2 test shows this does not generalize across the 148 spells.

---

## 7. Front-office interpretation

1. **The play-type scouting report survives an absence.** For rotation players missing 15 or more games, an opponent's pre-absence play-type mix is within about 1% of the best possible constant forecast. Re-weighting it for the missing player, mechanically or with Structural Influence, does not help.
2. **Who initiates is what changes, and early film shows it.** One game of film improves the initiator forecast by 0.13 nats, and five games by 0.31. That is two orders of magnitude more than any play-type adjustment. Structural Influence does not tell a scout which teams need this more.
3. **Structural Influence is at most a flag for "expect a bigger reshuffle."** That is the borderline P3 result, and the Ayton and Embiid cases illustrate it. It is not reliable enough to act on alone and says little about what replaces the old structure.
4. **Nothing here supports a claim of exploitable vulnerability.** No efficiency change is associated with Structural Influence. Matchup time follows the new usage, which is evidence of where defenders were assigned, not of whether that worked.

## 8. Recommendation

**No new paper.** The central question has a clear negative answer under held-out, leakage-controlled, label-checked tests.

A short extension section in "When a Hub Sits" (or a brief research note) is justified. It would report:
- the null P1 and P2 forecasts;
- the borderline magnitude signal (P3), consistent with the paper's existing claim that Structural Influence tracks how much an offense reorganizes but not what replaces it;
- the stability of the play-type mix and the value of early initiator film;
- the 2024-25 within-season label-source shift, which affects any label-based work on that season.

## 9. Files

**Scripts (in this folder):**
- `build_inputs.py` (integrity checks, raw-file parsing, features)
- `primary_forecasts.py`
- `secondary_tests.py`
- `cases.py`

**Results:**
- `primary_results.json`, `primary_spell_results.csv`
- `secondary_results.json`, `secondary_spell_results.csv`
- `d1_cells.csv`, `cases.csv`

**Logs:** `%TEMP%\supp_audit\scout_build.log`, `scout_primary.log`, `scout_secondary.log`, `scout_cases.log`.

**Deviations from the plan, disclosed:**
- **Forecast regularization.** Penalties are applied to the sum of spell log-losses, not the mean, so the fixed penalty of 1.0 does not force every learned forecast to its baseline.
- **S1 window equalization.** Pre-absence and spell windows are equalized at min(n_spell, n_pre) games, because some pre-absence windows are shorter than the spell.
- **S4 sample.** S4 uses teammates with at least 20 initiations in either window.
- **Scripts consolidated.** The planned `step0_integrity.py` and `build_features.py` are combined in `build_inputs.py`.
