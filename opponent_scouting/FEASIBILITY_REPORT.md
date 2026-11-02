# Feasibility Gate: Can Structural Influence Identify Offensive Vulnerabilities for Opponent Scouting?

Status: feasibility assessment only. **The analysis plan in Section 5 is superseded by `ANALYSIS_PLAN_REVISED.md`.** The revision corrects the claim in Section 3 that Structural Influence cannot improve a point forecast of the post-absence play-type mix, and renames the "injury-report baseline" to the "mechanical removal baseline". No outcome analysis has been run.

## Bottom line

The existing data can test three of the four objectives, and one only partly. It cannot test the version of the question that matters most to a defensive coach: whether a defense recognized a specific offensive change and responded to it with a specific action.

| Objective | Feasible? | Why |
|---|---|---|
| 1. Identify the offensive changes | **Yes** | Absence spells, play-type initiation edges, and the fingerprint machinery already exist for 148 time-ordered spells |
| 2. Test offensive predictability | **Yes**, with one measure dropped | Per-game play-type mixes and initiator shares are available. Possession-to-possession play-type *combinations* are not reliably observed |
| 3. Test whether defenses benefit | **Partly** | Opponent points, possessions, turnovers, shot value and shot distance are available per possession. *How* the defense played (coverage, matchups per possession, contests) is not |
| 4. Test the scouting application | **Yes** for structure, **unknown** for efficiency | Pre-absence forecasts can be built and scored. A market or injury-report baseline (betting lines) does not exist in the data |

One result from the gate itself shapes everything that follows. On the existing 148 pre-absence spells, the absent player's pre-absence **initiation share does not predict how much the offense reorganizes** (Spearman +0.029). Pre-absence Structural Influence does, and it keeps that power after controlling for initiation share (partial Spearman +0.369). For structural change, Structural Influence carries information that initiation volume does not. Whether that information reaches anything a defense cares about is the open question. Prior evidence leans against an efficiency effect: in the 986 player-season pool, absorption versus the change in points per possession is −0.077. In the within-game on-off panel it is −0.039.

---

## 1. Data inventory

All paths are read-only. Grain and coverage were checked directly, not assumed.

| Source | Grain | Fields relevant here | Coverage | Known defects |
|---|---|---|---|---|
| `full_edges.parquet` | game × team × player × play type | Initiation counts (8 play types), regular season or playoff | 2022-23 to 2025-26 | Source of the published Structural Influence |
| `twoway_possessions_by_id.parquet` | possession (651,730) | Offense and opponent, initiator, play type, points, outcome (made 2, made 3, miss, free throws, turnover), period, score margin, offensive and defensive five-man lineups | 2022-23 to 2024-25 regular season, typed possessions only | Possessions without one of the 8 play types are excluded (about 20% of all possessions) |
| `poss_all.parquet` + `poss_meta.parquet` (graph extract) | possession (1,096,179) | Offense, defense, points, shots made and attempted, outcome, lineups, play type and label confidence | 2022-23 to 2025-26, regular season and playoffs | 4.4% of possessions carry a stray third team code. Clock fields do not measure duration, so pace and shot clock are unusable. The `ppp` field is missing for 17.5% of 2024-25, so points should be used directly |
| `events.parquet` | play-by-play event (2.52M) | Shot made or missed, shot value, **shot distance (100% coverage on shots)**, turnovers, fouls, free throws, substitutions | 2022-23 to 2025-26 | No blocks or steals as separate events |
| `games.parquet` | game | Date, home team, away team | All seasons | 2 placeholder games without dates |
| `data/raw/matchups_*.json` | game × offensive player × defender | **Matchup minutes, partial possessions, switches onto the player, points and field goals in the matchup** | 5,230 games: full regular seasons 2022-23 to 2025-26 plus playoffs | Game-level aggregate from NBA tracking. Not linked to possessions or play types |
| `defensive_style_index_*.json` | team-season | Switch, drop and help scores | All seasons | **Self-labeled "inferred from public aggregates, not observed coverage."** Not scheme data |
| `primary_defender_id` (in `poss_meta`) | possession field | Nominal primary defender | Present on every possession | **Constant within game × initiator (0 of 106,218 pairs ever change).** It is a game-level aggregate, not a per-possession assignment |
| Pre-absence spell outputs (`When a Hub Sits\case_study`) | spell | 148 spells, 28 franchises, 65 team-seasons, 3,649 spell games; pre-absence Structural Influence, realized displacement, co-absence | 2022-23 to 2024-25 | 8 spells (179 games) at or above Structural Influence 0.10, and 21 at or above 0.05 |

**Not in the data:** betting lines or point spreads, an injury report with announcement timing, defensive coverage type per possession (drop, switch, hedge, blitz), per-possession defender assignment, player tracking (spacing, contest distance, closeout speed), shot-clock time, and play sequences within a possession. The `what_came_next` field is a two-hop relation, not the adjacent action.

**Label caveats that matter for defensive outcomes:**
- Pick-and-roll labels are outcome-dependent: label confidence 0.35 corresponds to 0% field-goal makes, and 0.48 to 95%.
- Calibration changed 53.7% of labels.
- The play-type inferrer labeled none of the 2022-24 possessions and 69 to 79% of the 2024-26 possessions.

Play-type points per possession are therefore contaminated by the labeling process itself. Any "defense against pick-and-roll" result would partly measure how labels were assigned.

---

## 2. The specific feasibility questions

**Can the existing possession and play-type data identify the defensive response to a particular offensive action?** No.

The data record what the offense initiated and what happened: points, shot value, distance, turnover. They do not record what the defense did on that possession. No field gives per-possession coverage, and the primary-defender field never changes within a game. The defensive style index is inferred from season aggregates and is explicitly not observed coverage.

The matchup files are the only direct evidence of defensive choices. They show, per game, how long each defender guarded each offensive player and how often defenders switched onto him. That supports a game-level question: *did opponents redirect their defensive attention toward the players who absorbed the absent player's role?* It does not support an action-level question: *did the defense change how it guarded a pick-and-roll?*

**Can individual games be reliably linked to absence spells and opponent performance?** Yes.

Every spell game has a game id, date, opponent, home or away status, verified absence of the player, and possession-level offensive results against that opponent. Pre-game opponent strength can be computed from earlier games only. Rest days and back-to-backs can be computed from dates.

**Are sample sizes sufficient?**

- **Structural and predictability questions (148 spells, 28 franchises):** adequate. A spell-level rank correlation near 0.25 to 0.30 is detectable with franchise-clustered inference. The existing reorganization result (+0.353) was detected comfortably.
- **Efficiency as a continuous function of Structural Influence (148 spells, 3,649 games):** marginal. Effects corresponding to a correlation below about 0.25 at the spell level would likely be missed. Prior estimates of the structure-to-efficiency link are below 0.08 in absolute value.
- **The "hub absence versus low-load absence" contrast:** underpowered. Only 8 spells sit above the high-load threshold. With 8 treated clusters, only very large efficiency differences could be distinguished from noise, and cluster-robust inference with 8 clusters is itself unreliable. The 986 player-season pool (63 hubs, 27 franchises) has more power but is not time-ordered.
- **Play-type-specific defensive results:** sample sizes are adequate, but the label contamination above makes them uninterpretable as defensive performance.

**Which questions cannot be answered?**

1. Whether a defense *recognized* a specific structural change and *adjusted its coverage*. No coverage data exist.
2. Whether any particular defensive adjustment works better against a reorganized offense. Nothing records which adjustment was used.
3. Whether Structural Influence adds information *beyond the market or the injury report*. There are no betting lines and no injury-announcement timing. The available conventional baselines are box-score and play-by-play quantities: initiation share, points, minutes, and on-off ratings computed from pre-absence games.
4. Whether play-type-specific defensive efficiency changes. Labels are outcome-dependent.
5. Shot quality beyond shot value, distance and action subtype. There are no contest or spacing data.

**Proxies this assessment will not substitute for the original question:**
- The defensive style index as scheme.
- The primary-defender field as a per-possession assignment.
- Play-type points per possession as "defense against that action."
- Matchup-time reallocation as "exploitation." It is evidence of attention, not of success.

---

## 3. Precise definitions proposed for the analysis

All spell-level measures compare the pre-absence window with the spell, as in the pre-absence forecast study. Structural Influence, the fingerprint, the shuffle null, the cosine distance and the inclusion rules are unchanged.

### Offensive change (Objective 1)

- **Predicted change:** unit-length leave-one-out fingerprint minus unit-length pre-absence fingerprint (28 cells).
- **Realized change:** unit-length spell fingerprint minus unit-length pre-absence fingerprint.
- **Predicted component:** projection of the realized change onto the predicted change.
- **Unexpected component:** the residual. Its share of the realized change's squared length is the fraction of the reorganization the leave-one-out did not anticipate.
- **Within-spell consistency:** split each spell into its first and second halves by date. Report the cosine distance between the two halves' fingerprints, benchmarked against the same split of the pre-absence window.

### Predictability (Objective 2)

Each measure is defined per team-game, then averaged within the pre-absence window and within the spell.

- **Play-type entropy:** Shannon entropy of the team's initiation mix across the 8 play types. Lower means a narrower menu.
- **Initiator concentration:** Herfindahl index of initiation shares across players. Higher means fewer players run the offense.
- **Game-to-game volatility:** Jensen-Shannon divergence between consecutive games' play-type mixes.
- **Forecastability (the operational definition of predictability for a defense):** the average log-loss of predicting each possession's play type, and separately its initiator, from the team's previous 10 games only. Lower log-loss means a scout using recent film would have guessed more of what came. This is the only measure treated as "predictability." The others are reported as descriptors and are not assumed to make an offense easier to defend.
- **Dropped:** diversity of play-type combinations within a possession. The data do not reliably record the sequence of actions within a possession.

### Defensive outcomes (Objective 3)

Measured on all possessions from `poss_all`, not only typed possessions:

- Opponent points allowed per possession.
- Turnover rate.
- Free-throw possession rate.
- **Expected points per shot:** league make probability by season, shot value and shot distance, shrunk by action subtype. This is the model already built for the halftime-minutes paper.
- **Shot-making residual:** actual minus expected points.

Play-type points per possession is reported only as a flagged exploratory table.

### Defensive attention (Objective 3, recognition component)

From the matchup files, per offensive player and game:
- The share of the opponent's total matchup time spent on that player.
- Switches onto him.

**Attention follows absorption:** the correlation, across a team's players, between each player's change in initiation share (pre-absence to spell) and his change in attention share.

### Scouting value (Objective 4)

Three pregame forecasts of each spell game's play-type mix and initiator shares, using information available before that game:
- **(a) Naive:** the pre-absence mix.
- **(b) Injury-report baseline:** the pre-absence mix with the absent player's initiations removed and the rest renormalized. This uses only his initiation share.
- **(c) Updated:** baseline (b) blended with the spell games observed so far.

**Important structural point:** the leave-one-out fingerprint behind Structural Influence is computed by deleting the player's row, which is the same information as baseline (b). Structural Influence therefore cannot produce a better *point forecast* of the post-absence mix than (b). What it can provide is a forecast of **how wrong (b) will be**. The scouting test asks whether pre-absence Structural Influence predicts baseline (b)'s forecast error, and therefore how quickly a staff should discard its pre-injury scouting report in favor of new film.

---

## 4. Conventional baselines that Structural Influence must beat

All are computed from the pre-absence window only:

- Initiation share.
- Points per game.
- Minutes per game.
- Field-goal attempts per game.
- The team's on-court minus off-court points per possession with the player in the pre-absence window (a talent and impact proxy).
- Number of games missed so far.
- Co-absence.

Losing a high-usage scorer can lower efficiency simply because a good player is gone. Any efficiency effect attributed to structure must survive these controls.

---

## 5. Analysis plan (awaiting authorization)

All inference treats the franchise as the cluster: franchise-block permutation of the spell-level predictor and franchise cluster bootstrap. Game-level models add spell random intercepts or spell-clustered errors. Every forecast uses only prior games.

| Test | Hypothesis | Unit, n | Outcome | Key predictor and controls | Pass criterion |
|---|---|---|---|---|---|
| **H1a** | Reorganization concentrates in identifiable play-type pairs | Spell, 148 | Cell-level realized change | Descriptive: cells ranked by mean absolute change, with high and low load separated | Descriptive, no pass/fail |
| **H1b** | A meaningful share of reorganization is unanticipated by the leave-one-out | Spell, 148 | Unexpected-component share | Structural Influence (does the anticipated share rise with load?) | Descriptive. Report the distribution and its rank correlation with load |
| **H1c** | Post-absence structure is stable within the spell | Spell, 148 | First-half versus second-half spell distance minus the pre-absence split benchmark | Structural Influence | Report. Instability would undercut any scouting use |
| **H2** | Higher-load absences make offenses more forecastable | Spell, 148 | Change in play-type and initiator log-loss (spell minus pre) | Structural Influence; size, co-absence, initiation-share controls | Franchise-permutation p < 0.05 **and** interval excluding 0, beyond initiation share |
| **H3a** | Higher-load absences lower offensive efficiency beyond talent loss | Team-game, about 3,649 spell + pre games | Points per possession, turnover rate, expected points per shot, shot-making residual | Structural Influence × spell, team-season fixed effects, pre-game opponent defensive rating, home or away, rest, co-absence, all Section 4 baselines | Same criterion. **Prior evidence predicts a null** |
| **H3b** | Efficiency falls more when the predicted reorganization materializes | Spell, 148 | Change in points per possession | Direction match × Structural Influence, same controls | Same criterion |
| **H3c** | Opponents redirect defensive attention toward absorbers | Player × spell, matchup files | Change in attention share | Change in initiation share; Structural Influence as moderator | Report the attention-follows-absorption correlation, its speed (games to converge) and whether load predicts it. **Evidence of attention, not of exploitation** |
| **H3d** | Faster attention reallocation goes with lower opponent efficiency | Spell, 148 | Change in points per possession | Attention-follows-absorption, controls | Exploratory only, confounded by opponent quality |
| **H4** | Structural Influence predicts how wrong the injury-report forecast will be | Spell game, about 3,649 | Log-loss of baseline (b) and of the updated forecast | Structural Influence beyond initiation share and the other baselines | Same criterion as H2 |
| **H4b** | Early film is worth more after high-load absences | Spell game | Log-loss gain from (b) to (c) after k = 1 to 5 games | Structural Influence | Same criterion |
| **Robustness** | Efficiency link on the larger non-time-ordered pool | Player-season, 986 | Points per possession, present versus absent | Load, size controls, baselines | Reported as secondary |
| **Cases** | Illustration | 4 spells | All of the above | Fixed rule: the 2 highest-load spells with co-absence below 0.20, plus 2 low-load spells drawn by percentile | Descriptive. Rule fixed before outcomes |

**Label-sensitive outputs:** H1 and H2 use play-type labels as the offense's own structure, which is the same use as in the published paper. H3 uses only label-free outcomes: points, turnovers, shot value, distance, free throws. Play-type-specific defensive efficiency is listed as exploratory and flagged.

**Compute cost:** no new shuffle-null standardization is needed except H1c, which uses the existing fingerprint machinery on 148 spells × 2 halves. The whole plan should run in under 15 minutes, with progress printed during the run.

---

## 6. What a positive or negative answer would look like

- **Structure, predictability and scouting (H1, H2, H4) positive, efficiency (H3a, H3b) null:** Structural Influence tells an opponent *how much* its pre-injury scouting report will go stale, and possibly that the offense becomes easier to anticipate. There is no evidence that this costs the offense points. That would support an extension section in "When a Hub Sits" on scouting value, not a claim of exploitability.
- **H3a positive beyond baselines:** the first evidence that structural reorganization is competitively relevant. It would justify a new paper, framed observationally.
- **Everything null except H1:** reorganization is real but not actionable for defense. This is consistent with the efficiency boundary in both prior papers, and no further publication is warranted.
- **H3c positive and H3d null:** defenses notice who takes over, but noticing does not show up in points. Interesting, but observational and not a coaching recommendation.

Objectives that remain **unanswerable** with any outcome: whether a coverage change caused any defensive result, which adjustment is best, and whether any of this beats the betting market.

---

## 7. Data that would close the gaps

| Missing | What it would enable | Source |
|---|---|---|
| Per-possession coverage (drop, switch, hedge, blitz, zone) | Objective 3 as originally posed: defensive response to specific actions | Tracking providers (Second Spectrum), team video tagging |
| Per-possession defender assignment and contest distance | True shot quality and matchup-level exploitation | NBA tracking |
| Pregame point spreads and totals | A market baseline, the real "beyond what is already known" test | Historical odds archives |
| Injury report timing (announced versus game-time) | Whether opponents had time to prepare | NBA official injury reports |
| Non-outcome-dependent play-type labels | Play-type-specific defensive efficiency | Synergy, or re-labeling with a rule that does not use the result |

---

## 8. Decision requested

Approve the analysis plan as written, approve a subset, or revise it. Nothing in Section 5 has been run.
