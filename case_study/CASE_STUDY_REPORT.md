# Pre-Absence Forecasting with Structural Influence: An Applied Case Study

Companion analysis to "When a Hub Sits." The 986 player-season confirmatory result is unchanged and is not re-estimated here.

## Bottom line

A genuinely pre-absence forecast can be built from the existing data, and it works for magnitude, mostly works for pattern among clean hub cases, and does not work for identifying who absorbs the missing player's initiations.

- Across all 148 eligible real absence spells (2022-23 to 2024-25, 28 franchises), Structural Influence computed only from games before the absence ranks the realized reorganization: size-partial Spearman +0.353 (franchise cluster-bootstrap 95% interval [+0.209, +0.465]; franchise-block permutation p = 0.0005, the floor for 2,000 permutations). Controlling for teammates who were also missing raises it to +0.393 [+0.241, +0.508]. In the 31 spells with little co-absence it is +0.535 [+0.208, +0.754].
- The pre-absence measure ranks absences at least as well as the full-season measure, which uses absence-period data (+0.357 versus +0.288 raw).
- All 8 spells with pre-absence load at or above 0.10 moved the offense beyond their own noise line. That is useful as a flag. The noise line itself is permissive in a time-ordered design: 41% of low-load absences also crossed it.
- Among the 6 high-load cases studied in detail, 2 are clean hits on both magnitude and pattern (Brunson, Anthony Davis). One has the pattern right but a smaller magnitude than predicted (Booker). One has the magnitude right but the pattern wrong (Wembanyama). Two are confounded by heavy simultaneous roster loss (Poeltl, Maxey).
- Among the 5 low-load cases, 4 were accurate low-disruption forecasts. One (Langford) moved more than his own noise, but the change did not resemble his removal and coincided with other absences.
- The "who absorbs it" forecast failed. The pre-absence teammate with the most similar initiation profile was the realized top absorber in 2 of 11 cases, both low-disruption, and 0 of 6 high-load cases.

The practical answer to the question: yes, a team could look at a player before he is hurt and get a useful estimate of how much its offensive structure would change, and for clean hub absences, a usable hint about which play-type couplings would move. It would not get a reliable answer about who takes over, and it would get nothing about points.

---

## 1. Methodology

### Definitions (unchanged from the Structural Influence paper and the absence registration)

- **Initiation matrix B:** player by 8 play types (transition, pick-and-roll, drive, post-up, spot-up, cut, putback, pull-up), from the INITIATED edge table (`full_edges.parquet`, regular season), the same source as the published L(p).
- **Association:** O[i,j] = sum over players of min(B[p,i], B[p,j]).
- **Standardized fingerprint A:** (O - E0) / sd0 under the fixed both-margins token shuffle, diagonal zero.
- **Structural Influence:** L = 1 - cos(A, A with the player's row zeroed), on the 28 off-diagonal cells.
- **Presence:** ON_COURT-verified. A player is present in a game if he appears in any offensive five-man lineup for his team in that game.
- **Partition inclusion:** at least 300 initiations of the 8 types and at least 6 players with 20 or more.
- **Balanced displacement (Amendment A1):** m = min(spell games, floor(pre games / 2)); D_real = mean of 1 - cos(A(m pre games), A(m spell games)); the null uses two disjoint m-game draws from pre games.

### What is new (documented departures)

1. **Time ordering.** The published L(p) and the 986 study use the whole season. Here, for each absence spell, everything on the prediction side comes from games the player played *before* the spell started, in the same team-season. The null also comes only from those pre games. Nothing after the spell is used anywhere.
2. **Spell unit.** The 986 study splits a season into all present games versus all absent games. Here the absence is a single consecutive spell of at least 15 team games. The first eligible spell per player-team-season is used.
3. **Monte Carlo draws.** L_pre uses 200 shuffles per fingerprint (the paper used 1,000). D_real uses 40 balanced replicates at 80 shuffles each, and case decompositions use 300. A recomputation of L for the cases at 300 shuffles agrees closely for hubs (Davis 0.371 vs 0.348, Brunson 0.213 vs 0.221, Booker 0.125 vs 0.127). Low-load values are noisy at this level (Kenrich Williams 0.061 vs 0.026, Pokusevski 0.028 vs 0.057). For low-load players, the rank among hubs is meaningful and the second decimal is not.
4. **Pattern comparison uses unit-length fingerprints.** Standardized cells grow with the square root of sample size, so raw cell differences between a shorter window and a longer one mostly reflect sample size. Every cell-level comparison therefore uses the 28-vector scaled to unit length, the same normalization the cosine distance applies. With raw cells, a pure-noise placebo matched the predicted change at correlations of 0.6 to 0.8 for some players. With unit vectors the placebo mean is near zero in every case.
5. **Two new descriptive quantities.** *Co-absence* is the share of the pre-window offense that also went missing: the sum over teammates of pre-window initiation share times the drop in their presence rate from the pre window to the spell. The *low-load benchmark* is the distribution of excess displacement across the 140 pool spells with L_pre below 0.10. It captures what a typical non-hub absence looks like in this window design, including within-season drift and roster churn.

### Pattern diagnostics per case

- **Predicted change:** unit(A_loo) - unit(A_pre), where A_loo zeroes the player's row in the pre window. This is pre-absence information.
- **Realized change:** unit(A_spell) - unit(A_pre).
- **Direction match:** the Pearson correlation of the two 28-vectors.
- **Sampling placebo:** the same correlation, with the realized change replaced by the difference between a random pre-window subset and its complement (30 draws). This is the match pure sampling noise produces.
- **Specificity rank:** the realized change correlated with each teammate's own leave-one-out change. Rank 1 means the realized reorganization looks more like this player's removal than any teammate's.

### Reading a cell

A negative standardized association between two play types means they are initiated by different players more than the shuffle expects (role separation). A positive one means the same players initiate both. A predicted positive change on a negative cell means removing the player weakens that separation.

---

## 2. Case-selection rule

Fixed in `stage1_select.py` and executed before any outcome was computed. The selection files were hashed (`selection_hashes.txt`) before stage 2 ran.

**Eligible spell:** seasons 2022-23 to 2024-25, regular season. The spell is a run of at least 15 consecutive known team games with the player ON_COURT-absent, after his first game for that team. Games with missing or thin lineup data (fewer than 40 lineup possessions) count as unknown: they neither break nor count toward a spell. A spell that runs to season's end is kept only if the player never appears for another team later that season. The pre window must contain at least 20 games played and at least 50 initiations by the player. Both pre and spell partitions must clear the registered inclusion rule.

**Result:** 148 eligible spells, 28 franchises.

**Primary cases (8):** the three highest pre-absence L spells, then the spells nearest the 90th, 75th, 50th, 25th and 10th percentiles of pre-absence L in the pool, with distinct players.

**Circularity disclosure.** The three highest-load spells (Anthony Davis, Jakob Poeltl, Jalen Brunson) are all in the July 23-player registered core, whose season-level outcomes were known before this analysis. The selection rule did not use those outcomes. Even so, a **supplementary set** was fixed before stage 2: the next three highest-load spells outside the July core (Devin Booker, Victor Wembanyama, Tyrese Maxey). Of the 8 pool spells at or above L = 0.10, 5 are July-core players (Davis, Poeltl, Brunson, Ayton, Embiid).

**Selection uses absence-period data only for sample size:** spell length and the partition inclusion rule. A team would not know in advance how long an absence will last. The forecast itself (L_pre) does not depend on spell length.

---

## 3. Look-ahead audit

| Variable | Available before the absence? | Used for |
|---|---|---|
| L_pre (pre-window Structural Influence) | Yes | Prediction |
| Player's pre-window initiation share, own play-type mix, share of each team play type | Yes | Prediction |
| Predicted cell changes (unit A_loo - unit A_pre) | Yes | Prediction |
| Absorber candidates: teammates who played in one of the last 5 team games before the spell, with at least 100 pre initiations, ranked by similarity of initiation mix | Yes | Prediction |
| L ≥ 0.10 high-load cut | Yes (defined in the Structural Influence paper) | Classification |
| Spell start date | Known when the absence starts | Window definition |
| Spell length, spell inclusion | No (sample size only) | Eligibility only |
| D_real, own null, excess, realized cells, team mix in spell, teammate gains | No | Outcome |
| Co-absence, newcomers | No | Post-absence explanation |
| Low-load benchmark (other spells' outcomes) | No | Evaluation benchmark |
| Full-season L(p) from the paper | **No: includes teammates' absence-period initiations** | Context only |
| Structural role label (Organizer, Shaper, etc.) | **No: full-season usage and residual** | Context only |

---

## 4. Case table

L_pre pct is the percentile within the 148-spell pool. Excess is D_real minus the player's own null median. "vs low-load" is the percentile of the case's excess among the 140 low-load spells. Direction is the pattern match, with the placebo 95th percentile in brackets.

| Player | Team, season | Pre games | L_pre (pct) | Spell | Games | D_real | Own null p95 | Excess | vs low-load | Co-absence | Direction [placebo p95] | Specificity | Classification |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A. Davis | LAL 2022-23 | 24 | 0.371 (100) | Dec 18 2022 to Jan 24 2023 | 20 | 0.271 | 0.145 | +0.199 | 92 | 0.18 | 0.88 [0.37] | 1 of 11 | Accurate high-disruption |
| J. Poeltl | TOR 2023-24 | 47 | 0.302 (99) | Mar 5 to Apr 14 2024 | 19 | 0.445 | 0.110 | +0.378 | 100 | 0.52 | 0.47 [0.76] | 1 of 16 | Confounded |
| J. Brunson | NYK 2024-25 | 61 | 0.213 (99) | Mar 7 to Apr 5 2025 | 15 | 0.312 | 0.209 | +0.200 | 92 | 0.06 | 0.75 [0.49] | 1 of 9 | Accurate high-disruption |
| K. Williams | OKC 2022-23 | 53 | 0.061 (90) | Mar 1 to Apr 9 2023 | 21 | 0.124 | 0.313 | +0.024 | 32 | 0.14 | 0.01 [0.66] | 13 of 16 | Accurate low-disruption |
| A. Pokusevski | OKC 2022-23 | 31 | 0.028 (75) | Dec 29 2022 to Mar 26 2023 | 41 | 0.137 | 0.317 | +0.041 | 48 | 0.09 | 0.46 [0.59] | 3 of 13 | Accurate low-disruption |
| I. Livers | DET 2023-24 | 20 | 0.014 (51) | Jan 15 to Apr 12 2024 | 32 | 0.131 | 0.251 | -0.018 | 3 | 0.30 | 0.22 [0.66] | 8 of 13 | Accurate low-disruption |
| R. Langford | SAS 2022-23 | 32 | 0.007 (26) | Jan 25 to Mar 2 2023 | 16 | 0.230 | 0.213 | +0.090 | 72 | 0.20 | 0.37 [0.72] | 3 of 13 | Non-specific disruption (underpredicted by own-noise test) |
| N. Clowney | BKN 2024-25 | 37 | 0.004 (11) | Jan 29 to Mar 6 2025 | 15 | 0.061 | 0.147 | +0.001 | 9 | 0.11 | 0.54 [0.48] | 2 of 15 | Accurate low-disruption |
| D. Booker (supp.) | PHX 2022-23 | 28 | 0.125 (97) | Dec 27 2022 to Feb 4 2023 | 21 | 0.142 | 0.117 | +0.080 | 68 | 0.15 | 0.87 [0.42] | 1 of 13 | Pattern right, magnitude overpredicted |
| V. Wembanyama (supp.) | SAS 2024-25 | 46 | 0.112 (96) | Feb 20 to Apr 13 2025 | 30 | 0.229 | 0.142 | +0.153 | 91 | 0.04 | 0.29 [0.38] | 2 of 15 | Magnitude right, pattern wrong |
| T. Maxey (supp.) | PHI 2024-25 | 52 | 0.108 (95) | Mar 4 to Apr 13 2025 | 22 | 0.143 | 0.114 | +0.077 | 67 | 0.41 | 0.66 [0.54] | 3 of 17 | Confounded |

**How the classification labels were assigned.** "High predicted" means L_pre ≥ 0.10, the high-load cut from the Structural Influence paper. Realized magnitude is read against two benchmarks: the player's own pre-window noise (registered), and the low-load benchmark, which is stricter because it includes drift and churn. Pattern is read from the direction match against its placebo and from the specificity rank. "Confounded" means co-absence above 0.40, where at least two-fifths of the pre-window offense was also gone. No other thresholds were introduced.

---

## 5. Case studies

### 5.1 Anthony Davis, LAL 2022-23 (accurate high-disruption, pattern right)

**Pre-absence prediction.** Window: Oct 18 to Dec 16, 2022, 24 games. Davis had 453 initiations, 19.6% of the team's. L_pre = 0.371, the highest in the pool. Davis initiated 52% of the Lakers' post-ups, 40% of their cuts and 25% of their pick-and-rolls, but only 6% of their spot-ups. The leave-one-out says the Lakers' fingerprint depended on Davis keeping post-up and spot-up in separate hands. Predicted changes: post-up / spot-up separation weakens (unit cell -0.58, predicted change +0.59); drive / cut separation strengthens (-0.23, predicted -0.36); drive / post-up separation weakens (-0.31, predicted +0.32). The pre-absence absorber candidate was LeBron James (mix similarity 0.87).

**Actual absence.** Dec 18, 2022 to Jan 24, 2023, 20 games, 1,899 team initiations. D_real = 0.271 against an own-null median of 0.072 and 95th percentile of 0.145 (above all null draws). Excess +0.199, the 92nd percentile of low-load absences. Co-absence 0.18: Lonnie Walker IV (present 92% of pre games, 35% of spell games) and Austin Reaves (100% to 40%).

**What reorganized.** The largest realized cell changes were drive / cut -0.49 (predicted -0.36), post-up / spot-up +0.46 (predicted +0.59) and spot-up / cut +0.20 (predicted +0.10). Three of the five largest predicted changes were among the five largest realized. Team mix: post-ups fell from 9.7% to 7.5% of initiations and drives rose from 19.2% to 23.2%. Volume gains per game: Dennis Schröder +9.3 (3.7 to 13.1), Thomas Bryant +7.1 (2.6 to 9.7, including +2.9 in pick-and-roll and post-up, Davis's top two types), and LeBron James +5.4. Walker (-8.1) and Reaves (-4.1) lost volume, consistent with their own absences.

**Prediction versus reality.** Magnitude and pattern both matched: direction 0.88 against a placebo 95th percentile of 0.37, and the realized change looked more like Davis's removal than any of 10 teammates'. The absorber forecast missed. James did gain in Davis's types (+1.9 per game), but the largest gainer in those types was Bryant, a low-volume player before the absence.

### 5.2 Jakob Poeltl, TOR 2023-24 (confounded)

**Pre-absence prediction.** Window: Oct 25, 2023 to Mar 3, 2024, 47 games. Poeltl had 348 initiations, 8.0% of the team's. L_pre = 0.302. He initiated 30% of Toronto's cuts, about 11% each of its pick-and-rolls, drives and post-ups, and almost no spot-ups (0.1%). Predicted: the spot-up / cut separation weakens sharply (unit cell -0.71, predicted change +0.66), plus smaller changes involving cuts.

**Actual absence.** Mar 5 to Apr 14, 2024, 19 games, season-ending, with 2 unknown games in the span. D_real = 0.445 against an own-null 95th percentile of 0.110. Excess +0.378, above every low-load spell. Co-absence 0.52, the most severe among the cases: Pascal Siakam (present 72% of pre games, 0% of spell games), OG Anunoby (57% to 0%), Scottie Barnes (98% to 0%), Dennis Schröder (81% to 0%), Precious Achiuwa, Malachi Flynn and Chris Boucher. Siakam, Anunoby and Achiuwa left during the pre window itself, so the pre window spans two different rosters.

**What reorganized.** The predicted headline cell did move as forecast: spot-up / cut +0.57 against +0.66 predicted. But post-up / spot-up (+0.42, predicted -0.10) and pick-and-roll / cut (-0.40, predicted -0.03) also moved, and neither appears in Poeltl's leave-one-out. Post-ups fell from 9.9% to 5.1% of team initiations. Gainers: Kelly Olynyk +8.5 per game (+4.5 in pick-and-roll and drive), Gradey Dick +7.2, Immanuel Quickley +6.4, and players who were not in the pre window.

**Prediction versus reality.** The forecast said "large," and the result was large, but the overall direction match (0.47) sits inside the sampling placebo (95th percentile 0.76). With half the pre-window offense gone, this case cannot attribute the reorganization to Poeltl. It should not be presented as a hit.

### 5.3 Jalen Brunson, NYK 2024-25 (accurate high-disruption, cleanest case)

**Pre-absence prediction.** Window: Oct 22, 2024 to Mar 6, 2025, 61 games. Brunson had 1,199 initiations, 22.0% of the team's. L_pre = 0.213. He initiated 45% of the Knicks' drives, 42% of their pull-ups, 21% of their post-ups and 17% of their pick-and-rolls. Predicted: the spot-up / pull-up separation weakens (unit cell -0.45, predicted change +0.43), spot-up / cut separation strengthens (predicted -0.29), and transition / drive separation weakens (predicted +0.20). Absorber candidates: Cameron Payne (similarity 0.93), then Karl-Anthony Towns (0.77).

**Actual absence.** Mar 7 to Apr 5, 2025, 15 games. D_real = 0.312 against an own-null 95th percentile of 0.209 (above all draws). Excess +0.200, the 92nd percentile of low-load spells. Co-absence 0.06, the cleanest of the high-load cases (only Miles McBride's presence fell, from 85% to 47%).

**What reorganized.** Spot-up / pull-up moved +0.41 against +0.43 predicted. Pick-and-roll / drive moved +0.27 (predicted +0.14). One unpredicted change: post-up / spot-up -0.36 (predicted +0.02). The clearest mix shift is in pull-ups, which fell from 9.9% to 3.6% of team initiations, while pick-and-roll rose from 24.3% to 26.4% and transition from 10.1% to 12.1%. OG Anunoby took the largest share: +6.2 initiations per game (11.9 to 18.1), including +4.2 in drive and pick-and-roll. Landry Shamet gained +5.1 and Towns +2.0.

**Prediction versus reality.** Magnitude correct, pattern correct (direction 0.75 against placebo 95th percentile 0.49; specificity rank 1 of 9). The absorber forecast missed: Payne's volume in Brunson's types fell slightly (-0.5 per game). The realized absorber, Anunoby, was not among the top three profile matches.

### 5.4 Kenrich Williams, OKC 2022-23 (accurate low-disruption)

**Pre-absence prediction.** Window: Oct 19, 2022 to Feb 28, 2023, 53 games. Williams had 296 initiations, 5.8% of the team's. L_pre = 0.061, the 90th percentile of the pool but below the high-load cut. Recomputed at 300 shuffles it is 0.026, so the value is Monte Carlo noisy. His mix was spread out (32% spot-up, 16% pick-and-roll, 16% pull-up, 13% cut), and he supplied at most 12% of any team play type. The model says the Thunder were not structurally dependent on him.

**Actual absence.** Mar 1 to Apr 9, 2023, 21 games, season-ending. D_real = 0.124 against an own-null median of 0.100 (95th percentile 0.313). Excess +0.024, the 32nd percentile of low-load spells. Co-absence 0.14.

**What reorganized.** Little. Team mix moved by at most 1.3 percentage points in any type. Volume was spread across Isaiah Joe (+4.0 per game), Ousmane Dieng (+3.8), Dario Šarić (+3.2) and Jaylin Williams (+2.9). Both Thunder players named J. Williams were resolved by player ID.

**Prediction versus reality.** Accurate low-disruption. The direction match (0.01) is meaningless because there was no change beyond noise to match. The absorber candidate ranked second, Jaylin Williams, tied for the largest gain in Kenrich Williams's top types (+1.8 per game).

### 5.5 Aleksej Pokusevski, OKC 2022-23 (accurate low-disruption)

**Pre-absence prediction.** Window: Oct 19 to Dec 27, 2022, 31 games. Pokusevski had 230 initiations, 7.7% of the team's. L_pre = 0.028 (75th percentile). His mix: 34% spot-up, 18% pick-and-roll, 17% cut. His largest share of any team play type was 20% of cuts.

**Actual absence.** Dec 29, 2022 to Mar 26, 2023, 41 games. D_real = 0.137 against an own-null median of 0.096 (95th percentile 0.317). Excess +0.041, the 48th percentile of low-load spells. Co-absence 0.09.

**What reorganized.** Small, diffuse changes. Jaylin Williams went from 0.4 to 4.6 initiations per game, Isaiah Joe +4.0, Josh Giddey +3.8 and Jalen Williams +3.0.

**Prediction versus reality.** Accurate low-disruption. The absorber forecast missed: Kenrich Williams was the closest profile match and gained +0.4 per game in Pokusevski's types.

### 5.6 Isaiah Livers, DET 2023-24 (accurate low-disruption under heavy churn)

**Pre-absence prediction.** Window: Nov 20, 2023 to Jan 12, 2024, 20 games. Livers had 104 initiations, 5.6% of the team's. L_pre = 0.014 (51st percentile). Spot-ups were 45% of his initiations, and he supplied 13% of the team's spot-ups.

**Actual absence.** Jan 15 to Apr 12, 2024, 32 known games, season-ending, with 11 unknown games in the span. The spell crosses the trade deadline, and the data show no later appearance for another team. D_real = 0.131 against an own-null median of 0.149. Excess -0.018, the 3rd percentile of low-load spells.

**What reorganized.** The roster churned heavily. Co-absence was 0.30 (Killian Hayes 90% to 25%, Alec Burks 95% to 31%, Bojan Bogdanović 70% to 25%), and newcomers supplied 27% of spell initiations (Simone Fontecchio, Evan Fournier, Malachi Flynn). The structural fingerprint still did not move beyond noise.

**Prediction versus reality.** Accurate low-disruption. This is also a useful negative control: heavy roster churn did not by itself create structural displacement here. The absorber forecast missed: both top candidates, Burks and Bogdanović, left in the same window.

### 5.7 Romeo Langford, SAS 2022-23 (non-specific disruption)

**Pre-absence prediction.** Window: Oct 19, 2022 to Jan 23, 2023, 32 games. Langford had 200 initiations, 6.6% of the team's. L_pre = 0.007 (26th percentile). Drives were 39% of his initiations, but he supplied only 11% of the team's drives. The model says almost nothing depended on him.

**Actual absence.** Jan 25 to Mar 2, 2023, 16 games. D_real = 0.230 against an own-null 95th percentile of 0.213, so the own-noise test is crossed (97.5th percentile). Excess +0.090, the 72nd percentile of low-load spells. Co-absence 0.20: Tre Jones (present 100% of pre games, 44% of spell games), Devin Vassell (50% to 6%) and Josh Richardson (75% to 31%).

**What reorganized.** Drive / cut -0.40 and drive / pull-up +0.32, neither of them in Langford's leave-one-out (predicted -0.01 and +0.04). Tre Jones lost 9.9 initiations per game. Malaki Branham gained 6.6, Keita Bates-Diop 5.8, Blake Wesley 5.5 and Devonte' Graham, not in the pre window, 5.9.

**Prediction versus reality.** By the registered own-noise test this is an underprediction. But the change does not look like Langford's removal (direction 0.37 inside the placebo band; rank 3 of 13), and it coincides with the absence of the team's main initiator. It is best read as a disruption the model correctly did not assign to Langford, not as a miss on Langford.

### 5.8 Noah Clowney, BKN 2024-25 (accurate low-disruption)

**Pre-absence prediction.** Window: Oct 23, 2024 to Jan 27, 2025, 37 games. Clowney had 288 initiations, 9.0% of the team's. L_pre = 0.004 (11th percentile). Spot-ups were 52% of his initiations, and he supplied 17% of the team's spot-ups.

**Actual absence.** Jan 29 to Mar 6, 2025, 15 games. D_real = 0.061, essentially equal to the own-null median of 0.060. Excess +0.001, the 9th percentile of low-load spells. Co-absence 0.11.

**What reorganized.** Nothing beyond noise. Volume went to Trendon Watford (+7.0 per game), D'Angelo Russell (+4.7) and Ziaire Williams (+2.4).

**Prediction versus reality.** Accurate low-disruption. The top absorber candidate, Ziaire Williams, was the largest gainer in Clowney's top types (+1.8 per game). This is one of only two absorber hits, and it is in a case where little changed.

### 5.9 Devin Booker, PHX 2022-23 (supplementary; pattern right, magnitude overpredicted)

**Pre-absence prediction.** Window: Oct 19 to Dec 25, 2022, 28 games. Booker had 638 initiations, 24.2% of the team's. L_pre = 0.125 (97th percentile). He initiated 50% of Phoenix's transition plays, 36% of its pull-ups, 32% of its pick-and-rolls and 23% of its drives. Predicted: the transition / spot-up separation weakens (unit cell -0.44, predicted change +0.41), and the cut / pull-up separation weakens (predicted +0.19).

**Actual absence.** Dec 27, 2022 to Feb 4, 2023, 21 games. D_real = 0.142 against an own-null 95th percentile of 0.117 (95th percentile). Excess +0.080, the 68th percentile of low-load spells. Co-absence 0.15 (Cameron Payne 82% to 10%, Landry Shamet 68% to 24%).

**What reorganized.** Transition / spot-up moved +0.42 against +0.41 predicted. Cut / pull-up moved +0.18 against +0.19 predicted. Four of the five largest predicted cell changes were among the five largest realized. Transition fell from 7.8% to 4.5% of team initiations and post-ups rose from 12.2% to 14.6%. Gainers: Duane Washington Jr. +5.1 per game (+2.8 in pick-and-roll and pull-up), Dario Šarić +4.4, Mikal Bridges +3.8 (+2.6) and Chris Paul +3.6 (+2.3).

**Prediction versus reality.** The pattern forecast was the best of any case (direction 0.87 against a placebo 95th percentile of 0.42; specificity rank 1 of 13). The magnitude was smaller than a 97th-percentile load would suggest: it cleared Booker's own noise but sat near the middle of what typical non-hub absences produce. The pre-absence candidates Paul and Bridges did gain in Booker's types, but the largest gainer was Washington Jr., a low-volume player before the absence.

### 5.10 Victor Wembanyama, SAS 2024-25 (supplementary; magnitude right, pattern wrong)

**Pre-absence prediction.** Window: Oct 24, 2024 to Feb 12, 2025, 46 games. Wembanyama had 854 initiations, 20.6% of the team's. L_pre = 0.112 (96th percentile). He initiated 49% of the Spurs' post-ups, 26% of their pull-ups, 25% of their cuts, 22% of their spot-ups and 21% of their pick-and-rolls. That is an unusually broad mix for a single player. Predicted: the drive / post-up separation weakens (unit cell -0.37, predicted change +0.36), and transition / post-up weakens (predicted +0.16).

**Actual absence.** Feb 20 to Apr 13, 2025, 30 games, season-ending. D_real = 0.229 against an own-null 95th percentile of 0.142. Excess +0.153, the 91st percentile of low-load spells. Co-absence 0.04.

**What reorganized.** The offense moved, but mostly in cells the leave-one-out did not flag. Post-up / spot-up went from neutral (unit cell 0.00) to strongly separated (-0.42, predicted 0.00). Spot-up / pull-up moved +0.30 (predicted -0.03). Pick-and-roll / post-up moved -0.18 (predicted 0.00). The predicted drive / post-up cell moved in the right direction but by about a third (+0.13 against +0.36). Drives rose from 16.0% to 22.1% of team initiations, while pull-ups fell from 9.3% to 5.3% and cuts from 8.1% to 5.7%. De'Aaron Fox, who joined by midseason trade so his pre-window per-game figure covers games before he arrived, gained 4.9 per game. Sandro Mamukelashvili gained 4.3, including +2.8 in Wembanyama's top types, and Stephon Castle 3.6.

**Prediction versus reality.** The magnitude forecast was right. The pattern forecast was not (direction 0.29, inside the placebo band). Removing Wembanyama's own rows predicts what disappears with him. It does not predict that the lineup that replaced him, with drives up six points of share and Fox added, would split post-ups and spot-ups into different hands. This is the clearest example of the model predicting how much but not what.

### 5.11 Tyrese Maxey, PHI 2024-25 (supplementary; confounded)

**Pre-absence prediction.** Window: Oct 23, 2024 to Mar 3, 2025, 52 games. Maxey had 1,162 initiations, 24.8% of the team's. L_pre = 0.108 (95th percentile). He initiated 41% of the 76ers' drives, 42% of their pull-ups, 26% of their transition plays and 21% of their pick-and-rolls. Predicted: cut / pull-up separation weakens (predicted +0.19), spot-up / pull-up weakens (+0.21), and spot-up / cut strengthens (-0.22).

**Actual absence.** Mar 4 to Apr 13, 2025, 22 games, season-ending. D_real = 0.143 against an own-null 95th percentile of 0.114. Excess +0.077, the 67th percentile of low-load spells. Co-absence 0.41: Kelly Oubre Jr. (92% to 18%), Paul George (65% to 5%), Joel Embiid (31% to 0%), Eric Gordon (65% to 0%), Caleb Martin (48% to 0%) and Guerschon Yabusele (92% to 64%).

**What reorganized.** Spot-up / cut -0.29 (predicted -0.22) and cut / pull-up +0.23 (predicted +0.19) matched. Drive / post-up +0.25 (predicted +0.08) was larger than forecast. Pull-ups fell from 10.1% to 6.1% of team initiations. Quentin Grimes gained 13.0 initiations per game (+5.9 in drive and pick-and-roll), Jared Butler 9.9 (+6.2), and Lonnie Walker IV 6.9.

**Prediction versus reality.** Partial pattern match (0.66 against placebo 95th percentile 0.54), but two teammates' leave-one-outs matched the realized change as well or better (rank 3 of 17). With 41% of the pre-window offense also gone, the case is not attributable to Maxey.

---

## 6. Prediction versus reality summary

**Magnitude.** Among the 11 cases, the Spearman correlation between pre-absence L and realized excess is +0.79 (all 11) and +0.71 (primary 8). These are descriptive. With 8 to 11 points chosen by a stratified rule, they are not a test. The pool-level result is the relevant statistic:

| Pool check (148 spells, 28 franchises) | Spearman | 95% interval (franchise bootstrap) |
|---|---|---|
| Pre-absence L vs D_real, raw | +0.357 | [+0.209, +0.470] |
| Size-partial (spell games, pre games) | +0.353 | [+0.209, +0.465] |
| Pre-absence L vs excess over own null | +0.299 | [+0.125, +0.451] |
| Partial, also controlling co-absence | +0.393 | [+0.241, +0.508] |
| Spells with co-absence < 0.10 (n = 31, 18 franchises) | +0.535 | [+0.208, +0.754] |
| Full-season L (uses absence-period data) vs D_real | +0.288 | not computed |

Franchise-block permutation p = 0.0005 for each of the first three rows, the floor for 2,000 permutations.

The pool is drawn from the same three seasons as the 986 study, so it is not independent confirmation. What it adds is time ordering: the forecast uses no information from the absence or after it.

**Pattern.** In 4 of 6 high-load cases the direction match exceeded the placebo 95th percentile: Davis, Brunson, Booker and Maxey. In 3 of them it also beat every teammate's leave-one-out: Davis, Brunson, Booker. It failed for Wembanyama, and it was uninterpretable for Poeltl. Where the pattern was right, the forecast identified the specific play-type couplings that moved: post-up / spot-up for Davis, spot-up / pull-up for Brunson, transition / spot-up and cut / pull-up for Booker. In every high-load case at least one large realized change was absent from the forecast. The leave-one-out sees what leaves with the player. It does not see how the replacements reorganize.

**Absorbers.** The pre-absence profile-match candidate was the realized top gainer in the player's top two play types in 2 of 11 cases: Kenrich Williams (Jaylin Williams, tied) and Clowney (Ziaire Williams). Both are low-disruption cases. In hub absences the largest gainers were frequently players with little volume before the absence: Thomas Bryant 2.6 initiations per game, Duane Washington Jr. 2.6, Sandro Mamukelashvili 1.6, Jared Butler 0.5. That points to minutes allocation, not profile similarity, as the visible driver. This repeats the July replacement-map finding that play-type inheritance does not separate absorption from cascade.

---

## 7. What an NBA analytics department could do with this

1. **Compute L_pre for every rotation player at any point in the season, from games to date.** This takes seconds per team with the existing code.
2. **Treat L_pre ≥ 0.10 as a structural-dependency flag.** In the pool, 8 of 148 eligible spells crossed it, and all 8 moved the offense beyond their own noise. Their mean excess, +0.212, is about three times the low-load mean of +0.067. Below the flag, the measure still ranks absences, but individual forecasts are noisy and Monte Carlo error is comparable to the value.
3. **For flagged players, read the leave-one-out's largest cell changes as a short list of play-type couplings likely to break.** These are hypotheses for the staff to check against their own scheme knowledge, not a forecast of the new offense. In clean cases (Brunson, Davis, Booker) the list named the couplings that moved. In Wembanyama's case it named the wrong ones.
4. **Treat absorption as descriptive, not predictive.** Profile similarity did not identify who takes over. The right use is monitoring: track, game by game after the absence starts, which teammates' initiation volume and type mix move. The pre-absence data cannot pick the replacement.
5. **Evaluate against two baselines, not one.** After an absence, compare the change to the player's own noise and to what a typical non-hub absence produces. Measure co-absence before attributing anything. In this pool, the own-noise line alone is crossed by 41% of low-load absences.
6. **Do not convert any of this into points, wins, or a replacement ranking.** The structure-to-efficiency link is null in the full study and is not tested here.

---

## 8. Limitations

- **Small clean high-load sample.** Only 8 pool spells are at or above L = 0.10, 5 of them July-core players. Only 2 of the 6 detailed high-load cases (Brunson, Davis) are clean on both magnitude and pattern.
- **Within-season drift is not in the own null.** The null draws from pre games only, and the spell always comes later in the season. That is why 41% of low-load spells cross their own 95th percentile. The low-load benchmark and the pool rank correlation handle this. The own-null classification alone does not.
- **Co-absence and trades.** Absences cluster with other absences, trade deadlines, and late-season shutdowns. Co-absence is measured and controlled, not removed. Poeltl's pre window spans two rosters.
- **Cause of absence is unknown.** Injury, rest, illness, suspension and coach's decision are not separated.
- **Spell length is used for eligibility.** A team would not know in advance how long an absence will last. The forecast does not use it, but the evaluation sample is conditioned on absences of at least 15 games.
- **Monte Carlo precision.** These runs use fewer shuffles than the published paper. L values below about 0.03 are not stable in the second decimal.
- **Initiation-only view.** Passing, screening and communication influence that does not appear as an initiation is invisible, as in the original paper.
- **Unknown games.** 229 team-games are missing from the lineup file and 12 have thin coverage. They are skipped, not counted as absences. Livers's spell includes 11 unknown games.
- **2025-26 excluded.** It has no on-court lineup data.

---

## 9. Recommendation

**Add the pool result as a short section in "When a Hub Sits," and put the cases in an appendix.**

- The pre-absence pool check (148 spells, +0.353 size-partial, +0.393 after co-absence, +0.535 in low-co-absence spells, and pre-absence L outperforming the look-ahead full-season L) answers the most obvious referee objection: that the 986 result used season-wide information. It belongs in the main text as a robustness section of about one page.
- The 11 cases belong in an appendix as a compact table with three short vignettes: Brunson (clean hit), Wembanyama (magnitude right, pattern wrong) and Poeltl (confounded). They show how the measure behaves in individual cases, including its failures.
- **Not a separate applied paper.** The applied claim that survives is narrow: a magnitude flag for hubs, plus pattern hints in clean cases. The absorber forecast, the most practically valuable piece, failed. A standalone applied paper would have to lead with a negative on its most useful question.
- Internally, the workflow in Section 7 is usable now as a demonstration for a team audience, with the limitations stated up front.

---

## 10. Reproducing

All code is in this folder. Python environment: `%TEMP%\supp_audit_venv`. Run `run_all.ps1`, or the steps individually:

1. `stage1_select.py`: builds the eligible pool and fixes the primary selection without computing any outcome. Writes `eligible_pool_pre_absence.csv` and `selected_cases.csv`. The supplementary set is fixed by the one-line command in `run_all.ps1` and written to `supplementary_cases.csv`. Hashes are in `selection_hashes.txt`.
2. `stage2_outcomes.py`: reveals the spells. Writes `pool_outcomes.csv`, `case_results.json` and per-case `cells_*.csv` with raw and unit-length fingerprints, predicted and realized changes. Delete `pool_outcomes.csv` to force a full recomputation (about 5 minutes).
3. `stage3_confounds.py`: co-absence, the low-load benchmark and the co-absence-controlled pool statistics. Writes `pool_outcomes_with_confounds.csv` and `case_confounds.csv`.
4. `case_common.py`: shared definitions (fingerprint, shuffle null, cosine, inclusion, presence, spell finder).

Inputs, all read-only: `Published\Structural Influence\output\full_edges.parquet`, `twoway_possessions_by_id.parquet`, `fragility_full_loads.csv`, `defensive_reorganizer_panel.csv`; game dates from the graph extract `games.parquet`; July core rows from `App\Strategy\paper2_output\absence_full_rows.csv`. Seeds are fixed per case (seed 17 plus a hash of team, season and player ID). Franchise permutation seed 38, bootstrap seed 39.
