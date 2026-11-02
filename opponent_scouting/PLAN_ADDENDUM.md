# Addendum to the Revised Analysis Plan (fixed before execution)

The three primary hypotheses (P1, P2, P3) are unchanged. No analyses are added. This addendum resolves three issues and records one correction to the plan text.

## 1. Temporal leakage

The primary evaluation is leave-one-franchise-out (LOFO). LOFO removes every game of the evaluated franchise from training. It does **not** stop a model scoring a 2022-23 spell from training on 2023-24 or 2024-25 spells of other franchises. Every *input* to a forecast (Structural Influence, conventional features, the pre-absence mix) comes from that spell's own pre-absence window, so no forecast input uses later games. Only the *learned parameters* (the retention weights in F2 and F2L, the relationship coefficients in F3 and F3b, the blend weights in G2 and G3, and the ridge weights in P3) could absorb later-season information.

**Forward-chaining sensitivity (reported for P1, P2 and P3):**
- 2023-24 spells are scored with parameters fit only on 2022-23 spells.
- 2024-25 spells are scored with parameters fit only on 2022-23 and 2023-24 spells.
- 2022-23 spells have no earlier season and are not scored under forward chaining. That leaves 148 minus the number of 2022-23 spells.

Under forward chaining, training includes earlier seasons of the same franchise. That information would have been available before the evaluated absence. P2's primary comparison (G0 versus G1) has no learned parameters, so forward chaining affects only G2 and G3. Forward-chaining results are reported next to the LOFO results with the same statistics and franchise bootstrap intervals. They are sensitivity analyses outside the Holm family.

One descriptive outcome in S3, expected points per shot, uses a league-season make-probability table that includes later games in the season. It is an outcome measure, not a forecast input, and is labeled as such.

## 2. Pregame status of the inactive list

**Not verified.** The `InactivePlayers` table comes from the NBA box-score summary endpoint. The stored files carry no timestamp of when the inactive designation was made. The request metadata contains only the game ID. The files were downloaded in April 2026, after every game in the sample. Under league rules the inactive list is designated before tipoff, but nothing in the data establishes that the recorded list matches what was known before the game, rather than a post-game record.

Accordingly:
- **F1+ is removed from the primary chain.** F2, F2L, F3 and F3b are built on **F1, the mechanical removal baseline** (the absent player's initiations only). The absent player's own absence is the conditioning event of the whole study, which is the "if he is unavailable" scenario.
- F1+ and an F1+-based version of the F2-to-F3 chain are reported as a **sensitivity analysis labeled "post-game inactive record, pregame timing unverified."** They are never described as pregame information.
- The pregame inactive load is removed from the feature list.

## 3. The 10% practical improvement threshold

For spell s with evaluation possessions i = 1, ..., N_s, each with play type y_i, a forecast F (a probability vector over the 8 play types, constant within the spell) has mean log-loss

  LL_s(F) = −(1/N_s) Σ_i log F(y_i).

- **Reference forecast R = F2** (learned conventional, built on F1).
- **SI forecast S = F3.**
- **Best-achievable benchmark O_s** = the empirical play-type distribution of spell s's own evaluation possessions, O_s(k) = n_{s,k} / N_s, unsmoothed. Among all forecasts that assign one constant distribution to a spell's evaluation possessions, O_s minimizes LL_s (Gibbs' inequality). LL_s(O_s) is the entropy of the evaluation mix, a lower bound no constant-mix forecast can beat. It uses the evaluation outcomes, so it is an unattainable ceiling, not a competitor.

**Gap closure (ratio of sums over spells):**

  GC = Σ_s [LL_s(R) − LL_s(S)] / Σ_s [LL_s(R) − LL_s(O_s)].

The ratio of sums is used instead of the mean of per-spell ratios because per-spell denominators can be close to zero. GC = 0 means no improvement over F2. GC = 1 means F3 reaches the ceiling. GC is negative if F3 is worse.

**Practical criterion:** GC ≥ 0.10. A franchise cluster-bootstrap 95% interval for GC (2,000 draws, resampling franchises and recomputing both sums) is reported alongside. P1 is declared practically meaningful only if it passes the statistical criteria **and** the point estimate of GC is at least 0.10.

The same quantity is reported in the F1+ sensitivity. There GC can exceed 1, because game-varying forecasts are not bounded by the constant-mix ceiling.

## 4. Correction to the plan text

Revised plan Section 7 S1 said label checks 1, 2 and 5 would also be applied to P1 and P2. Check 5 (label-free analogs: shot location and initiator identity) **is not defined for P1 or P2**, because Structural Influence forecasts play types and has no shot-location or initiator forecast. P1 and P2 receive checks 1 (season-specific), 2 (label-regime shift) and 4 (collapsed taxonomy, P1 only). Check 5 applies to S1 as planned.
