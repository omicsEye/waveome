# Harder simulation regimes: design for review

Status: **draft for author sign-off**. Nothing here is implemented yet. Section 9
lists the decisions, all answered (2026-12-15).
Revised 2026-12-15 to the main harness after the TODO A3/A4 fixes (one
log-space KL, the corrected baselines, fit statuses, all-zero exclusion).

Covers the reviewer items that change the simulation:

| Item | Ask | Covered by |
|---|---|---|
| R1.M2 / E1 | Harder settings; stronger baselines | Regimes A–E (sections 3–7); GPcounts and LonGP (section 8) |
| R2.m4 | Correlated covariates: selection and deviance split | Regime C (one design answers both) |
| R1.M3, R2.4 | Subject-wise and forward-in-time splits; unseen subjects | Split runs (section 7) |
| Tracker 8 / R1.M4 | NB vs log-normal vs ZINB by holdout KL | Regime D |
| R2.m1 | Number of candidate components and true non-nulls | Truth table recorded in every regime cell |
| R1.m6 | Fit fallback and failure rates | Status column recorded in every regime cell |

## 1. What stays fixed

Frozen decisions carry over unchanged:

- refit-ΔBIC statistic;
- permutation null;
- BH at q ≤ 0.10, pooled over the replicates of each setting;
- `id` not tested;
- interactions tested under each covariate's permutation;
- two-level scoring;
- 50 replicates per setting.

The main grid (Figs 3–4) is untouched. Each regime is an extra set of settings with its
own outputs.

**Code location.** A new script, `examples/simulations/sim_regimes_hpc_run.py`, with its
own sbatch wrapper.

- It imports the shared pieces from `sim_waveome_hpc_run.py` without editing that file:
  `StageResources`, `provenance`, the true kernels, the scoring (`LOG_FLOOR`,
  `kl_from_log_prob`, `calc_kl_nb`, `calc_kl_log_normal`, `log_count_prob`,
  `score_nb_gp`, the mean-count functions), the failure handling (`run_baseline`, the
  `fit_status` values, the training-mean fallback) and the all-zero-training exclusion.
  Every regime is then scored on the same scale, with the same failure and exclusion
  rules, as the main grid.
- Each array task of the main sweep reads `sim_waveome_hpc_run.py` when it starts, so the
  file stays exactly as the sweep began.
- The cost is some duplication. The baselines hard-code `time` and `treat`: the mixed
  model, NB-GLM and GAM formulas (time, treat, time:treat), and the lasso / ARD / NB-ARD
  design (`lm_design`). Regimes C
  and E need those baselines written for a list of covariates. The regime script carries
  that generalized copy.
- No `waveome/` library change is planned except possibly for regime D (section 6). Any
  library change waits until the main sweep has finished, because the shared venv is
  frozen while the sweep runs.

**Pairing with the main grid.** Regimes C, D and E start from the main data-generating
process (DGP), using the same seed as the matching main-grid cell (`random_seed = run_id`).
Everything they add comes from a separate generator, `np.random.default_rng([9102, run_id])`,
drawn after the main data.

- The underlying data are therefore identical to the main-grid cell, and the regime's
  effect is a paired difference.
- With severity set to zero, the generator must reproduce `sim_data` exactly. This is an
  acceptance check.

## 2. Settings: sizes and noise

Three main-grid settings, so the main sweep already supplies each regime's reference
condition. No extra reference runs are needed.

| Training obs | units | rate | Why |
|---|---|---|---|
| 160 | 50 | 4 | small, typical of thin omics cohorts |
| 640 | 100 | 8 | middle |
| 1,600 | 500 | 4 | largest affordable; matches the measured pilot cell |

The 6,400 cells are left out: they are about 60% of the main sweep's cost.

**Noise.** Every regime runs at three settings on the diagonal of the main noise grid
(`sim_snr_table.py` gives the signal shares; decided, Decision 1):

| Setting | `epsilon` | `alpha` | Signal share |
|---|---|---|---|
| Easy | 0 | 0.5 | ≈ 47% |
| Medium | 1 | 2 | ≈ 20% |
| Hard | 2 | 10 | ≈ 4% |

- Each setting is a main-grid cell, so a regime's effect is a paired difference against
  the plain simulation at the same noise, size and seed.
- Three points show whether a regime's damage grows as the signal weakens. Separating
  the two noise sources is left to the main grid, which crosses them.
- The full 3 × 3 would cost about three times as much again and add only that
  separation.

**Signal strength.**

- For deterministic shapes (regimes A and B), every non-`id` effect is scaled so its
  variance on the latent log scale is 1.0, measured over a dense grid of raw time [0, 12].
  That is roughly the size of the main-grid components (kernel variances 0.5–2), so
  "harder" means harder shape, not weaker signal.
- The `id` intercept has variance 1.0.
- Effects are defined on raw time [0, 12] and then time is standardized, as `sim_data`
  does.

## 3. Regime A: misspecified shapes (R1.M2)

**Stresses:** the true function is not a draw from any kernel waveome can propose.

**Vocabulary.**

- The penalized path uses only SE components (with categorical interactions).
- The search path uses SE, Matern12, Linear and Periodic.
- The main grid already has some mismatch: the y1, y2 and y4 truths are Matern12, Periodic
  and Polynomial, against an SE-only penalized vocabulary. But every main-grid outcome is a
  stationary GP draw.

**Design.** This regime uses deterministic, nonstationary shapes ported from
`multioutput/benchmarks/simulation/effects.py`. The functions are copied into the regime
script; `multioutput/` stays read-only.

| Outcome | Latent mean (raw time) | Covariate truth |
|---|---|---|
| y1 | id + pulse on [5, 6.5) (`create_spike_effect`) | time |
| y2 | id + ramp 3→7 then plateau (`create_trapezoid_effect`) | time |
| y3 | id + treat × jump at 4 with half-life 1.5 decay (`create_perturbation_effect`), treated units only | treat, time |
| y4 | id only | none (fully null outcome) |

- **Severity:** one level. The difficulty is the shape, not a dial.
- **Scoring:** covariate level only. No true kernel exists, so term-level scoring is not
  defined.

## 4. Regime B: change points (R1.M2)

**Stresses:** abrupt, persistent level shifts that smooth stationary kernels cannot
represent.

| Outcome | Latent mean | Covariate truth |
|---|---|---|
| y1 | id + step at t = 6 (population) | time |
| y2 | id + treat × step at t = 6 | treat, time |
| y3 | id + step at a unit-specific onset τᵢ ~ U(3, 9) | time (the onset varies by unit, i.e. id × time; `id` is not tested) |
| y4 | id + constant treat shift | treat (time null) |

- y3 is the flare-onset pattern from the application.
- y4 checks that a constant group difference is not reported as a time effect.
- **Severity:** one level.
- **Scoring:** covariate level only.

## 5. Regime C: correlated null covariate (R1.M2 nuisance/confounding + R2.m4)

**Stresses:** false-positive control and attribution when an irrelevant covariate tracks a
real one.

**Design.**

- Main DGP (k1–k4, unchanged), plus a time-varying covariate
  `z = ρ·time + √(1−ρ²)·e`, with e ~ N(0, 1) per observation.
- `z` has no effect on any outcome; time is true in all four.
- This mirrors the iHMP pair of days-from-max-HBI and time-in-study, which are correlated by
  construction (R1.m7).
- **Severity:** ρ ∈ {0.3, 0.6, 0.9}.
- **Tested covariates:** treat, time, z.

**Reported, per outcome and ρ:**

1. **Selection** (R2.m4 part 1). Across replicates, how often each outcome is called:
   - time only (right);
   - z only (wrong);
   - both;
   - neither.

   `z` calls feed the false-discovery rate.
2. **Deviance split** (R2.m4 part 2). Each cell saves
   `GPSearch.get_significance_table(include_significance=False)`, so the marginal
   `deviance_explained` of the time and z components is available. The main harness keeps
   only the permutation draws, which is not enough for this.

**Baselines.** `z` is added as a fixed effect in the mixed model, NB-GLM and lasso, as a
linear term in the GAM, and as an input dimension in ARD and NB-ARD. Random effects stay
as in the main grid (candidates `1 + time`, `1`, none), so the mixed-model random-slope
search does not grow.

A second pair (a unit-level covariate correlated with `treat`) was considered and
dropped (Decision 2).

## 6. Regime D: zero inflation (R1.M2 + tracker item 8 / R1.M4)

**Stresses:** the likelihood, with zeros beyond what the negative binomial (NB) predicts.

**Design.**

- Main DGP, then each observation is set to 0 with probability π, independent of the
  covariates. Zeros are then noise, not signal.
- **Severity:** π ∈ {0, 0.25, 0.5}. π = 0 is the anchor for the likelihood comparison.
- **waveome fits:** three likelihoods, each with its own penalized fit, permutation null
  and pooled BH (the "≈3 calibration passes" in tracker item 8):
  - NB (as in the main grid);
  - zero-inflated NB (ZINB);
  - log-normal (Gaussian on `log1p`).
- **Scoring:** selection as in the main grid, plus holdout KL of each fitted predictive
  distribution against the true ZINB distribution.
- **KL for the ZINB truth.** `kl_from_log_prob` takes the truth as NB (n, p) through
  `true_log_pmf`. Regime D needs the ZINB truth's log pmf in its place; each method's
  log q (NB, ZINB, or the count-bin probability of a log-normal) and `LOG_FLOOR` are
  unchanged. That variant lives in the regime script.
- **Library check (T5).** `ZeroInflatedNegativeBinomial` exists (`waveome/likelihoods.py`,
  selectable as `"zeroinflated_negativebinomial"` in `utilities.py`), but nobody has
  checked that it works end to end through the penalized fit, the permutation and the
  search. If it needs a library fix, regime D waits for the main sweep to finish (frozen
  venv).

A covariate-dependent π (zeros more common in the treated group) was considered and
dropped (Decision 3): constant π answers what the reviewers asked.

## 7. Regime E: noise covariates (R1.M2) and split runs (R1.M3, R2.4)

### Regime E: higher-dimensional noise

**Stresses:** specificity as irrelevant inputs grow.

**Design.**

- Main DGP, plus p null covariates, cycling through three types:
  - unit-level binary, Bernoulli(0.5), entered as categorical like `treat`;
  - unit-level N(0, 1);
  - within-unit AR(1), φ = 0.8, marginal N(0, 1).
- The AR(1) ones are smooth within a unit, so they can mimic a trend. That is harder and
  more realistic than i.i.d. noise.
- **Severity:** p ∈ {2, 5, 10}.
- **Baselines:** as in regime C. With 13 covariates, the lasso's pairwise interactions are
  78 columns, which is fine.

**Cost grows with p** (Decision 4):

- every tested covariate gets its own permutation stream;
- each search depth tries every kernel × covariate.

At p = 10 the permutation stage is roughly 6× the main grid's (12 tested covariates
against 2). The proposal is 160 and 640 only for this regime.

### Split runs (R1.M3, R2.4)

**Design.**

- Main DGP at the three sizes, with two alternative 80/20 holdouts:
  - **subject-wise:** 20% of units held out entirely;
  - **forward-in-time:** observations above the 80th percentile of sampled time held out.
- The question is prediction: holdout KL and MSE per method.
- The subject-wise run doubles as the R2.4 illustration. For an unseen `id`, the
  categorical kernel contributes nothing, so the prediction is the population-level one.

**Baselines need unseen-id handling.**

- Already handled by the main harness:
  - the mixed model gives a unit without training rows a zero random effect and the
    marginal random-effect variance in its predictive SD;
  - the NB-GLM has no `id` term (cluster-robust errors by unit);
  - the GAM predicts such a unit the pooled training mean count.
- Still needed: the lasso, ARD and NB-ARD take unit dummies from `lm_design`, built over
  training and holdout rows together. A unit with no training rows has a dummy column
  that is constant in training, so its effect must be fixed at zero (the population-level
  prediction).

**Permutation in split runs (Decision 5).** The split runs report prediction only, so the
proposal is to skip the permutation stage there and keep the search. This saves most of
the cost, but it departs from "same permutation strategy in every cell", so it needs your
call. Applying that rule to the selection-scored cells only would keep it intact.

## 8. Baselines: GPcounts and LonGP

### GPcounts

- **Install.** Adds RobustGP (markvdw, from GitHub), jug and json-tricks. Checked earlier:
  no pinned package changes, but it is untested on gpflow 2.9.1 / TF 2.15. Note that PyPI
  `robustgp` is a different package.
- **Mapping to covariate-level calls.** One-sample test (dynamic vs constant) gives the
  `time` call. Two-sample test (treated vs untreated) gives the `treat` call. Both are run
  under NB, and under ZINB in regime D.
- **Limitations, reported as such.** It does not model repeated measures (`id`) and cannot
  take extra covariates. In C and E it is scored on time and treat only. It cannot produce
  a false positive on `z` or the noise covariates, so it is not comparable on that axis.
- **Runs.** A separate pass over the main grid (data regenerated from the seed), and over
  every regime. Its own script, so the main sweep is unaffected.

### LonGP

- The closest competitor in concept: additive GP kernel selection with individual-specific
  components.
- It is MATLAB/GPstuff with MCMC; about 8 h per run is reported.
- **Proposal:** attempt it at 160 obs on a few replicates per regime. If integration is
  infeasible, document the attempt and the reason in the response.
- **Needs from you (Decision 6):** whether Pegasus has MATLAB with a license usable from
  batch jobs.

## 8b. iHMP-scale calibration for squared-exponential components (internal review issue 3)

**Stresses:** error control and power for SE components, where most of the
manuscript's nonlinear findings sit (bilirubin, metronidazole, nervonic acid).

This runs at iHMP scale (49 participants, about 5 visits each), not on the main
grid. It reuses the two existing scripts.

**What exists:**

| Script | Result | Limitation |
|---|---|---|
| `sim_fdr_stage2.py` (FINDINGS 25) | Linear stratum realized FDR 0.010 / 0.029 / 0.048 at q 0.01 / 0.05 / 0.10, power 0.88–0.89. SE stratum: 0 false out of 288 | Only linear effects are planted, so the SE stratum is a pure null: error control is untested with SE signal present |
| `sim_se_power.py` (FINDINGS 23) | SE power 93.5% (72/77), no false discoveries; M = 150 | Ran before the BIC fix. Smallest effect 0.20 (component SD, log scale), above where real candidates sit (proline 0.18) |

**Proposed:**

1. **Rerun `sim_se_power.py` against the current code, with weaker effects.**
   - Extend the amplitude grid down to about 0.10, so the power curve covers
     where real SE candidates sit.
   - Report power by amplitude and by lengthscale.
2. **Stage 2 with SE true positives.**
   - Add within-participant SE effects to some of the true-positive outcomes,
     beside the linear ones.
   - Report realized FDR and power for the SE and linear strata separately,
     each at q 0.01, 0.05 and 0.10.
   - This is the SE error-control check the review asks for.
3. **Report the gaps the review lists:**
   - the number of simulated outcomes (M) and replicates behind each CI;
   - the effect sizes behind each power figure;
   - an honest statement that the q = 0.01 CI ([0.000, 0.035]) does not
     establish calibration at that level.

Both are small next to the main sweep (the earlier SE run took 108 min). They use
the library as installed, so they can run during the sweep.

## 9. Grid, cost, and decisions

### Cell counts at 50 replicates

Every regime runs at the three noise settings of section 2.

| Regime | Levels | Sizes | Cells | waveome fits per cell |
|---|---|---|---|---|
| A misspecified | 1 | 3 | 450 | 1 |
| B change point | 1 | 3 | 450 | 1 |
| C correlated | 3 (ρ) | 3 | 1,350 | 1 |
| D zero inflation | 3 (π) | 3 | 1,350 | 3 likelihoods |
| E noise covariates | 3 (p) | 2 | 900 | 1, with 2–6× permutation cost |
| Splits | 2 | 3 | 900 | 1 (no permutation, Decision 5) |
| **Total** | | | **5,400** | |

### Cost: rough, to be replaced by measurement

Only two cells have been measured:

| Cell | Wall time | CPU-hours |
|---|---|---|
| 1,600-obs pilot | 17.5 h on 12 CPUs | ≈ 210 |
| 16-obs smoke cell | 497 s on 4 CPUs | ≈ 0.55 |

Scaling assumption, used only to size the request:

- the main stages scale with n · m², where m = min(n, 500) inducing points;
- so 640 obs ≈ 40% of 1,600;
- and 160 obs is dominated by fixed overhead, taken as 5–10 CPU-hours.

On that basis:

| Regime | CPU-hours |
|---|---|
| A, B | ≈ 45k each |
| C | ≈ 135k |
| D | ≈ 270k |
| E | ≈ 165k |
| Splits | ≈ 45–90k |
| **Total** | **≈ 750k**, about half the main sweep's 1.2–1.5M |

If that is too much, the hard setting can run at 160 and 640 obs only, or the splits at
the medium setting only.

GPcounts and LonGP are not included. Before the full submission, a measurement pilot (one
replicate per regime level at 640 and 1,600) will replace these numbers using each cell's
resources table.

### Decisions

1. **Noise:** decided. Every regime runs at the three diagonal settings of section 2
   (easy, medium, hard), about three times the cost of a single anchor.
2. **Regime C second pair** (unit-level covariate correlated with `treat`): **skip**
   (author, 2026-12-15).
3. **Regime D covariate-dependent zeros:** **skip** (author, 2026-12-15).
4. **Regime E sizes:** **160 and 640 only** (author, 2026-12-15).
5. **Split runs without permutation:** **skip the permutation stage in the split runs
   only** (author, 2026-12-15). Every regime A-E keeps the permutation test; the split
   runs score prediction (KL, MSE) and no selection, on the main-grid data whose
   selection the main sweep already scores with the permutation test. Predictions come
   from the fitted models, not the permutation, so no reported number changes.
6. **LonGP:** **MATLAB R2023a runs in batch jobs on Pegasus with a license, and `mex` is
   present** (checked 2026-12-15). LonGP is attempted (R6); if GPstuff does not compile
   under R2023a, older modules (2021b, 2018b) are available.
7. **Severity levels:** **ρ ∈ {0.3, 0.6, 0.9}, π ∈ {0, 0.25, 0.5}, p ∈ {2, 5, 10}, as
   proposed** (author, 2026-12-15): general levels spanning mild to severe, not matched
   to iHMP, since the regimes test the method in general.

## 10. Build order (one task at a time, each with its acceptance check)

| # | Task | Acceptance check |
|---|---|---|
| R1 | Generators for A–E, with truth tables | Severity 0 reproduces `sim_data` exactly for the same seed; shape effects have latent variance 1.0; a plot of example draws per regime for your review |
| R2 | Regime runner: waveome plus covariate-list baselines; truth table, status column and significance table saved per cell | One smoke cell per regime runs locally; a main-DGP cell with no added covariates gives the same selections as `sim_waveome_hpc_run.py` |
| R3 | Split runs | Holdout sets are disjoint by unit (subject-wise) or by time (forward); unseen-id predictions equal the population-level ones for every method (lasso, ARD and NB-ARD included) |
| R4 | Regime D likelihoods and ZINB-truth KL (T5 check) | All three likelihoods fit, permute and produce selections on a smoke cell; KL is zero for the true distribution against itself |
| R5 | GPcounts wrapper | Install dry run against `requirements-pegasus.txt`; one- and two-sample calls on a smoke cell |
| R6 | LonGP attempt | Depends on Decision 6 |
| R6b | SE calibration at iHMP scale (section 8b): weaker-effect SE power rerun; Stage 2 with SE true positives | Power curve reaches amplitude 0.10; SE-stratum realized FDR reported with SE signal present, with M and effect sizes stated |
| R7 | Measurement pilot on Pegasus, then the final submission | Per-stage resources for each regime level; cost table above replaced with measured numbers |

R1–R5 are local code and tests; none of them touches the main sweep. R7 can run while the
main sweep is still going, as long as R2–R4 needed no library change.
