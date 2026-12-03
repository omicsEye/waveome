# Open work — significance methodology

Ordered by dependency. Items that change results come first, so downstream
artifacts are regenerated once rather than repeatedly.

Status: `[ ]` open · `[~]` in progress · `[x]` done

---

## A. Items that CHANGE RESULTS

- [x] **A1. `C18n_QI43` SE[hbi] false positive — RESOLVED, no code change.**
  The reporting unit is the METABOLITE, not the component: the research
  question is which metabolite intensities associate with disease activity,
  not which functional form carries the association.

  Verified that this framing is safe rather than merely convenient: **no
  metabolite reaches significance solely through a dead component.**
  C18n_QI43 is the only hit on a floor-variance kernel, and it is separately
  significant via `lin:hbi` at log_bf 8.38, q=0.0003. So the metabolite-level
  answer is **167 for hbi and 6 for time_from_max**, artifact or not.

  `calc_permutation_pvalues` is therefore left alone -- it is frozen, it
  carries Stage 1 / Stage 2 / sim_se_power validation, and changing it would
  buy nothing at the level results are reported.

  **The one live constraint:** do not report the SE:hbi stratum count of 3
  as "3 nonlinear associations" -- one is the artifact, so it is 2. The
  nonlinearity showcase (bilirubin, metronidazole) is unaffected; both are
  alive. Component-level counts need the dead-kernel check; metabolite-level
  counts do not.

  **Nothing downstream changes.** No re-run, no regeneration.

- [x] **A2. Non-finite permutation draws — DONE 2026-11-11.** Author
  approved option 1: a non-finite draw is dropped, the same as a draw that
  raised an error. (The rule touches the frozen null construction, hence the
  sign-off. The alternative, counting a NaN draw as at least as extreme as
  the observed value, was declined.)
  *Found:* main sweep, Nov 2026. Two small cells (eps 0, alpha 10) failed
  after all their draws finished. Of 356 and 538 draws, 1 and 6 were NaN,
  all for y2's time components.

  *Cause:* `_permutation_draw_remote` returns
  `-0.5 * (bic_full - bic_reduced)`. When a refit's BIC is NaN, that value
  is NaN, and no exception is raised. The NaN is therefore saved as an
  ordinary draw rather than counted as failed. Three consequences:
  1. **Crash at the end.** `calc_permutation_pvalues` passes the pooled
     draws to `sm.QuantReg`. It raises `MissingDataError` ("exog contains
     inf or nans"), which ends `permutation_significance` after every draw
     is done. The draws survive only in the checkpoint.
  2. **Duplicate rows on resume.** The checkpoint loader's `dropna` treats
     NaN rows as torn lines. Their draws are rerun with the same seed, come
     out NaN again, and are appended a second time.
  3. **NaN observed statistic.** If the observed statistic (draw -1) is NaN,
     the p-value for that component is undefined rather than flagged.

  *Fix (`waveome/model_search.py`):*
  - `_permutation_draw_remote`: a draw with any non-finite component fails
    whole, returning an error note, exactly like a draw that raised. It is
    counted in the progress line's "failed", nothing is written for it, and
    a resumed run re-queues it. That reruns the same seed, which fails
    again, so no rows are added.
  - This differs from the scope above, which kept a NaN draw's finite
    components. Keeping part of a draw breaks resume: the loader treats a
    draw with too few rows as truncated, reruns it, and appends duplicates.
    Dropping the whole draw is also exactly how errored draws are treated.
  - `permutation_significance` warns, naming them, when an (outcome,
    covariate) pair has no observed statistic. Its components get no
    p-value.
  - `calc_permutation_pvalues` is unchanged.

  *Changes results?* Only where NaN draws exist. The current iHMP results
  have none. `examples/iHMP/output/ihmp_permutation_draws.csv` (Oct 4;
  99,496 rows over 564 metabolites, 2,256 of them observed statistics) has
  0 non-finite `log_bf` and 0 duplicate draws. The within-subject draw files
  and the pre-Oct-4 archive are also clean, and the run log reports 0 failed
  draws. So the fix changes nothing already reported. It still protects the
  planned iHMP rerun.

  *Acceptance (`tests/test_permutation_nonfinite.py`, passing; it fails
  on the old code with the sweep's `MissingDataError`):*
  - A model forced to return NaN BICs: 3 of 6 null draws fail. The run
    finishes, and the draws kept are exactly an unforced run's draws minus
    the failed ones. Nothing non-finite reaches the draws, the checkpoint or
    the p-values.
  - An outcome whose observed refit is NaN gets a warning and no p-value.
    The other outcomes are unaffected.
  - A resume adds no rows and gives the same p-values.
  - The existing permutation tests pass (collapsed null, interactions,
    resume, and the shipped-p-values guard).

  *Sweep side:*
  - `sim_waveome_hpc_run.py` caught the old error for the sweep that ran on
    the library installed before this fix; the catch was removed with the
    full rerun (A4), which reinstalls the library first.
  - `sim_aggregate.py` applies the same rule to those cells: it drops
    duplicate draws, and drops whole any draw with a non-finite component.
  - Reinstall the library on the cluster only when no sweep jobs are
    running.

- [x] **A3. Every simulated cell has both treatment arms in training —
  code done 2026-11-29; the sweep is rerun in full (A4).** Author decision:
  every cell has at least one unit in each arm.
  *Found:* `sim_data` draws `prob_treat ~ Beta(1, 1)` per cell, so every
  unit was in one arm in 12-13 of 50 replicates at 10 units (4-5 at 50, 2 at
  100, 1 at 500), and in 3 more replicates at 10 units the 80/20 split put
  one arm wholly in the holdout. Those cells have no treatment contrast: no
  method can detect `treat`, and y3's treat x time term is then a plain
  time trend, so a correct `time` call was scored as an error at the term
  level.
  *Fix:* `sim_data` redraws the arm assignment and observation counts until
  both arms have rows in `simulate_split`'s training split (`train_rows`).
  A seed whose first draw passes keeps it, so its data and its finished
  cell are unchanged; 729 cells (54 large, 675 small) have new data.
  *Acceptance:* `tests/test_sim_treat_arms.py` (both arms in every training
  split; passing seeds keep their first draw; the others are redrawn;
  `train_rows` is the old split), and the new code reproduces the committed
  code's data exactly for every seed that passes.

- [~] **A4. Simulation baselines and scoring fixed; the sweep is rerun in
  full — code done 2026-11-29; review, a local end-to-end cell, then
  Pegasus.** Author decision: every method of every cell is rerun on the
  new code, rather than refitting the baselines beside the sweep's waveome
  rows (one code version and provenance for every result; the library
  fixes since the sweep began, e.g. A2, apply everywhere). The refit
  scripts (`sim_baseline_refit.py`, `--baseline-refit`) were removed.
  *Changes:* every model of log(y + 1) (mixed_lm, lasso, ARD) scores KL on
  the count scale (`calc_kl_log_normal`; it used a density of log(y + 1),
  ~0.3-1.5 nats per observation in their favour); every MSE uses the
  model's mean count (author decision), for waveome and NB-ARD exp(m + v/2)
  of the latent (`nb_gp_mean_count`); NB-ARD's MSE exponentiated a count;
  the GLM and GAM test terms and choose dispersion from 0.5 and 1-10; the
  GAM predicts all-zero training units with the mean intercept; the mixed
  model's predictions, likelihood-ratio tests and refit are fixed, with a
  time:treat fixed effect and no random treat slope (author decisions);
  each baseline row records a `fit_status`.
  *Independent review (Sonnet 5.5, 2026-11-30) and the fixes that followed,
  author decisions 2026-12-02:*
  - every method's KL is computed in log space with one per-row floor
    (1e-300; each family had its own, and the NB one gave an infinite KL);
    mean KL is dominated by a few cells, so report the median with it;
  - a failed fit (no model, a failed Wald test, non-finite predictions, or
    an exception) is flagged in `fit_status` and makes no calls (except
    waveome_penalized, whose calls come from the permutation tests); it is
    scored with the training-mean fallback (intent to treat), except a
    failed Wald test, scored with the fitted model, and an exception, with
    NaN scores; NB-ARD and ARD failed in ~1 in 5 small cells unflagged,
    ARD keeping its features; an exception in a baseline no longer loses
    the cell (cells with error rows are listed by `sim_aggregate.py`);
  - mixed model: likelihood-ratio tests by ML, Wald tests and the final
    fit by REML; its SD includes each seen unit's random-effect
    uncertainty;
  - GAM: units outside its fit get the pooled training mean count;
  - lasso: SD from its cross-validated error;
  - ARD and NB-ARD: lengthscales bounded below at 1e-3 (one collapsing to
    ~1e-8 made predictions NaN: ARD ~1 in 7, NB-ARD ~1 in 4 small-cell fits;
    a noise-variance floor did not help), and a lengthscale the fit never
    moved from its start is not selected: at 10 units the start (~5) is
    inside the selection window (0.01, 6), so every column without a
    gradient was "selected", and ARD called treat in 91% of fits on
    outcomes without it (20% after);
  - outcomes whose training counts are all zero (~30 of 1,800 at 10 units x
    rate 2) are left out of every method's KL/MSE summaries
    (`fit_summary.csv`) and of calls and scores, and counted: no method has
    information there (a GP fit to a constant "selected" every term);
  - a stale library install stops a cell before any work;
  - the permutation resume's de-duplication (5e89a45) is signed off under
    the methodology lock: it only stops a re-run deterministic draw being
    counted twice.
  *Pegasus (pull only when nothing is queued: queued tasks read the
  script when they start):*
  0. pre-flight in a temporary clone of the new code, with the venv
     (statsmodels 0.15.0 there, untested locally; the tests import the
     clone's library): `python tests/test_sim_baselines.py`,
     `test_sim_kl.py`, `test_sim_aggregate.py`, `test_sim_treat_arms.py`,
     `test_permutation_nonfinite.py` (short `RAY_TMPDIR`), as a short job;
  1. cancel the running sweep; pull; reinstall the library (see
     `sim_waveome_hpc_script.sh`); then one small cell with `--single` and
     its own `--out-dir`, as a short job (a cell stops at once if the
     install is stale);
  2. move the old `cells/` aside (do not mix old and new pickles; delete
     it once the new sweep is aggregated), with its `.perm.csv` and
     `.search` checkpoints, which hold the old data's draws;
  3. resubmit every array as in `sim_waveome_hpc_script.sh` (large tasks
     1-450 are the 500 x 16 cells: 8 CPUs, 90G);
  4. rerun `sim_snr_table.py`, whose table includes redrawn seeds; then
     `sim_aggregate.py` on the new cells.

## B. Notebook work (unblocked -- A1 needs no re-run)

- [x] ~~B1. Regenerate~~ — not needed; A1 changes no results.
- [x] **B2. Showcase panels into the notebook — DONE.** The 3 main + 1 supplemental
  models are currently produced only by `make_showcase_panels.py`; they
  should appear in the notebook so it is the single reproducible narrative.
- [~] **B3. Reproducibility check (separate agent) — IN PROGRESS.** Verify the notebook
  runs end-to-end with NO locally stored output — no pickles, no CSVs, no
  checkpoint. Expect this to expose the untested create-branches. Findings,
  in severity order:

  - [x] **B3.1 `statsmodels` was an undeclared dependency.** Added to
    `pyproject.toml` (`97c6166`).
  - [x] **B3.2 Between-subject block vanished silently on a clean checkout.**
    `ihmp_between_subject.csv` is untracked and was produced by a separate
    script, so the notebook printed one advisory line and dropped the entire
    block. Cell 12 now calls `gps.between_subject_significance` under the
    same load-or-create pattern as the fit. Verified the library method
    reproduces the retired script over all 1128 outcome x covariate pairs
    (max abs diff 1.1e-16 on p and q; `0/564` for both covariates), then
    retired `run_between_subject_test.py` so one implementation remains.
  - [x] **B3.3 Selection rule printed but not applied — RESOLVED by removing
    the claim.** The rule was never applied to the SE panels, and once the
    figures were chosen on biological coherence and model structure it became
    simply false. Cell 21, markdown cell 20 and the caption file now state the
    per-figure criterion instead of asserting a single mechanical rule, and
    print how many significant metabolites each figure was chosen from.
  - [x] **B3.4 Provenance — DONE.**
    - [x] **Duplicate component table removed.** Cells 18 and 19 wrote the
      same dataframe to `all_component_results.csv` and
      `all_component_results_with_significance.csv`, so the two files were
      byte-identical (md5 `861f45aa…`) and neither name told you which was
      current. Cell 18 no longer writes; the `_with_significance` name is
      kept because `diagnose_se_collapse.py` reads that path.
    - [x] **R1.M7 operating point — RESOLVED 2026-09-16.** The maintainer
      re-ran the fit; `output/ihmp_penalized_fit_runtime_stats.json` now
      measures the pickle every reported result uses.

      ```
      wall_clock_min      89.65      sec_per_metabolite   9.538
      peak_memory_gb      20.68      convergence_rate     0.982
      mean_n_iterations  294.9       median_n_iterations  280.0
      n_metabolites        564       n_models_with_stats   564
      ```

      **Report peak memory WITH the hardware.** Iterations and convergence
      match the pre-fix proxy almost exactly (294.9 vs 294.7; 0.982 vs
      0.982), so the fit behaved identically -- but peak memory is 20.68 GB
      against the proxy's 8.37 GB. That difference tracks core count and
      parallel worker layout, not the method, and will be read as a method
      property if reported bare.

      **Re-fit reproduced the artifact.** 560 of 564 models bitwise
      identical. Of the 4 that differ, 3 differ only in a
      `categorical[participant_id]` variance at ~1e-4 relative and have no
      live tested component (every log_bf pinned at the exact parameter
      penalty, q=1.00), so their statistics cannot move. The fourth,
      `HILp_TF42`, IS a reported hit (`lin:hbi`, q=0.0086) and its
      `lin[hbi]` variance moved 1.79% relative -- but its statistic is
      unchanged to four decimals on both pickles (log_bf 4.7000,
      DE 50.40%), because the drop-one refit lands in the same place.
      The backup `ihmp_penalized_fit_PREFIT_BACKUP.pkl` can be deleted once
      this is considered settled.

      **New, unrelated, small:** a fresh recomputation of `HILp_TF42`'s
      statistic gives log_bf 4.7000 where
      `ihmp_permutation_significance.csv` stores 4.68. The gap is present on
      BOTH pickles, so it predates the re-fit -- the stored CSV and a fresh
      recompute disagree slightly somewhere. Not urgent, but worth resolving
      before the numbers are final.

      Historical context for the above:
      The three earlier
      `*_runtime_stats.json` files belonged to earlier configurations, and
      the pickle behind every reported result had none because it predated
      the instrumentation in cell 11's fit branch.

      | stats file | prune | convergence | wall clock | sec/metabolite | peak GB |
      |---|---|---|---|---|---|
      | `..._full_scipy` | True | 0.266 | 80.0 min | 8.51 | 7.55 |
      | `..._ls_prior` | True | 0.264 | 78.5 min | 8.35 | 8.04 |
      | `..._ls_prior_no_prune` | False | **0.982** | 97.9 min | 10.42 | 8.37 |
      | `..._no_prune_clamp_removed` | False | — | **MISSING** | — | — |

      `..._ls_prior_no_prune` is the closest proxy — same configuration
      except the clamp removal — but the clamp removal was a numerical fix
      to the optimiser (FINDINGS 1-2), so convergence and iteration counts
      are exactly what it could move. **Do not quote the proxy as the
      operating point.** Cell 11 now prints a NOTE on load when the stats
      file is absent, so the gap surfaces on every run instead of in an
      audit.

      **Artifacts renamed** for outside reviewers -- the old name encoded the
      development history rather than what the file is:

      | | |
      |---|---|
      | model | `output/ihmp_penalized_fit.pkl` |
      | stats (to be produced) | `output/ihmp_penalized_fit_runtime_stats.json` |
      | pre-refit backup | `output/ihmp_penalized_fit_PREFIT_BACKUP.pkl` |
      | proxy stats, earlier config | `output/ihmp_penalized_fit_PROXY_no_clamp_fix_runtime_stats.json` |

      All 14 code and doc references updated; two of them
      (`run_ihmp_permutation.py`, `refresh_feature_importances.py`) split the
      name across concatenated string literals and needed patching by hand.

      **Re-fit protocol.** Cell 11 writes to the same path, and the 23 h
      permutation results describe the CURRENT pickle, so a non-reproducing
      re-fit would strand them:
      1. backup already taken (`..._PREFIT_BACKUP.pkl`)
      2. `rm output/ihmp_penalized_fit.pkl`, run cell 11 (~100 min)
      3. verify per-model kernel variances across all 564 models, new vs
         backup
      4. match -> keep; differ -> restore the backup, and the new stats are
         unusable for the same reason the old ones are

      Config was checked against the pickle's own stored `run_parameters`
      before renaming: seed 9102, `num_restart=3`, `prune_components=False`,
      scipy, `[SquaredExponential, Lin]`, all interaction flags False -- every
      value matches what cell 11 would call, so this re-runs the same fit.
  - [x] **B3.5 Cosmetic — DONE.** Four items, one of which was not cosmetic:
    - Notebook header said `waveome v0.1.0`; pyproject says `0.2.0`. There is
      no `__version__` anywhere in the package, so nothing else was stale.
    - `../iHMP/data/...` replaced with `data/...` in the notebook, and
      `ihmp_waveome_hpc_run.py` now resolves `DATA` from `__file__` instead.
      The old relative path only worked when launched from a SIBLING of
      `examples/iHMP`, so it broke silently depending on submit directory.
    - Five `FINDINGS...` references given the `docs/revision/` prefix so they
      locate the file.
    - **`id_list` collision (a real bug, not cosmetic).** Cell 16 rebound
      `id_list`, the name cells 8-9 use for the sampled participants in the
      trajectory figure, to `[19, 13, 27, 17]`. Re-running cell 9 after cell
      16 silently plotted the wrong participants. Cell 16's is now
      `marginal_example_ids`.

## C. Documentation only — no result changes, can run in parallel

- [x] **C1. Tracker row R1.M5/R2.5 — DONE.** Both sites in
  `waveome_revision_tracker.md` (the item-5 bullet and the R1.M5/R2.5 row) now
  carry the shipped construction's numbers: realized FDR 0.010/0.029/**0.048**
  against nominal 0.01/0.05/0.10, power 0.884-0.893, with bootstrap 95% CIs.
  The superseded 0.029 at q=0.10 came from the *binned* null; the old reading
  is kept inline as a marked "Superseded" note so a reader who saw the earlier
  draft can tell the difference. FINDINGS 25.
- [x] **C2. Borderline-stability caveat — DONE.** The tracker's R1.M5/R2.5
  row already warned that near-threshold results are unstable; it now carries
  the measurement (B=60 -> B=100 lost 6 hits and gained 4), the rule that
  follows (claim the population, never a named borderline metabolite), and the
  check that the chosen figures are clear of the boundary. Mirrored into
  MANUSCRIPT_CHANGES.md M23. FINDINGS 27, 28.

---

## Known-but-accepted (not scheduled)

- `deviance_explained` is meaningless for dead components (FINDINGS 20).
  Fenced by documentation, not by code.
- B0=10 misses ~2% of live components; the miss is silent and permanent.
- Adaptive/sequential stopping (Gandy 2009, MMCTest) would target the
  borderline instability directly. Deemed overkill for this revision.
