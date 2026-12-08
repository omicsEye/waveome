# Manuscript changes from the simulation rerun — `sn-article-revised.tex`

What the text must say once the simulation sweep is rerun on the code of
TODO A3 / A4 (commits 43e373e..def8e1e). Line numbers refer to
`documents/manuscripts/waveome/waveome_manuscript_submitted/sn-article-revised.tex`
as of 2026-12-07. Items marked **after rerun** depend on the new results and
must not be written before `sim_aggregate.py` has run on the new cells; no
result numbers are given here.

Status: `[ ]` open · `[~]` in progress · `[x]` done

**When:** sections 2-5 and the response-letter explanations (section 6)
describe the code, which is final, and can be written now, in parallel with
the rerun. Section 1 (results claims, the Figure 3 and 4 captions), the
figures, the term-level and failure-rate tables, and any number in the
response letter wait for `sim_aggregate.py` on the new cells.

---

## 1. Results claims to recheck (after rerun)

- [ ] **L129, L135, L214: "NB-likelihood GPs achieve the lowest holdout
  KL".** The KL is now on one scale for every method (item 6). The old
  Gaussian-method scores (Mixed LM, LASSO, ARD) were in their favour by
  ~0.3-1.5 nats per observation, the Mixed LM's were wrong outright (its
  predictions multiplied each random intercept by the subject's id
  number), and the NB baselines and NB-ARD are fitted differently. In a
  local check on 122 small cells, the corrected scoring put the waveome
  variants first in 9 of 10 size groups, with the Gaussian methods last,
  but the claim must come from the full sweep.
- [ ] **L130, L135: "NB-ARD displays substantially higher variability".**
  ~1 in 4 small-cell NB-ARD fits had NaN predictions (a collapsing
  lengthscale), silently scored from probabilities of 0.001 (~5 nats); now
  bounded, 0 failures in testing. Its variability may have been this
  artifact. Recheck.
- [ ] **L140-L150, Figure 4: "penalized waveome... sensitivity comparable
  to ARD variants while achieving higher specificity".** ARD and NB-ARD
  "selected" every input whose lengthscale never moved from its start at 10
  units (the start, ~5, was inside the selection window), e.g. ARD called
  treatment in 91% of fits on outcomes without it (20% now). Their
  sensitivity and specificity will both change. The Mixed LM's selection
  is also fixed (item 10). Recheck every comparative sentence.
- [ ] **Figure 3 caption (L135):** whiskers "depict the full range, with
  extreme outliers separated". Mean KL is dominated by a few cells (single
  fits at 25-700 nats in small cells); report the median and quartiles
  (`fit_summary.csv`), say that outcomes with all-zero training counts are
  left out (item 9), and redraw from the new aggregates.
- [ ] **Figure 4 caption (L150):** "Points show mean values, and error bars
  denote one standard deviation" over replicates. `sim_aggregate.py` pools
  confusion counts over each setting's replicates (`scores.csv`); the
  caption must describe whatever the regenerated figure plots.

## 2. Methods: data generation (L385-L395)

- [ ] **Treatment assignment.** After "The treatment probability $p$ is
  drawn once per dataset" (L395), add that the assignment (and the
  observation counts) is redrawn until both treatment arms have
  observations in the training split, so every dataset has a treatment
  contrast (TODO A3). Before, every unit was in one arm in ~25% of
  10-unit datasets.

## 3. Methods: evaluation (L531 and the Table 4 comparator notes)

- [ ] **6. KL definition. L531** says the Gaussian methods "were evaluated
  using a Gaussian likelihood for KL-divergence metrics". Replace with: the
  holdout KL is estimated as the mean over holdout observations of
  $\log p(y) - \log q(y)$, with $p$ the true negative binomial and $q$ the
  method's predictive probability of the observed count; for the models of
  $\log(y+1)$, $q(y)$ is the Gaussian's probability of the interval
  $[\log(y+0.5), \log(y+1.5))$ (counts below $\log 1.5$ map to 0); each
  observation's $\log q$ is floored at $\log 10^{-300}$, the same for every
  method. Worth one clause: it is a one-draw-per-observation estimate, so a
  single dataset's value can be below 0.
- [ ] **7. MSE.** State the point prediction: each model's mean count
  ($e^{\mu + \sigma^2/2} - 1$ for the Gaussian models of $\log(y+1)$;
  $e^{m + v/2}$ over the latent posterior for the NB GPs, waveome and
  NB-ARD; the fitted mean for the GLM and GAM).
- [ ] **8. Failed fits. L531** "If solver issues occurred, the training mean
  and standard deviation were used" (also "occured" typo). Replace with:
  a fit that fails (no model, non-finite predictions, or an error) makes no
  calls and is scored with the training mean (a negative binomial with
  dispersion 1 for the NB methods, a Gaussian with the training mean and SD
  of $\log(y+1)$ for the others); a fit whose Wald tests fail makes no
  calls and is scored with the fitted model. Failure rates are reported
  for every method (`fit_failures.csv`).
- [ ] **9. Excluded outcomes.** Outcomes whose training counts are all zero
  (rare; almost all at 10 units, rate 2) are left out of every method's KL,
  MSE and selection scores, and their number is reported: no method has
  information there.

## 4. Methods: comparators (Table 4, L415-L436; notes L533-L585)

- [ ] **10. Mixed LM (L421, L533-L539).** Candidates are now
  `1 + time`, `1` and fixed effects only (the treatment random slope was
  removed: treatment is constant within subjects, so it only let the
  between-subject variance differ by arm); fixed effects are time,
  treatment and time $\times$ treatment. Random-effects structures are
  compared by likelihood-ratio tests ($\chi^2$, $p<0.05$) on maximum
  likelihood fits; the chosen model is refit by REML for its Wald tests
  ($p<0.05$) and the final fit. Predictive SD: residual variance plus the
  random effects' variance (given the subject's data, or marginal for a
  subject without training rows). Table 4 "Inputs" should add the fixed
  effects.
- [ ] **11. LASSO (L546).** Predictive SD is the root of the
  cross-validated MSE at the chosen penalty, not "from model residuals".
- [ ] **12. GLM (L551).** Dispersion grid $\alpha \in \{0.5, 1, \dots, 10\}$
  (0.5 is the sweep's lowest true dispersion). A Wald test that returns no
  p-value is a failed test.
- [ ] **13. GAM (L563-L567).** Dispersion grid as for the GLM. Subjects with
  all-zero training counts, and holdout subjects without training rows,
  are predicted the pooled training mean count; L566 ("predicted near
  zero") and L567 ("the mean fitted subject intercept") are now wrong.
- [ ] **14. ARD (L571-L577).** Lengthscales start at $\sqrt{d}$ ($d$ design
  columns) and are bounded below at $10^{-3}$; an input is selected when
  its lengthscale is in $(0.01, 6)$ *and* moved from its start (L575).
  Predictive distribution (L576): the GP's predictive mean and variance of
  $\log(y+1)$, not a residual parameter.
- [ ] **15. NB-ARD (L579-L585).** Same lengthscale bound and selection rule
  as ARD; sparse variational GP with every training row as an inducing
  point up to 500, else 500 seeded, trained inducing points.

## 5. Scoring section (L592-L593)

- [ ] **16.** "failure rates for the GLM and GAM are reported here; the
  remaining methods do not distinguish a failed fit from an empty
  selection": every method now records a fit status; report all
  (`fit_failures.csv`). Add the all-zero exclusion (item 9). Resolve the
  L593 TODO comment with the term-level table and the failure table.

## 6. Response to reviewers

- [ ] **17. Corrected scoring.** The submitted `sim_kl_divergence.png` came
  from the same scoring code (author, 2026-12-07). Say that the Gaussian
  methods' KL was scored on the wrong scale and the Mixed LM's predictions
  were wrong, both corrected, and that the comparison was rerun with every
  method on one scale.
- [ ] **18. Baseline fixes.** A sentence that the baselines were checked and
  several corrected (GLM that could not select, GAM that could not test
  treatment, Mixed LM test statistic and predictions, ARD's selection
  artifact at 10 units, NB-ARD's numerical failures), mostly in the
  comparators' favour, so the comparison is fairer than before.
- [ ] **19. Simulation design.** The both-arms requirement (section 2), as a
  response to anyone asking how treatment could be detected in small
  datasets.
