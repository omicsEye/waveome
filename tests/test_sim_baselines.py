"""The simulation's baselines select terms and are scored on one scale.

The sweep's original GLM (per-unit effects, id x time, id x treat) had more
columns than rank, so it never produced standard errors and never selected
anything; its GAM could not test treat or treat x time. Checked here:

  1. a cell's data regenerate identically from its seed;
  2. the new GLM selects treat, time and their interaction when the data
     have them, with finite KL;
  3. the new GAM selects a curved time trend and time*treat when the data
     have them, and rarely a null term;
  4. a cell with every unit in one arm drops treat (GLM) or time*treat (GAM)
     instead of failing;
  5. the GAM predicts a finite holdout KL for a unit whose training counts
     are all zero and for a unit with no training rows, both the pooled
     training mean count (not ~0);
  6. both score their KL with the dispersion they selected, not 1, and the
     dispersion grid reaches the sweep's lowest, 0.5;
  7. an all-zero training outcome is "no_fit", and a Wald test returning
     NaN is "wald_failed";
  8. the mixed model (fit_mixed): its candidates are fit by ML and its
     final model by REML, with no
     random slope on treat, its likelihood-ratio tests return p-values, its
     refit keeps the chosen random effects, it calls a treat-specific time
     slope as time*treat, its predictions add each unit's random effects (as
     statsmodels' fitted values do; 0 and a wider SD for an unseen unit),
     its SD includes each seen unit's random-effect uncertainty,
     and a one-arm cell drops treat instead of failing;
  9. lasso and ARD (models of log(y + 1)) score KL on the count scale with
     their own SD (the lasso's cross-validated error; the GP's predictive
     SD) and MSE with their mean count, and NB-ARD's MSE uses its mean
     count (exp(m + v/2) of its latent), on the shared lm_design (no unit x
     unit columns);
  10. a fit that fails (NB-ARD or ARD with non-finite predictions, a
     constant training outcome) is flagged, makes no calls and is scored
     with the training-mean fallback, and a fit that raises becomes an
     "error:" row rather than losing the cell; ARD's and NB-ARD's
     lengthscales are bounded below (a collapsing one made their predictions
     NaN), and a lengthscale still at its start is not selected; a GP's
     -inf log probability is floored, not failed; and a stale install stops
     a cell before any work.

No pytest in this environment, so this runs directly:

    python tests/test_sim_baselines.py
"""
import os
import sys
import tempfile
import warnings

# One BLAS thread, as the sweep sets, before numpy is imported here
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "examples", "simulations")
# The checkout's waveome, not an installed copy
sys.path.insert(0, ROOT)
sys.path.insert(0, SIM)
import sim_waveome_hpc_run as h  # noqa: E402

warnings.filterwarnings("ignore")
CELL = dict(rate=4.0, units=10, epsilon=0.0, alpha=10.0)


def nb_data(n_units=40, rate=8, treat_effect=1.0, time_effect=0.8, curve=0.0,
            all_control=False, alpha=0.5, seed=9102):
    """Counts from an NB GLM with a unit intercept, a treatment shift, a
    treatment-specific time slope and a time curve shared by both arms, with
    the dicts the baselines' KL needs."""
    rng = np.random.default_rng(seed)
    treat = np.zeros(n_units) if all_control else rng.integers(0, 2, n_units)
    rows = []
    for u in range(n_units):
        for t in rng.uniform(-1.5, 1.5, rate):
            rows.append((u, treat[u], t))
    df = pd.DataFrame(rows, columns=["id", "treat", "time"])
    unit = rng.normal(0, 0.3, n_units)[df.id]
    mu = np.exp(1 + unit + treat_effect * df.treat + time_effect * df.treat * df.time
                + curve * (df.time ** 2 - 0.75))
    n, p = 1 / alpha, 1 / (1 + alpha * mu)
    df["y1"] = rng.negative_binomial(n, p).astype(float)
    true = {"y1": {"n": np.full(len(df), n), "p": p.to_numpy()}}
    idx = rng.permutation(len(df))
    tr, ho = idx[: int(0.8 * len(df))], idx[int(0.8 * len(df)):]
    cut = lambda d, ix: {"y1": {k: v[ix] for k, v in d["y1"].items()}}
    return df.iloc[tr], df.iloc[ho], cut(true, tr), cut(true, ho)


def check_regeneration():
    a = h.simulate_split(h.kern_out, CELL["rate"], CELL["units"], CELL["epsilon"], CELL["alpha"], 3)
    b = h.simulate_split(h.kern_out, CELL["rate"], CELL["units"], CELL["epsilon"], CELL["alpha"], 3)
    pd.testing.assert_frame_equal(a[1], b[1])
    pd.testing.assert_frame_equal(a[2], b[2])
    assert np.array_equal(a[4]["y3"]["p"], b[4]["y3"]["p"])
    print("[ok] a cell's data and split regenerate identically from its seed")


def check_glm_selects():
    tr, ho, td, hd = nb_data()
    out = h.fit_nb_glm("y1", tr, ho, td, hd)
    assert out["status"] == "ok", out
    assert set(out["features"].split(",")) == {"treat", "time*treat"}, out["features"]
    assert np.isfinite([out[k] for k in ["train_kl", "holdout_kl", "train_mse", "holdout_mse"]]).all()
    # Null: each term is called at most a little above 5% of the time (with
    # 40 units, clustered errors run ~7%)
    calls = [h.fit_nb_glm("y1", *nb_data(treat_effect=0, time_effect=0, seed=s))["features"]
             for s in range(60)]
    for term in ["time", "treat", "time*treat"]:
        rate = np.mean([term in c.split(",") for c in calls])
        assert rate <= 0.15, f"{term} called in {rate:.0%} of null datasets"
    print("[ok] the GLM selects the built-in treat and time*treat terms; null terms rarely")


def check_gam_selects():
    tr, ho, td, hd = nb_data(curve=0.6)
    out = h.fit_nb_gam("y1", tr, ho, td, hd)
    assert out["status"] == "ok", out
    assert set(out["features"].split(",")) == {"time", "time*treat"}, out["features"]
    assert np.isfinite([out[k] for k in ["train_kl", "holdout_kl", "train_mse", "holdout_mse"]]).all()
    # Null: the unit intercepts absorb the unit effects, so null terms are
    # called at most ~5% of the time (~1% in these data)
    calls = [h.fit_nb_gam("y1", *nb_data(treat_effect=0, time_effect=0, seed=s))["features"]
             for s in range(60)]
    for term in ["time", "time*treat"]:
        rate = np.mean([term in c.split(",") for c in calls])
        assert rate <= 0.1, f"{term} called in {rate:.0%} of null datasets"
    print("[ok] the GAM selects a curved time trend and time*treat; null terms rarely")


def check_one_arm():
    tr, ho, td, hd = nb_data(all_control=True, time_effect=0)
    out = h.fit_nb_glm("y1", tr, ho, td, hd)
    assert out["status"] == "ok" and "treat" not in out["features"], out
    assert np.isfinite(out["holdout_kl"])
    out = h.fit_nb_gam("y1", tr, ho, td, hd)
    assert out["status"] == "ok" and "treat" not in out["features"], out
    assert np.isfinite(out["holdout_kl"])
    print("[ok] a cell with every unit in one arm drops treat and still fits")


def check_gam_sparse_units():
    tr, ho, td, hd = nb_data(curve=0.6)
    zero_unit = ho.id.iloc[0]  # a unit with holdout rows
    tr = tr.assign(y1=tr.y1.where(tr.id != zero_unit, 0.0))
    # Copies of one unit's holdout rows, as a unit with no training rows
    copied = (ho.id == ho.id.iloc[-1]).to_numpy()
    ho = pd.concat([ho, ho[copied].assign(id=tr.id.max() + 1)])
    hd = {"y1": {k: np.concatenate([v, v[copied]]) for k, v in hd["y1"].items()}}
    # The zero unit's holdout rows again, as a unit with no training rows
    zero = (ho.id == zero_unit).to_numpy()
    ho = pd.concat([ho, ho[zero].assign(id=tr.id.max() + 2)])
    hd = {"y1": {k: np.concatenate([v, v[zero]]) for k, v in hd["y1"].items()}}
    seen, kl = [], h.calc_kl_nb
    h.calc_kl_nb = lambda *a: seen.append(a) or kl(*a)
    try:
        out = h.fit_nb_gam("y1", tr, ho, td, hd)
    finally:
        h.calc_kl_nb = kl
    assert out["status"] == "ok", out
    assert np.isfinite([out[k] for k in ["train_kl", "holdout_kl", "train_mse", "holdout_mse"]]).all(), out
    # Both get the pooled training mean count, not a prediction of ~0
    hat = np.asarray(seen[1][3])
    as_zero = hat[np.flatnonzero(zero)]
    as_new = hat[len(zero) + np.arange(zero.sum())]
    assert np.allclose(as_zero, tr.y1.mean()) and np.allclose(as_new, tr.y1.mean()), (as_zero, as_new)
    print("[ok] the GAM predicts units with all-zero training counts and units without "
          "training rows, both with the pooled training mean")


def check_kl_dispersion():
    """With dispersion 5 in the data, each baseline's KL uses the dispersion
    it selected (the same for train and holdout), and that KL is lower than
    with dispersion 1."""
    tr, ho, td, hd = nb_data(n_units=60, curve=0.6, alpha=5.0)
    kl = h.calc_kl_nb
    for fit in [h.fit_nb_glm, h.fit_nb_gam]:
        seen = []
        h.calc_kl_nb = lambda *a: seen.append(a) or kl(*a)
        try:
            out = fit("y1", tr, ho, td, hd)
        finally:
            h.calc_kl_nb = kl
        assert out["status"] == "ok", out
        alphas = {a[4] for a in seen}
        assert len(seen) == 2 and len(alphas) == 1 and alphas.pop() >= 3, seen
        at_one = kl(*seen[1][:4], 1.0)
        assert out["holdout_kl"] < at_one, (out["holdout_kl"], at_one)
        print(f"[ok] {fit.__name__} scores its KL at its selected dispersion "
              f"{seen[1][4]} (holdout KL {out['holdout_kl']:.1f}, {at_one:.1f} at 1)")
    # The grid reaches the sweep's lowest dispersion, 0.5 (the GAM's unit
    # intercepts leave the dispersion to the counts; the GLM's dispersion
    # also absorbs the unit effects it leaves out)
    tr, ho, td, hd = nb_data(n_units=60, curve=0.6, alpha=0.5)
    seen = []
    h.calc_kl_nb = lambda *a: seen.append(a) or kl(*a)
    try:
        out = h.fit_nb_gam("y1", tr, ho, td, hd)
    finally:
        h.calc_kl_nb = kl
    assert out["status"] == "ok" and seen[1][4] == 0.5, (out, seen[1][4])
    print("[ok] fit_nb_gam selects dispersion 0.5 when the data have it")


def check_failed_fits():
    """A training outcome with no counts fits nothing ("no_fit"); a Wald test
    that returns NaN fails ("wald_failed", nothing selected) rather than
    passing as a fit that selected nothing. Both still give a finite KL."""
    tr, ho, td, hd = nb_data()
    tr = tr.assign(y1=0.0)
    for fit in [h.fit_nb_glm, h.fit_nb_gam]:
        out = fit("y1", tr, ho, td, hd)
        assert out["status"] == "no_fit" and out["features"] == "", out
        assert np.isfinite(out["holdout_kl"]), out
    # A Wald test that returns NaN without raising (as the GAM's spline test
    # did in small cells where one unit had nonzero counts; forced here, as
    # whether a cell gives one depends on the statsmodels version)
    from statsmodels.genmod.generalized_linear_model import GLMResults
    tr, ho, td, hd = nb_data()
    wald = GLMResults.wald_test_terms

    def nan_wald(self, *a, **k):
        res = wald(self, *a, **k)
        res.table["pvalue"] = np.nan
        return res

    GLMResults.wald_test_terms = nan_wald
    try:
        outs = [fit("y1", tr, ho, td, hd) for fit in [h.fit_nb_glm, h.fit_nb_gam]]
    finally:
        GLMResults.wald_test_terms = wald
    for out in outs:
        assert out["status"] == "wald_failed" and out["features"] == "", out
        assert np.isfinite(out["holdout_kl"]), out
    print("[ok] an all-zero outcome is no_fit; a NaN Wald test is wald_failed")


def check_mixed():
    from types import SimpleNamespace
    from scipy.stats import chi2
    # A p-value, not the chi-square density
    big, small = SimpleNamespace(llf=-100.0, params=[0] * 5), SimpleNamespace(llf=-103.0, params=[0] * 4)
    assert np.isclose(h.test_ll(big, small), chi2.sf(6.0, 1))

    tr, ho, td, hd = nb_data(n_units=40, rate=8)
    d = tr.assign(y1=np.log(tr.y1 + 1)).astype({"id": str})
    mods = h.fit_mixed_models(d, out_var="y1")
    for name in ["m_intercept", "m_time"]:
        m = mods[name]
        assert m.method == "ML", (name, m.method)
        # Each unit's random effects, as in statsmodels' conditional fit
        assert np.allclose(h.get_mixed_preds(m, d), m.fittedvalues), name
        # A unit the fit did not see: fixed effects only, and a wider SD
        new = d.iloc[:5].assign(id="unseen")
        assert np.allclose(h.get_mixed_preds(m, new), m.predict(new)), name
        assert (h.mixed_pred_sd(m, new) > np.sqrt(m.scale)).all(), name
        # A unit it saw: the residual variance plus its random effects'
        # variance given its data
        row = d.iloc[[0]]
        cov = m.random_effects_cov[row.id.iloc[0]]
        zz = np.array([1.0 if n == "id" else row[n].iloc[0] for n in cov.index])
        assert np.isclose(h.mixed_pred_sd(m, row)[0] ** 2, m.scale + zz @ cov.to_numpy() @ zz), name
        assert np.allclose(h.mixed_pred_sd(m, new), h.mixed_pred_sd(m, new.iloc[:5])), name
    # The fixed effects are tested on, and the final model is, a REML fit
    # (the selection tests use ML)
    from statsmodels.regression.mixed_linear_model import MixedLMResults
    tested, wald = [], MixedLMResults.wald_test_terms
    MixedLMResults.wald_test_terms = lambda self, *a, **k: tested.append(self.method) or wald(self, *a, **k)
    try:
        best, _ = h.return_linear_terms(**mods, df=d)
    finally:
        MixedLMResults.wald_test_terms = wald
    assert isinstance(best, h.MixedLMResultsWrapper) and best.method == "REML", type(best)
    assert tested == ["REML"], tested

    # The refit keeps the random effects of the model the tests chose. With a
    # unit intercept and no slopes, the intercept-only model is chosen; the
    # refit once added the better single slope anyway (7 of these 8 seeds)
    names = {"id": "id", "time": "id*time"}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        d = pd.DataFrame({"id": np.repeat(np.arange(40), 8),
                          "treat": np.repeat(rng.integers(0, 2, 40), 8).astype(float),
                          "time": rng.uniform(-1.5, 1.5, 320)})
        d["y1"] = rng.normal(0, 1, 40)[d.id] + rng.normal(0, 0.5, len(d))
        d = d.astype({"id": str})
        best, feats = h.return_linear_terms(**h.fit_mixed_models(d, out_var="y1"), df=d)
        res = [names[n] for n in best.cov_re.index] if hasattr(best, "cov_re") else []
        assert set(res) == {f for f in feats if f.startswith("id")} == {"id"}, (seed, feats, res)

    # No random slope on treat (constant within units); a treat-specific
    # time slope is called as the time*treat fixed effect
    rng = np.random.default_rng(9102)
    d = pd.DataFrame({"id": np.repeat(np.arange(40), 8),
                      "treat": np.repeat(rng.integers(0, 2, 40), 8).astype(float),
                      "time": rng.uniform(-1.5, 1.5, 320)})
    d["y1"] = rng.normal(0, 0.5, 40)[d.id] + 0.8 * d.treat * d.time + rng.normal(0, 0.5, len(d))
    d = d.astype({"id": str})
    mods = h.fit_mixed_models(d, out_var="y1")
    assert set(mods) == {"m_time", "m_intercept", "m_fe"}, list(mods)
    assert all("treat" not in m.cov_re.index for m in mods.values() if hasattr(m, "cov_re"))
    best, feats = h.return_linear_terms(**mods, df=d)
    assert "time*treat" in feats and not any("id*treat" in f for f in feats), feats

    # Scored on the count scale, with finite KL and MSE; a one-arm cell
    # drops treat
    for kw in [{}, {"all_control": True, "time_effect": 0}]:
        tr, ho, td, hd = nb_data(**kw)
        out = h.fit_mixed("y1", tr, ho, td, hd)
        assert out["status"] == "ok", (kw, out)
        assert np.isfinite([out[k] for k in ["train_kl", "holdout_kl", "train_mse", "holdout_mse"]]).all(), out
        if kw:
            assert "treat" not in out["features"], out
    print("[ok] the mixed model: ML fits, no treat slope, LRT p-values, the chosen random "
          "effects, time*treat, predictions with each unit's random effects, one-arm cells")


def check_lasso_ard():
    tr, ho, td, hd = nb_data()
    design = h.lm_design(tr, ho)
    x_train, x_holdout, names = design
    assert x_train.shape[1] == x_holdout.shape[1] == len(names)
    assert not any(n.count("id_") > 1 for n in names) and "treat time" in names
    assert np.allclose(x_train.mean(axis=0), 0, atol=1e-8)

    kl = h.calc_kl_log_normal
    for fit, const_sd in [(h.fit_lasso, True), (h.fit_ard, False)]:
        seen = []
        h.calc_kl_log_normal = lambda *a: seen.append(a) or kl(*a)
        try:
            out = fit("y1", tr, ho, td, hd, design)
        finally:
            h.calc_kl_log_normal = kl
        assert out["status"] == "ok", out
        feats = set(out["features"].split(","))
        assert "treat*time" in feats and not any("_" in f for f in feats), feats
        # Holdout: KL from the model's own mean and SD, MSE from its mean count
        n, p, y, mu, sd = seen[1]
        assert len(seen) == 2 and np.allclose(y, ho.y1) and (sd > 0).all()
        assert (np.ptp(sd) == 0) == const_sd, fit.__name__
        assert np.isclose(out["holdout_mse"], np.mean((y - h.log_normal_count_mean(mu, sd)) ** 2))
        assert 0 < out["holdout_kl"] < 5, out
        if const_sd:
            # The lasso's SD is its cross-validated error at the chosen
            # penalty, for train and holdout rows alike
            from sklearn.linear_model import LassoCV
            z = np.log(tr.y1.to_numpy() + 1)
            lcv = LassoCV().fit(x_train, z)
            cv_sd = np.sqrt(lcv.mse_path_[list(lcv.alphas_).index(lcv.alpha_)].mean())
            assert np.allclose(seen[0][4], cv_sd) and np.allclose(sd, cv_sd)

    models, fit_model = [], h.fit_nb_ard
    h.fit_nb_ard = lambda *a: models.append(fit_model(*a)) or models[-1]
    try:
        out = h.fit_nb_ard_baseline("y1", tr, ho, td, hd, design, random_seed=3)
    finally:
        h.fit_nb_ard = fit_model
    m, v = models[0].predict_f(x_holdout)
    hat = np.exp(m.numpy().ravel() + v.numpy().ravel() / 2)
    assert np.isclose(out["holdout_mse"], np.mean((ho.y1.to_numpy() - hat) ** 2)), out
    assert np.isfinite(out["holdout_kl"]) and out["status"] == "ok", out
    print("[ok] lasso and ARD scored on the count scale with their own SD and mean count; "
          "NB-ARD's MSE from its mean count")


def check_failures_flagged():
    """A fit that fails is flagged, makes no calls and is scored with the
    training-mean fallback; an error in a fit becomes an "error:" row."""
    import gpflow
    tr, ho, td, hd = nb_data()
    design = h.lm_design(tr, ho)
    y = ho.y1.to_numpy(dtype=float)
    nb_fallback = h.calc_kl_nb(hd["y1"]["n"], hd["y1"]["p"], y, np.full(len(y), tr.y1.mean()),
                               h.FALLBACK_NB_ALPHA)

    # NB-ARD whose latent means are NaN (as in ~1 in 5 small cells)
    fit_model = h.fit_nb_ard

    def nan_model(*a):
        m = fit_model(*a)
        f = m.predict_f
        m.predict_f = lambda x, **k: tuple(v * np.nan for v in f(x, **k))
        return m

    h.fit_nb_ard = nan_model
    try:
        out = h.fit_nb_ard_baseline("y1", tr, ho, td, hd, design, 3)
    finally:
        h.fit_nb_ard = fit_model
    assert out["status"] == "nonfinite" and out["features"] == "", out
    assert np.isclose(out["holdout_kl"], nb_fallback), (out, nb_fallback)
    assert np.isclose(out["holdout_mse"], np.mean((y - tr.y1.mean()) ** 2)), out

    # ARD with a negative predictive variance (a near-singular fit)
    predict_y = gpflow.models.GPR.predict_y
    gpflow.models.GPR.predict_y = lambda self, x, **k: (lambda m, v: (m, -v))(*predict_y(self, x, **k))
    try:
        out = h.fit_ard("y1", tr, ho, td, hd, design)
    finally:
        gpflow.models.GPR.predict_y = predict_y
    z = np.log(tr.y1.to_numpy() + 1)
    gauss_fallback = h.calc_kl_log_normal(hd["y1"]["n"], hd["y1"]["p"], y, z.mean(), np.std(z))
    assert out["status"] == "nonfinite" and out["features"] == "", out
    assert np.isclose(out["holdout_kl"], gauss_fallback), (out, gauss_fallback)

    # A constant training outcome: the fallbacks' SD is 0, the KL finite
    zero = tr.assign(y1=0.0)
    for fit in [h.fit_mixed, h.fit_lasso]:
        out = fit("y1", zero, ho, td, hd)
        assert out["features"] == "" and np.isfinite(out["holdout_kl"]), (fit.__name__, out)

    # ARD's lengthscales are bounded below (a collapsing one made its
    # predictions NaN), under the selection rule's 0.01
    kernels, init = [], gpflow.models.GPR.__init__
    gpflow.models.GPR.__init__ = lambda self, data, kernel, **k: kernels.append(kernel) or init(self, data, kernel, **k)
    try:
        out = h.fit_ard("y1", tr, ho, td, hd, design)
    finally:
        gpflow.models.GPR.__init__ = init
    ls = kernels[0].lengthscales
    assert out["status"] == "ok" and h.ARD_MIN_LENGTHSCALE < 0.01
    assert np.isclose(float(ls.transform.forward(-1e3)), h.ARD_MIN_LENGTHSCALE), ls.transform
    assert (ls.numpy() >= h.ARD_MIN_LENGTHSCALE).all()
    # NB-ARD's too
    m = h.fit_nb_ard(design[0], tr.y1.values, *h.nb_ard_inducing_points(design[0], 3))
    assert np.isclose(float(m.kernel.lengthscales.transform.forward(-1e3)), h.ARD_MIN_LENGTHSCALE)
    # A lengthscale still at its start (a column with no gradient) is not
    # selected, even inside (0.01, 6)
    start = h.ard_initial_lengthscales(design[0])
    ls_test = start.copy()
    ls_test[:3] = [2.0, 1e-3, 7.0]
    sel = h.ard_selected(ls_test, design[0])
    assert sel[0] and not sel[1] and not sel[2] and not sel[3:].any(), sel

    # A GP's log probability of -inf is floored, as every method's is; only
    # NaN fails the fit
    m = h.fit_nb_ard(design[0], tr.y1.values, *h.nb_ard_inducing_points(design[0], 3))
    parts = [("train", design[0], tr, td), ("holdout", design[1], ho, hd)]
    log_prob = h.gp_log_prob
    for bad, want_ok in [(-np.inf, True), (np.nan, False)]:
        h.gp_log_prob = lambda *a: np.r_[bad, log_prob(*a)[1:]]
        try:
            scores, ok = h.score_nb_gp(m, "y1", parts, tr.y1.mean())
        finally:
            h.gp_log_prob = log_prob
        assert ok == want_ok and np.isfinite(scores["holdout_kl"]), (bad, ok, scores)

    # An error in a fit, and in waveome's scoring
    def broken(o, *a):
        raise ValueError("boom")
    out = h.run_baseline(broken, "y1", tr, ho, td, hd)
    assert out["status"] == "error:ValueError" and out["features"] == "", out
    assert all(np.isnan(out[k]) for k in h.SCORE_KEYS), out
    out = h.score_waveome(None, "y1", tr, ho, td, hd, ["id", "treat", "time"])
    assert out["status"].startswith("error:") and np.isnan(out["holdout_kl"]), out
    print("[ok] failed fits flagged, no calls, scored with the training-mean fallback; "
          "errors become error rows")


def check_stale_install():
    """A cell stops before any work when the installed library is not this
    checkout's (it would run older code)."""
    prov = h.provenance
    h.provenance = lambda: {**prov(), "waveome_sha256": "stale"}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                h.run_cell(2, 10, 0.0, 0.5, 0, tmp, 1)
            except RuntimeError as exc:
                assert "reinstall" in str(exc), exc
                assert not os.listdir(tmp), os.listdir(tmp)
            else:
                raise AssertionError("run_cell ran with a stale install")
    finally:
        h.provenance = prov
    print("[ok] a stale install stops the cell before any work")


def main():
    check_regeneration()
    check_glm_selects()
    check_gam_selects()
    check_one_arm()
    check_gam_sparse_units()
    check_kl_dispersion()
    check_failed_fits()
    check_mixed()
    check_lasso_ard()
    check_failures_flagged()
    check_stale_install()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
