"""The simulation's KL for models fit to log(y + 1) is on the count scale.

calc_kl_all's Gaussian branches (mixed_lm, lasso, ARD) used a density of
log(y + 1) as the model's probability of each count, against the true count
pmf, so those methods' KL came out ~0.3-1.5 nats per observation too low,
often below 0 (better than the true model). Checked here:

  1. log_count_prob is a probability: it sums to 1 over the counts, matches
     the plain CDF difference where that is accurate, and stays finite and
     decreasing far into the tail, where the CDF difference cancels to 0;
  2. on counts from a known NB, a well-fit Gaussian of log(y + 1) scores a
     positive KL with calc_kl_log_normal, where calc_kl_all's Gaussian
     branch scores it below 0;
  3. log_normal_count_mean is the mean count of the model;
  4. true_pmf leaves calc_kl_all's NB scores unchanged;
  5. nb_gp_mean_count is the NB GP's mean count, exp(m + v/2) of its latent
     (above predict_y's exp(m)), and refuses another likelihood.

No pytest in this environment, so this runs directly:

    python tests/test_sim_kl.py
"""
import os
import sys
import warnings

import numpy as np
from scipy.stats import nbinom, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The checkout's waveome, not an installed copy
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples", "simulations"))
import sim_waveome_hpc_run as h  # noqa: E402

warnings.filterwarnings("ignore")


def check_log_count_prob():
    y = np.arange(0, 200000)
    for mu, sd in [(0.0, 0.5), (2.0, 1.0), (3.0, 0.05), (6.0, 2.0)]:
        # (plus the mass above the largest count summed)
        total = np.exp(h.log_count_prob(y, mu, sd)).sum() + norm.sf(np.log(y[-1] + 1.5), mu, sd)
        assert abs(total - 1) < 1e-6, (mu, sd, total)
        lo = np.where(y[:50] == 0, -np.inf, np.log(y[:50] + 0.5))
        direct = norm.cdf(np.log(y[:50] + 1.5), mu, sd) - norm.cdf(lo, mu, sd)
        ok = direct > 1e-12
        assert np.allclose(np.exp(h.log_count_prob(y[:50], mu, sd))[ok], direct[ok], rtol=1e-8)
    far = np.array([100, 1000, 10000, 100000])
    lq = h.log_count_prob(far, 0.0, 0.5)
    direct = norm.cdf(np.log(far + 1.5), 0, 0.5) - norm.cdf(np.log(far + 0.5), 0, 0.5)
    assert (direct == 0).any() and np.isfinite(lq).all() and (np.diff(lq) < 0).all(), (lq, direct)
    print("[ok] log_count_prob sums to 1, matches the CDF difference, and holds in the far tail")


def check_kl_sign():
    rng = np.random.default_rng(9102)
    mu_true, alpha = 20.0, 0.5
    n, p = 1 / alpha, 1 / (1 + alpha * mu_true)
    y = rng.negative_binomial(n, p, size=20000).astype(float)
    z = np.log(y + 1)
    m, s = z.mean(), z.std()
    nn, pp = np.full(len(y), n), np.full(len(y), p)
    new = h.calc_kl_log_normal(nn, pp, y, m, s)
    old = h.calc_kl_all(n=nn, p=pp, x=None, y=y, est_m=None, m_type="lasso", log_y=True,
                        y_pred=np.full(len(y), m))
    assert new > 0 > old, (new, old)
    print(f"[ok] a fitted Gaussian of log(y + 1) scores KL {new:.3f} on the count scale "
          f"({old:.3f} with calc_kl_all's density)")


def check_mean():
    rng = np.random.default_rng(9102)
    for mu, sd in [(1.0, 0.5), (3.0, 1.0)]:
        mc = np.mean(np.exp(rng.normal(mu, sd, 2_000_000)) - 1)
        assert abs(h.log_normal_count_mean(mu, sd) / mc - 1) < 0.01, (mu, sd)
    print("[ok] log_normal_count_mean is the model's mean count")


def check_nb_unchanged():
    rng = np.random.default_rng(9102)
    mu = rng.gamma(2, 5, 500)
    alpha = 0.5
    n, p = 1 / alpha, 1 / (1 + alpha * mu)
    y = rng.negative_binomial(n, p).astype(float)
    hat = mu * rng.uniform(0.5, 1.5, len(mu))
    got = h.calc_kl_all(n=n, p=p, x=None, y=y, est_m=None, m_type="glm", y_pred=hat, alpha=2.0)
    p_x = nbinom(n=n, p=p).pmf(y)
    s2 = hat + 2.0 * hat ** 2 + 1e-6
    q_x = nbinom(n=hat ** 2 / (s2 - hat) + 1e-6, p=hat / s2 + 1e-6).pmf(y)
    for v in (p_x, q_x):
        v[v <= 0], v[v >= 1] = 0.001, 0.999
    assert np.isclose(got, np.mean(np.log(p_x / q_x)), rtol=1e-12), got
    print("[ok] calc_kl_all's NB KL is unchanged")


def check_nb_gp_mean():
    import gpflow
    rng = np.random.default_rng(9102)
    x = rng.normal(size=(60, 2))
    y = rng.poisson(np.exp(1 + x[:, 0]))
    model = h.fit_nb_ard(x, y, x.copy(), False)
    m, v = (a.numpy().ravel() for a in model.predict_f(x))
    hat = h.nb_gp_mean_count(model, x)
    assert np.allclose(hat, np.exp(m + v / 2)) and (v > 0).all()
    assert (hat > model.predict_y(x)[0].numpy().ravel()).all()
    gpr = gpflow.models.GPR((x, y.reshape(-1, 1).astype(float)), gpflow.kernels.SquaredExponential())
    try:
        h.nb_gp_mean_count(gpr, x)
    except TypeError:
        pass
    else:
        raise AssertionError("nb_gp_mean_count accepted a Gaussian likelihood")
    print("[ok] nb_gp_mean_count is exp(m + v/2), above predict_y's exp(m)")


def main():
    check_log_count_prob()
    check_kl_sign()
    check_mean()
    check_nb_unchanged()
    check_nb_gp_mean()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
