# Libraries
import functools
import glob
import hashlib
import importlib.metadata
import os
import pickle
import platform
import re
import shutil
import socket
import subprocess
import threading
import time
import warnings

import gpflow
import numpy as np
import pandas as pd
import psutil
import statsmodels as sm
import tensorflow as tf
from joblib import Parallel, delayed
from scipy.linalg import LinAlgError
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.utils._testing import ignore_warnings
from statsmodels.formula.api import glm, mixedlm
from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from tqdm import tqdm

import waveome
from waveome.kernels import Categorical
from waveome.model_search import GPSearch
from waveome.utilities import tqdm_joblib

# Options
warnings.simplefilter('ignore', ConvergenceWarning)
warnings.simplefilter('ignore', RuntimeWarning)
warnings.simplefilter('ignore', sm.tools.sm_exceptions.ValueWarning)
# gpflow.config.set_default_float(np.float32)

# Objects
## Specify kernels
# First kernel is just a simple time varying covariance structure + unit offset
k1 = (gpflow.kernels.Matern12(variance=1.0,
                              lengthscales=1.0,
                              active_dims=[2]) +
      Categorical(variance=2.0,
                  active_dims=[0]))

# Second kernel is random unit specfic effect + time varying unit specific effect + 
# periodic overall effect
k2 = (#Categorical(variance=0.5,
      #            active_dims=[0]) + 
      gpflow.kernels.Matern12(variance=1., #0.5 
                                        lengthscales=0.5, 
                                        active_dims=[2]) * 
     Categorical(active_dims=[0]) + 
     gpflow.kernels.Periodic(
         base_kernel=gpflow.kernels.SquaredExponential(
             variance=2., active_dims=[2]), # variance=2.5
         period=3.0))

# Third kernel is random unit specific effect + treatment effect
k3 = (Categorical(active_dims=[0], variance=0.5) + 
      Categorical(active_dims=[1]) * 
      gpflow.kernels.Linear(variance=0.1, 
                            active_dims=[2]))

# Fourth kernel is random unit effect + nonlinear random treatment effect over time + 
# nonlinear individual effect over time
k4 = (#Categorical(active_dims=[0]) + 
      Categorical(active_dims=[1], variance=0.001) * 
      gpflow.kernels.Polynomial(degree=2, 
                                offset=3., #0.05, 
                                variance=1., #0.05, 
                                active_dims=[2]) + 
#       gpflow.kernels.Linear(active_dims=[2]) + 
      Categorical(active_dims=[0]) *
      # gpflow.kernels.Matern12(variance=1.0, 
      #                         lengthscales=3.0, 
      #                         active_dims=[2]) + 
      gpflow.kernels.SquaredExponential(variance=2.,
                                        lengthscales=0.5,
                                        active_dims=[2]))


# Kernel dictonary
kern_out = {'y1': {'model': k1},
            'y2': {'model': k2},
            'y3': {'model': k3},
            'y4': {'model': k4}}

# Functions
def train_rows(n_rows, random_seed):
    """Positions of the training rows in simulate_split's 80/20 split of a
    cell's n_rows rows (sim_data numbers its rows 0..n_rows-1). The split's
    random state is its own, so computing it leaves numpy's global stream,
    which sim_data draws from, untouched."""
    return (pd.RangeIndex(n_rows).to_series()
            .sample(frac=0.8, random_state=random_seed).index.to_numpy())


def sim_data(
    rate=12,
    num_units=50,
    fixed_num=False, 
    include_output=True,
    kern_out=None,
    eps=0,
    alpha=1.,
    random_seed=None,
):
    """ Simulate data for evalulation with known GP process.

    """
    
    # Set random seed
    if random_seed is not None:
        np.random.seed(random_seed)
    if num_units < 2:
        raise ValueError("sim_data needs at least 2 units, one per treatment arm")

    # Assign treatment group to each unit and sample its number of
    # observations, redrawn until both arms have rows in the training split
    # (simulate_split's; the whole data when there is no seed), so every cell
    # has a treatment contrast to learn from. A first draw that has one is
    # kept, so those seeds' data are as before; only one-arm seeds change.
    #treat_group = np.repeat([0,1], num_units/2)
    while True:
        prob_treat = np.random.beta(a=1, b=1)
        treat_group = np.random.binomial(n=1, p=prob_treat, size=num_units)

        # Sample number of observations for each unit
        if fixed_num:
            num_obs = np.repeat(rate, num_units)
        else:
            num_obs = np.random.poisson(lam=rate, size=num_units)

        row_treat = np.repeat(treat_group, num_obs)
        if random_seed is not None:
            row_treat = row_treat[train_rows(len(row_treat), random_seed)]
        if len(np.unique(row_treat)) == 2:
            break

    # Sample from uniform distribution for observation times
    x = np.concatenate(
        [np.sort(np.round(np.random.uniform(low=0, high=12, size=i),1)) for i in num_obs],
        axis=0
    )

    # Standardize
    x = (x - x.mean()) / x.std()

    # Put unit ID and observation time together
    df = np.array(
        [np.repeat(np.arange(num_units), num_obs),
        np.repeat(treat_group, num_obs),
        x],
        dtype=gpflow.default_float()
    ).T
    
    df = pd.DataFrame(
        df,
        columns = ['id', 'treat', 'time']
    )

    likelihood_params = {}
        
    if include_output and kern_out is not None:

        for k in kern_out.keys():
        
            # Simulate output
            try:
                f_ = np.random.multivariate_normal(
                    mean=np.zeros_like(df.iloc[:,0]).flatten(),
                    cov=(
                        kern_out[k]['model'](df)
                        +1e-6*np.eye(df.shape[0], dtype=gpflow.default_float())
                    ),
                    size=1
                )[0]
            except:
                return None, None
            
            # Add noise
            # df[k] = f_ + np.random.normal(loc=0, scale=eps, size=len(f_))
            f_noise_ = f_ + np.random.normal(loc=0, scale=eps, size=len(f_))

            # Transform latent value
            mu_ = np.exp(f_noise_)

            # # Sample dispersion parameter
            # alpha_ = np.random.exponential(scale=1.)
            alpha_ = alpha

            # Transform params to variance
            sigma2_ = mu_ + alpha_ * mu_**2
            p_ = (mu_ / sigma2_)
            n_ = (mu_**2) / (sigma2_ - mu_)

            # Store parameters from likelihood
            likelihood_params[k] = {
                "p": p_,
                "n": n_,
                "alpha": alpha_,
                # True latent signal, before noise (for sim_snr_table.py)
                "f": f_,
            }

            # Now get observed values
            df[k] = np.random.negative_binomial(
                n=n_.flatten(),
                p=p_.flatten(),
                size=len(f_)
            ).astype(float)

    return df, likelihood_params

def retrieve_features_in_models(model_object):
    out = {}

    # Get additive kernel specific feature names 
    for k, v in model_object.models.items():

        # # Search model
        # if model_object.model_selection_type == "stepwise":
        #     out[k] = (
        #         [
        #             "*".join(np.array(model_object.feat_names)[np.array(y, dtype=np.int32)]) for y in 
        #                 [re.findall(r"\d+", x) for x in 
        #                     v["best_model"].split("+")
        #                 ]
        #         ]
        #     )
        # # Penalization model
        # else:
        out[k] = (
            [
                "*".join(np.array(model_object.feat_names)[np.array(y, dtype=np.int32)]) for y in 
                    [re.findall(r"\[(\d+)\]", x) for x in 
                        v.kernel_name.split("+")
                    ]
            ]
        )
    
    return out

def fit_mixed_models(lm_train_df, out_var="y1"):
    """The candidate models of fit_mixed: fixed effects time, treat and
    time:treat, with a random intercept and time slope per unit, a random
    intercept only, or no random effects. Fit by maximum likelihood
    (reml=False), so the likelihood-ratio tests of return_linear_terms compare
    log-likelihoods on one footing (REML ones are not comparable across
    models, or with the GLM's). A term that does not vary in the training data
    is left out (time:treat with it), with any random slope on it.

    There is no random slope on treat: treat is constant within each unit,
    so such a "slope" only lets the between-unit variance differ by arm,
    which is not a treatment effect on the mean, yet it was scored as a
    treat call (in ~6-8% of fits on outcomes without one)."""
    model_name_list = ["m_time", "m_intercept", "m_fe"]
    terms = [t for t in ["time", "treat"] if lm_train_df[t].nunique() > 1]
    if len(terms) == 2:
        terms.append("time:treat")
    formula = f"{out_var} ~ {'+'.join(terms) or '1'}"
    re_list = ["1 + time", "1", ""]

    out_dict = {}

    for m, r in zip(model_name_list, re_list):
        if any(t.strip() not in terms for t in r.split("+")[1:]):
            out_dict[m] = None
            continue
        try:
            if m != "m_fe":
                out_dict[m] = mixedlm(
                    formula=formula,
                    re_formula=r,
                    data=lm_train_df,
                    groups="id"
                ).fit(reml=False)
            else:
                out_dict[m] = glm(
                    formula=formula,
                    data=lm_train_df
                ).fit()
        except: # (np.linalg.LinAlgError, ValueError) as e:
            out_dict[m] = None

    return out_dict

def test_ll(larger_model, smaller_model):
    from scipy.stats import chi2
    if larger_model is None and smaller_model is None:
        return np.nan
    elif larger_model is None:
        return 1.
    elif smaller_model is None:
        return 0.
    else:
        if smaller_model.llf > larger_model.llf:
            return 1.
        df = len(larger_model.params) - len(smaller_model.params)
        val = -2 * (smaller_model.llf - larger_model.llf)
        return chi2.sf(x=val, df=df)

def return_linear_terms(m_time, m_intercept, m_fe, df, cutoff=0.05):
    # Random effects: a time slope, else an intercept, else none, each kept
    # when a likelihood-ratio test prefers it to the next simpler structure
    if test_ll(m_time, m_intercept) < 0.05:
        b_mod = m_time
        re_vals = ["id", "id*time"]
    elif test_ll(m_intercept, m_fe) < 0.05:
        b_mod = m_intercept
        re_vals = ["id"]
    else:
        b_mod = m_fe
        re_vals = []

    if b_mod is None:
        return None, []

    # The fixed effects are tested, and the final model fit, by REML; ML is
    # for the likelihood-ratio tests above. (ML underestimates the variances,
    # which made the Wald tests liberal with few units: ~11% false treat
    # calls at 10 units against ~8% by REML.) The GLM's Wald tests already
    # use the unbiased residual variance.
    re_form = "1" + "".join("+" + x.replace("id*", "") for x in re_vals if x != "id")
    is_glm = isinstance(b_mod, sm.genmod.generalized_linear_model.GLMResultsWrapper)
    wald_mod = b_mod
    if not is_glm:
        try:
            wald_mod = mixedlm(
                formula=b_mod.model.formula,
                re_formula=re_form,
                data=df,
                groups="id"
            ).fit(reml=True)
        except Exception as exc:  # noqa: BLE001 - test on the ML fit
            print(f"mixed model: REML refit failed ({type(exc).__name__}: {exc}); "
                  "Wald tests on the ML fit")

    # Now get significant fixed effects from best model
    wt = wald_mod.wald_test_terms(scalar=True)
    fe_vals = wt.table.query("pvalue < 0.05").index.tolist()
    fe_vals = [x for x in fe_vals if "Intercept" not in x]

    # Refit on the selected fixed effects, with the chosen model's random
    # effects
    fe_form = f"{b_mod.model.endog_names} ~ {'+'.join(fe_vals) or '1'}"

    try:
        if is_glm:
            b_mod_out = glm(
                formula=fe_form,
                data=df
            ).fit()
        else:
            b_mod_out = mixedlm(
                formula=fe_form,
                re_formula=re_form,
                data=df,
                groups="id"
            ).fit(reml=True)
    except:
        b_mod_out = wald_mod

    return b_mod_out, ([x.replace(":", "*") for x in fe_vals] + re_vals)


def get_mixed_preds(mod, x_input):
    """Predictions on the model's (log) scale: the fixed effects plus, for a
    mixed model, each unit's predicted random effects times their regressors
    (1 for the random intercept, which statsmodels names after the grouping
    column, "id"; the covariate for a random slope). A unit the fit did not
    see gets random effects of 0. (This once multiplied the random intercept
    by the unit's id number.)"""
    preds = np.asarray(mod.predict(x_input), dtype=float)
    if isinstance(mod, MixedLMResultsWrapper):
        re = pd.DataFrame(mod.random_effects).T
        for name in re.columns:
            b = x_input["id"].map(re[name]).fillna(0.0).to_numpy(dtype=float)
            z = x_input[name].to_numpy(dtype=float) if name in ("time", "treat") else 1.0
            preds = preds + b * z
    return preds


def mixed_pred_sd(mod, x_input):
    """Predictive SD on the model's (log) scale for get_mixed_preds: the
    residual SD, plus the variance of the unit's random effects at its
    covariates: for a unit the fit saw, given its data (random_effects_cov;
    with one or two rows its random effects are uncertain, and leaving that
    out let the SD collapse when the residual variance did); for a unit it
    did not see, their whole variance (cov_re)."""
    var = np.full(len(x_input), float(mod.scale))
    if isinstance(mod, MixedLMResultsWrapper):
        names = list(mod.cov_re.index)
        z = np.column_stack([
            x_input[name].to_numpy(dtype=float) if name in ("time", "treat")
            else np.ones(len(x_input)) for name in names])
        units = x_input["id"].to_numpy()
        for u in np.unique(units):
            rows = units == u
            cov = mod.random_effects_cov[u] if u in mod.random_effects_cov else mod.cov_re
            cov = cov.loc[names, names].to_numpy()
            var[rows] += np.einsum("ij,jk,ik->i", z[rows], cov, z[rows])
    # With one or two rows per unit the fit can interpolate (a residual
    # variance of ~1e-10), and rounding then leaves a variance just below 0
    return np.sqrt(np.maximum(var, 0.0))


def fit_mixed(o, train_df, holdout_df, train_dict, holdout_dict):
    """Gaussian linear mixed model of log(y + 1) for outcome `o`, units as
    groups: fixed effects time, treat and time:treat, with a random intercept
    and time slope, an intercept only, or no random effects, chosen by
    likelihood-ratio tests (fit_mixed_models, return_linear_terms), then
    refit on the fixed effects with Wald p < 0.05. Features are the selected
    fixed effects (time, treat, time*treat) and random effects (id,
    id*time). (time:treat is new, as it was for the GLM: without it the
    model could not call the interaction.)

    Scored on the count scale like the NB methods: the KL uses each count's
    probability under the model (calc_kl_log_normal), with the predictive SD
    of mixed_pred_sd, and the MSE uses the model's mean count. (The KL once
    used a density of log(y + 1), whose mean was a count and whose SD was the
    raw counts'.)

    Returns the features, train/holdout KL and MSE, and a status: "ok",
    "no_fit" (no model) or "nonfinite" (non-finite predictions); a failed
    fit makes no calls and is scored with the training mean and SD of
    log(y + 1).
    """
    def log_scale(df):
        return df.assign(**{o: np.log(df[o] + 1)}).astype({"id": str})

    lm_train_df = log_scale(train_df)
    try:
        best, feats = return_linear_terms(**fit_mixed_models(lm_train_df, out_var=o), df=lm_train_df)
    except Exception:
        best, feats = None, []

    def mu_sd(part, df):
        lm_df = log_scale(df)
        return get_mixed_preds(best, lm_df), mixed_pred_sd(best, lm_df)

    scores, ok = _score_log_normal(
        o, [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)],
        None if best is None else mu_sd, lm_train_df[o].to_numpy(dtype=float))
    status = "no_fit" if best is None else ("ok" if ok else "nonfinite")
    # A failed fit makes no calls
    return {"features": ",".join(feats) if ok else "", "status": status, **scores}


# Each observation's log probability under a method is floored here, the
# same for every method, so that no single row makes a cell's KL infinite
# (it only stands in for an underflow)
LOG_FLOOR = np.log(1e-300)
# A fit that fails predicts the training mean count, as an NB with this
# dispersion (as fit_nb_glm does when no dispersion fits)
FALLBACK_NB_ALPHA = 1.0


def true_log_pmf(n, p, y):
    """log P(y) under the true NB: the term every method's KL shares."""
    from scipy.stats import nbinom
    return nbinom.logpmf(np.asarray(y, dtype=float), n, p)


def kl_from_log_prob(n, p, y, log_q):
    """KL: the mean over the observations of log p_true(y) - log q(y), each
    log q floored at LOG_FLOOR, the same for every method. (Each method once
    had its own floor: the NB ones replaced q = 0 with 0.001 but let a
    subnormal q through, giving an infinite KL, and the Gaussian ones
    floored at 1e-300.) A NaN log q gives a NaN KL; the fits flag those
    first."""
    log_q = np.maximum(np.asarray(log_q, dtype=float), LOG_FLOOR)
    return float(np.mean(true_log_pmf(n, p, y) - log_q))


def nb_log_prob(y, mu, alpha):
    """log P(y) under an NB with mean mu and dispersion alpha (variance
    mu + alpha mu^2)."""
    from scipy.stats import nbinom
    size = 1.0 / alpha
    return nbinom.logpmf(np.asarray(y, dtype=float), size,
                         size / (size + np.asarray(mu, dtype=float)))


def calc_kl_nb(n, p, y, mu, alpha):
    """KL of an NB model with mean mu and dispersion alpha (GLM, GAM, and
    the fallback of a fit that fails)."""
    return kl_from_log_prob(n, p, y, nb_log_prob(y, mu, alpha))


def _score_nb(o, parts, hat_of, alpha, train_mean):
    """KL and MSE of an NB model with dispersion alpha whose mean count on a
    data frame is hat_of(df), on each (part, df, true). If any mean is
    non-finite, every part is scored with the fallback of a failed fit (the
    training mean count, dispersion FALLBACK_NB_ALPHA).

    Returns the scores and whether the model's own predictions were used.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        hats = {part: np.asarray(hat_of(df), dtype=float) for part, df, _ in parts}
    ok = all(np.isfinite(hat).all() for hat in hats.values())
    if not ok:
        hats = {part: np.full(len(df), train_mean) for part, df, _ in parts}
        alpha = FALLBACK_NB_ALPHA
    out = {}
    for part, df, true in parts:
        y = df[o].to_numpy(dtype=float)
        out[f"{part}_kl"] = calc_kl_nb(true[o]["n"], true[o]["p"], y, hats[part], alpha)
        out[f"{part}_mse"] = float(np.mean((y - hats[part]) ** 2))
    return out, ok


def log_count_prob(y, mu, sd):
    """log P(count y) under a Normal(mu, sd) model of log(y + 1): the
    probability of the log(y + 1) values that round to count y,
    [log(y + 0.5), log(y + 1.5)), with everything below log(1.5) on 0.
    Computed in log space, so a far tail does not cancel to 0; floored at
    log(1e-300)."""
    from scipy.special import log_ndtr
    y, mu, sd = (np.asarray(v, dtype=float) for v in (y, mu, sd))
    a = np.where(y == 0, -np.inf, (np.log(y + 0.5) - mu) / sd)
    b = (np.log(y + 1.5) - mu) / sd
    # Phi(b) - Phi(a) = Phi(-a) - Phi(-b): work in the lower tail
    flip = a > 0
    hi, lo = np.where(flip, -a, b), np.where(flip, -b, a)
    log_hi = log_ndtr(hi)
    with np.errstate(divide="ignore"):
        out = log_hi + np.log1p(-np.exp(log_ndtr(lo) - log_hi))
    return np.maximum(out, np.log(1e-300))


def calc_kl_log_normal(n, p, y, mu, sd):
    """KL of a Gaussian model of log(y + 1) with mean mu and sd, on the count
    scale like the NB models: q is the probability of each observed count
    (log_count_prob). (A density of log(y + 1) was once used as q, which is
    on another scale from the true count pmf and put these methods ~0.3-1.5
    nats per observation ahead of the NB methods.) sd is floored at 1e-6: a
    constant training outcome gives sd 0."""
    sd = np.maximum(np.asarray(sd, dtype=float), 1e-6)
    return kl_from_log_prob(n, p, y, log_count_prob(y, mu, sd))


def _score_log_normal(o, parts, mu_sd, z_train):
    """KL and MSE of a Gaussian model of log(y + 1) on each (part, df, true):
    the KL on the count scale (calc_kl_log_normal), the MSE of the model's
    mean count. mu_sd(part, df) gives the model's mean and SD of log(y + 1);
    None means there is no model. With no model, or if any prediction (or
    mean count) is non-finite, every part is scored with the training mean
    and SD of log(y + 1) instead.

    Returns the scores and whether the model's own predictions were used.
    """
    preds = None
    if mu_sd is not None:
        preds = {}
        with np.errstate(over="ignore", invalid="ignore"):
            for part, df, _ in parts:
                mu, sd = (np.asarray(v, dtype=float) for v in mu_sd(part, df))
                hat = log_normal_count_mean(mu, np.maximum(sd, 1e-6))
                preds[part] = (mu, sd, hat)
        if not all(np.isfinite(np.r_[mu, sd, hat]).all() for mu, sd, hat in preds.values()):
            preds = None
    out = {}
    for part, df, true in parts:
        y = df[o].to_numpy(dtype=float)
        if preds is None:
            mu, sd = np.full(len(df), z_train.mean()), np.full(len(df), np.std(z_train))
            hat = log_normal_count_mean(mu, np.maximum(sd, 1e-6))
        else:
            mu, sd, hat = preds[part]
        out[f"{part}_kl"] = calc_kl_log_normal(true[o]["n"], true[o]["p"], y, mu, sd)
        out[f"{part}_mse"] = float(np.mean((y - hat) ** 2))
    return out, preds is not None


def gp_log_prob(model, x, y):
    """Each observation's log predictive probability under a GP model with
    a count likelihood (waveome, NB-ARD)."""
    return model.predict_log_density((
        tf.convert_to_tensor(np.asarray(x), dtype=tf.dtypes.double),
        tf.convert_to_tensor(np.asarray(y, dtype=float).reshape(-1, 1), dtype=tf.dtypes.double),
    )).numpy().ravel()


def score_nb_gp(model, o, parts, train_mean):
    """KL and MSE of an NB GP (waveome, NB-ARD) on each (part, x, df, true):
    the KL from its predictive count pmf (gp_log_prob), the MSE from its mean
    count (nb_gp_mean_count). If any of these is non-finite, every part is
    scored with the fallback of a failed fit: the training mean count, as an
    NB with dispersion FALLBACK_NB_ALPHA. (A non-finite probability once
    counted as 0.001, silently.)

    Returns the scores and whether the model's own predictions were used.
    """
    preds = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for part, x, df, _ in parts:
            preds[part] = (gp_log_prob(model, x, df[o]), nb_gp_mean_count(model, x))
    # A log probability of -inf is floored, as for every method; NaN or +inf,
    # or a non-finite mean count, is a failed fit
    ok = all(not np.isnan(lq).any() and (lq < np.inf).all() and np.isfinite(hat).all()
             for lq, hat in preds.values())
    out = {}
    for part, x, df, true in parts:
        y = df[o].to_numpy(dtype=float)
        if ok:
            log_q, hat = preds[part]
        else:
            hat = np.full(len(df), train_mean)
            log_q = nb_log_prob(y, hat, FALLBACK_NB_ALPHA)
        out[f"{part}_kl"] = kl_from_log_prob(true[o]["n"], true[o]["p"], y, log_q)
        out[f"{part}_mse"] = float(np.mean((y - hat) ** 2))
    return out, ok


def log_normal_count_mean(mu, sd):
    """Mean count under a Normal(mu, sd) model of log(y + 1), the point
    prediction scored by MSE. (exp(mu) is the median of y + 1, not of y.)"""
    return np.exp(np.asarray(mu, dtype=float) + np.asarray(sd, dtype=float) ** 2 / 2) - 1


def nb_gp_mean_count(model, x):
    """Mean count of a GP with waveome's NB likelihood (log link) at x,
    E[exp(f)] = exp(m + v/2) over the latent f ~ N(m, v): the point
    prediction scored by MSE, as for the models of log(y + 1). (predict_y's
    mean is exp(m), which leaves out the latent variance.) A non-finite
    prediction is NaN; score_nb_gp then scores the fit as failed."""
    if not isinstance(model.likelihood, waveome.likelihoods.NegativeBinomial):
        raise TypeError(f"nb_gp_mean_count needs waveome's NB likelihood, not {type(model.likelihood)}")
    m, v = model.predict_f(tf.convert_to_tensor(np.asarray(x), dtype=tf.dtypes.double))
    hat = np.exp(m.numpy().ravel() + v.numpy().ravel() / 2)
    hat[~np.isfinite(hat)] = np.nan
    return hat


# NB-ARD uses waveome's own sparse approximation (SparseGP in
# model_classes.py): every training row as a fixed inducing point when there
# are at most this many, otherwise a seeded random subset of this size that is
# trained. An exact variational GP has a parameter per pair of training rows
# and does not finish at 6,400 observations.
NB_ARD_INDUCING = 500


# ARD's and NB-ARD's lowest lengthscale (ard_kernel)
ARD_MIN_LENGTHSCALE = 1e-3


def ard_initial_lengthscales(x):
    """Starting lengthscales for ARD and NB-ARD: sqrt(columns) for each.

    The inputs are standardized, so two rows differ by about 2 per column in
    squared distance. With every lengthscale at 1 the kernel between distinct
    rows is ~exp(-columns), zero at the hundreds of columns the id dummies and
    their interactions give, and the lengthscales get no gradient and never
    leave their start -- which passes the selection rule (0.01 < ls < 6), so
    nearly every feature was selected. At sqrt(columns) the kernel starts near
    exp(-1) and the data decide.
    """
    d = x.shape[1]
    return np.full(d, np.sqrt(d))


def ard_kernel(x):
    """The ARD squared-exponential kernel of ARD and NB-ARD: lengthscales
    start at sqrt(columns) (ard_initial_lengthscales) and are bounded below
    at ARD_MIN_LENGTHSCALE. One collapsing to ~1e-8 made the predictions NaN
    (ARD in ~1 in 7 small-cell fits, NB-ARD in 1 in 6 to 1 in 3). The bound is
    under the selection rule's 0.01, so a collapsed lengthscale is still not
    selected."""
    kernel = gpflow.kernels.SquaredExponential(lengthscales=ard_initial_lengthscales(x))
    kernel.lengthscales = gpflow.Parameter(
        kernel.lengthscales.numpy(), transform=gpflow.utilities.positive(lower=ARD_MIN_LENGTHSCALE))
    return kernel


def ard_selected(ls, x):
    """Columns ARD and NB-ARD select: a lengthscale in (0.01, 6) that the fit
    moved from its start. At 10 units the start, sqrt(columns) ~5, is inside
    (0.01, 6), and a column with no gradient (e.g. a control unit's
    id x treat, all zeros) never leaves it; such columns were selected
    regardless (ARD called treat in 12 of 12 fits on outcomes without it,
    against 2 of 12 counting lengthscales that moved)."""
    return (ls < 6) & (ls > 0.01) & ~np.isclose(ls, ard_initial_lengthscales(x))


def nb_ard_inducing_points(x, random_seed):
    """Inducing points for NB-ARD, and whether to train them."""
    n = x.shape[0]
    if n <= NB_ARD_INDUCING:
        return x.copy(), False
    rng = np.random.default_rng([9102, random_seed])
    idx = rng.choice(n, size=NB_ARD_INDUCING, replace=False)
    return x[idx].copy(), True


def fit_nb_ard(x, y, inducing, train_inducing):
    """Sparse variational GP, ARD squared-exponential kernel, NB likelihood."""
    model = gpflow.models.SVGP(
        kernel=ard_kernel(x),
        likelihood=waveome.likelihoods.NegativeBinomial(),
        inducing_variable=inducing,
        num_data=x.shape[0],
    )
    gpflow.utilities.set_trainable(model.inducing_variable, train_inducing)
    data = (
        tf.convert_to_tensor(x, dtype=tf.dtypes.double),
        tf.convert_to_tensor(np.reshape(y, (-1, 1)), dtype=tf.dtypes.double),
    )
    # Optimize hyperparameters
    try:
        gpflow.optimizers.Scipy().minimize(
            model.training_loss_closure(data),
            model.trainable_variables
        )
    except:
        pass
    return model


def lm_design(train_df, holdout_df):
    """The lasso / ARD / NB-ARD design: unit dummies, treat and time, and
    their pairwise interactions except unit x unit, standardized on the
    training rows. Returns the training and holdout matrices and the column
    names. (Built once per cell and passed to the fits: the unit x unit
    interactions are formed before they are dropped, which is most of the
    cost at 500 units.)"""
    ohe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    pf = PolynomialFeatures(include_bias=False, interaction_only=True)
    ss = StandardScaler()

    def dummies(df, fit):
        ids = df[["id"]].astype(str)
        return pd.DataFrame(
            ohe.fit_transform(ids) if fit else ohe.transform(ids),
            columns=ohe.get_feature_names_out()
        ).assign(treat=df["treat"].values, time=df["time"].values)

    x_train = ss.fit_transform(pf.fit_transform(dummies(train_df, True)))
    x_holdout = ss.transform(pf.transform(dummies(holdout_df, False)))
    # Get rid of id x id interactions
    col_flags = np.array([x.count("id_") < 2 for x in pf.get_feature_names_out()])
    return x_train[:, col_flags], x_holdout[:, col_flags], pf.get_feature_names_out()[col_flags]


def design_terms(names):
    """Design columns to terms: unit dummies (id_3.0, or id_3 for integer
    ids) become id, products use *."""
    return [re.sub(" ", "*", y) for y in set(re.sub(r"_\d+(?:\.0)?", "", x) for x in names)]


def fit_lasso(o, train_df, holdout_df, train_dict, holdout_dict, design=None):
    """Lasso (LassoCV) of log(y + 1) for outcome `o` on the lm_design
    columns; features are the terms with |coefficient| > 0.01.

    Scored on the count scale like the NB methods: the model is a Normal of
    log(y + 1) with the lasso's prediction as mean and, as SD, the root of
    its cross-validated MSE at the chosen penalty, and the KL uses each
    count's probability under it (calc_kl_log_normal); the MSE uses its mean
    count. (The KL once used a density of log(y + 1), with the SD of the
    residuals being scored; the training residual SD collapses when, as in
    small cells, the lasso has about as many columns as rows.)

    Returns the features, train/holdout KL and MSE, and a status: "ok",
    "no_fit" (LassoCV failed) or "nonfinite" (non-finite predictions); a
    failed fit makes no calls and is scored with the training mean and SD
    of log(y + 1).
    """
    x_train, x_holdout, names = design if design is not None else lm_design(train_df, holdout_df)
    z = np.log(train_df[o].to_numpy(dtype=float) + 1)
    try:
        lcv = LassoCV().fit(x_train, z)
    except Exception:
        lcv = None
    x = {"train": x_train, "holdout": x_holdout}

    def mu_sd(part, df):
        # Its cross-validated error at the chosen penalty, out of sample
        i = np.flatnonzero(np.isclose(lcv.alphas_, lcv.alpha_))[0]
        sd = np.sqrt(lcv.mse_path_[i].mean())
        return lcv.predict(x[part]), np.full(len(df), sd)

    scores, ok = _score_log_normal(
        o, [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)],
        None if lcv is None else mu_sd, z)
    status = "no_fit" if lcv is None else ("ok" if ok else "nonfinite")
    features = design_terms(names[np.abs(lcv.coef_) > 0.01]) if status == "ok" else []
    return {"features": ",".join(features), "status": status, **scores}


def fit_ard(o, train_df, holdout_df, train_dict, holdout_dict, design=None):
    """Exact GP regression of log(y + 1) for outcome `o` with an ARD squared
    exponential kernel on the lm_design columns; features are the terms
    whose lengthscale is in (0.01, 6) and moved from its start (ard_selected;
    ard_kernel bounds the lengthscales below).

    Scored on the count scale like the NB methods: the KL uses each count's
    probability under the GP's predictive Normal of log(y + 1) (mean and
    variance from predict_y, calc_kl_log_normal), and the MSE uses its mean
    count. (The KL once used the predictive density of log(y + 1), and the
    MSE exp of the predictive mean, the median of y + 1.)

    Returns the features, train/holdout KL and MSE, and a status: "ok" or
    "nonfinite" (non-finite predictions, e.g. a negative predictive variance
    from a near-singular fit): no calls, and scored with the training mean
    and SD of log(y + 1).
    """
    x_train, x_holdout, names = design if design is not None else lm_design(train_df, holdout_df)
    z = np.log(train_df[o].to_numpy(dtype=float) + 1)
    kernel = ard_kernel(x_train)
    gp = gpflow.models.GPR(
        data=(
            tf.convert_to_tensor(x_train, dtype=tf.dtypes.double),
            tf.convert_to_tensor(z.reshape(-1, 1), dtype=tf.dtypes.double)
        ),
        kernel=kernel,
    )
    try:
        gpflow.optimizers.Scipy().minimize(gp.training_loss, gp.trainable_variables)
    except Exception:
        pass  # as before: keep the hyperparameters reached
    ls = gp.kernel.lengthscales.numpy()
    x = {"train": x_train, "holdout": x_holdout}

    def mu_sd(part, df):
        m, v = gp.predict_y(x[part])
        # A negative predictive variance (a near-singular fit) gives NaN
        with np.errstate(invalid="ignore"):
            return m.numpy().ravel(), np.sqrt(v.numpy().ravel())

    scores, ok = _score_log_normal(
        o, [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)], mu_sd, z)
    # A fit with non-finite predictions makes no calls
    features = design_terms(names[ard_selected(ls, x_train)]) if ok else []
    return {"features": ",".join(features), "status": "ok" if ok else "nonfinite", **scores}


def fit_nb_ard_baseline(o, train_df, holdout_df, train_dict, holdout_dict, design=None,
                        random_seed=0):
    """NB-ARD for outcome `o` (fit_nb_ard: sparse variational GP, ARD kernel
    on the lm_design columns, NB likelihood; inducing points from
    nb_ard_inducing_points with the cell's seed); features are the terms
    whose lengthscale is in (0.01, 6) and moved from its start (ard_selected;
    ard_kernel bounds the lengthscales below).

    Scored by score_nb_gp, as waveome is: the KL from the model's predictive
    count pmf, the MSE from its mean count (nb_gp_mean_count). (The MSE once
    used exp of predict_y's mean, an exponentiated count.)

    Returns the features, train/holdout KL and MSE, and a status: "ok" or
    "nonfinite" (non-finite predictions, as in ~1 in 5 small cells: no
    calls, and scored as the training mean count).
    """
    x_train, x_holdout, names = design if design is not None else lm_design(train_df, holdout_df)
    inducing, train_inducing = nb_ard_inducing_points(x_train, random_seed)
    model = fit_nb_ard(x_train, train_df[o].values, inducing, train_inducing)
    ls = model.kernel.lengthscales.numpy()
    scores, ok = score_nb_gp(
        model, o, [("train", x_train, train_df, train_dict), ("holdout", x_holdout, holdout_df, holdout_dict)],
        train_df[o].mean())
    # A fit with non-finite predictions makes no calls
    features = design_terms(names[ard_selected(ls, x_train)]) if ok else []
    return {"features": ",".join(features), "status": "ok" if ok else "nonfinite", **scores}

SCORE_KEYS = ["train_kl", "holdout_kl", "train_mse", "holdout_mse"]


def run_baseline(fit, *args):
    """fit(*args), or, if it raises, a failed row: status "error:<type>", no
    calls, NaN scores. One baseline's error must not lose a cell after the
    hours of waveome's fit and permutation before it."""
    try:
        return fit(*args)
    except Exception as exc:  # noqa: BLE001 - recorded in the row
        print(f"{fit.__name__} {args[0]}: {type(exc).__name__}: {exc}")
        return {"features": "", "status": f"error:{type(exc).__name__}",
                **{k: np.nan for k in SCORE_KEYS}}


def score_waveome(model, o, train_df, holdout_df, train_dict, holdout_dict, input_names):
    """waveome's KL and MSE for outcome `o` (score_nb_gp) and a status: "ok",
    "nonfinite" (non-finite predictions; scored as the training mean count),
    or "error:<type>" (scoring raised; NaN scores)."""
    try:
        scores, ok = score_nb_gp(
            model, o, [("train", train_df[input_names], train_df, train_dict),
                       ("holdout", holdout_df[input_names], holdout_df, holdout_dict)],
            train_df[o].mean())
        return {**scores, "status": "ok" if ok else "nonfinite"}
    except Exception as exc:  # noqa: BLE001 - recorded in the row
        print(f"waveome scoring {o}: {type(exc).__name__}: {exc}")
        return {**{k: np.nan for k in SCORE_KEYS}, "status": f"error:{type(exc).__name__}"}


# Wrap everything in a large function
@ignore_warnings(category=ConvergenceWarning)
class StageResources:
    """Wall time, CPU time and peak memory of each stage of a cell (R1.M7).

    Covers this process and all its descendants -- the Ray and joblib workers
    that do the fitting -- by sampling them every `interval` seconds on a
    background thread. CPU time is user + system, summed over processes; a
    worker that exits is counted up to its last sample, so stages made of
    many very short-lived workers (the smallest cells) read slightly low.
    Peak memory is RSS summed over processes, as sacct's MaxRSS is, so pages
    the workers share (TensorFlow's libraries) are counted once per worker.
    """

    def __init__(self, interval=1.0):
        self.interval = interval
        self.rows = []
        self._root = psutil.Process()
        self._cpu = {}  # (pid, create_time) -> last seen CPU seconds
        self._lock = threading.Lock()
        self._peak = 0
        self._sample()
        self._stage_cpu = self._total_cpu()
        self._stage_wall = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample(self):
        try:
            procs = [self._root] + self._root.children(recursive=True)
        except psutil.Error:
            procs = [self._root]
        rss = 0
        with self._lock:
            for proc in procs:
                try:
                    with proc.oneshot():
                        t = proc.cpu_times()
                        self._cpu[(proc.pid, proc.create_time())] = t.user + t.system
                        rss += proc.memory_info().rss
                except psutil.Error:
                    pass  # exited between listing and reading
            self._peak = max(self._peak, rss)

    def _total_cpu(self):
        with self._lock:
            return sum(self._cpu.values())

    def _run(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def lap(self, stage):
        """Close the current stage under `stage`, and start the next."""
        self._sample()
        now, cpu = time.time(), self._total_cpu()
        with self._lock:
            peak, self._peak = self._peak, 0
        self.rows.append({
            "stage": stage,
            "wall_s": now - self._stage_wall,
            "cpu_s": cpu - self._stage_cpu,
            "peak_rss_gb": peak / 2**30,
        })
        self._stage_wall, self._stage_cpu = now, cpu

    def close(self):
        """Stop sampling; one row per stage."""
        self._stop.set()
        self._thread.join()
        return pd.DataFrame(self.rows)


def simulate_split(kern_out, rate, num_units, epsilon, alpha, random_seed):
    """One cell's data and its 80/20 train/holdout split, with the true
    likelihood parameters of each part. Deterministic in random_seed. All
    None if the data simulation fails."""
    sim_df, sim_dict = sim_data(
        kern_out=kern_out,
        random_seed=random_seed,
        num_units=num_units,
        rate=rate,
        eps=epsilon,
        alpha=alpha
    )
    if sim_df is None:
        return None, None, None, None, None

    # Then split into training and holdout
    train_idx = train_rows(len(sim_df), random_seed)
    train_df = sim_df.iloc[train_idx]
    holdout_df = sim_df.iloc[sim_df.index.difference(train_idx)]
    #print(f"{train_df.shape=}, {holdout_df.shape=}")

    train_dict = {}
    holdout_dict = {}
    for k, v in sim_dict.items():
        train_dict[k] = {}
        holdout_dict[k] = {}

        for k2, v2 in v.items():
            if k2 != "alpha":
                train_dict[k][k2] = v2[train_idx]
                holdout_dict[k][k2] = v2[holdout_df.index.to_numpy()]
            else:
                train_dict[k][k2] = v2
                holdout_dict[k][k2] = v2
    return sim_df, train_df, holdout_df, train_dict, holdout_dict


def fit_nb_glm(o, train_df, holdout_df, train_dict, holdout_dict):
    """Population-average NB GLM for outcome `o`: time, treat and their
    interaction, with standard errors clustered by unit.

    Treatment is assigned per unit, so per-unit effects would absorb it. The
    earlier formula had them (id, id x time, id x treat), its design had more
    columns than rank, no fit produced standard errors, and nothing was ever
    selected. Within-unit correlation is left to the clustered standard
    errors instead, with Wald tests on t / F with units - 1 degrees of
    freedom. (With few units, clustered tests still reject a null term more
    often than 5%: ~12-17% at 10 units and ~7% at 40, against 15-20% and
    ~8% with normal-theory tests.) A term that does not vary in the training
    data (every unit in one arm) is left out. The dispersion is chosen from
    0.5 and 1-10 by log-likelihood, terms with Wald p < 0.05 are selected,
    and the model is refit on them. The KL uses the chosen dispersion (1
    when nothing fits).

    Returns the selected terms, train/holdout KL and MSE, and a status: "ok",
    "no_fit" (no dispersion fit; training-mean prediction) or "wald_failed"
    (nothing selected; the full model's prediction).
    """
    terms = [t for t in ["time", "treat"] if train_df[t].nunique() > 1]
    if len(terms) == 2:
        terms.append("time:treat")

    def fit(rhs, a):
        return glm(
            formula=f"{o} ~ {rhs}",
            data=train_df,
            family=sm.genmod.families.NegativeBinomial(alpha=a)
        ).fit(cov_type="cluster", cov_kwds={"groups": train_df.id}, use_t=True)

    best, best_ll, best_alpha = None, -np.inf, None
    for a in np.r_[0.5, 1:11]:
        try:
            m = fit("+".join(terms) or "1", a)
        except Exception:
            continue
        if m.llf > best_ll:
            best, best_ll, best_alpha = m, m.llf, a

    status, features, final = "ok", [], best
    if best is None:
        status = "no_fit"
    elif terms:
        try:
            pvalue = best.wald_test_terms(scalar=True).table["pvalue"][terms]
        except Exception:
            pvalue = None
        # A NaN p-value (a term the data cannot inform) is a failed test too
        if pvalue is None or pvalue.isna().any():
            status = "wald_failed"
        else:
            selected = [t for t in terms if pvalue[t] < 0.05]
            features = [t.replace(":", "*") for t in selected]
            if selected != terms:
                try:
                    final = fit("+".join(selected) or "1", best_alpha)
                except Exception:
                    pass  # keep the full model

    def hat_of(df):
        if final is None:
            return np.repeat(train_df[o].mean(), repeats=df.shape[0])
        return final.predict(df)

    scores, ok = _score_nb(
        o, [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)], hat_of,
        FALLBACK_NB_ALPHA if best_alpha is None else best_alpha, train_df[o].mean())
    if not ok:
        status, features = "nonfinite", []
    return {"features": ",".join(features), "status": status, **scores}


def fit_nb_gam(o, train_df, holdout_df, train_dict, holdout_dict):
    """NB GAM for outcome `o`: an intercept per unit, a cubic B-spline in time
    (4 columns, unpenalized) and a treatment-specific linear time slope, with
    model-based standard errors.

    The earlier GAM (statsmodels GLMGam: unit effects, treat, a penalized
    12-column spline) could not separate treat from the unit effects, had no
    treatment-by-time term, and called time when any one spline column had
    p < 0.05. statsmodels has no test of a penalized smooth that accounts for
    the penalty, and with one joint test the penalized spline rarely called a
    real time trend (~4-42% at 40 units, against ~89% here). The unit
    intercepts absorb treat, so a treat main effect is not tested. Null
    terms are called in ~1% of datasets. Units whose training counts are all
    zero carry no information on time and are left out of the fit. They,
    and holdout units without training rows, are predicted the pooled
    training mean count: a zero in a unit's one or two training rows is weak
    evidence that its mean is 0 (predicting ~0 cost hundreds of nats of
    holdout KL when it was not), and the mean fitted intercept, over the
    units with a nonzero count, overshot by up to ~10^4 x (holdout KL ~2x
    the pooled mean's). Holdout times are clipped to the training range (the spline's
    knots). The dispersion is chosen from 0.5 and 1-10 by log-likelihood,
    the time spline and time:treat are tested jointly (Wald, p < 0.05), and
    the model is refit on the selected terms. The KL uses the chosen
    dispersion (1 when nothing fits).

    Returns the selected terms, train/holdout KL and MSE, and a status: "ok",
    "no_fit" (no dispersion fit; training-mean prediction) or "wald_failed"
    (nothing selected; the full model's prediction).
    """
    nonzero = train_df.groupby("id")[o].transform("max") > 0
    fit_df = train_df[nonzero].assign(uid=lambda x: x["id"].astype(str))
    spline = "bs(time, df=4)"
    terms = [spline] + (["time:treat"] if fit_df["treat"].nunique() > 1 else [])

    def fit(rhs, a):
        return glm(
            formula=f"{o} ~ 0 + C(uid) + {rhs}" if rhs else f"{o} ~ 0 + C(uid)",
            data=fit_df,
            family=sm.genmod.families.NegativeBinomial(alpha=a)
        ).fit()

    best, best_ll, best_alpha = None, -np.inf, None
    for a in np.r_[0.5, 1:11]:
        if fit_df.empty:
            break
        try:
            m = fit("+".join(terms), a)
        except Exception:
            continue
        if np.isfinite(m.llf) and m.llf > best_ll:
            best, best_ll, best_alpha = m, m.llf, a

    status, features, final = "ok", [], best
    if best is None:
        status = "no_fit"
    else:
        try:
            pvalue = best.wald_test_terms(scalar=True).table["pvalue"][terms]
        except Exception:
            pvalue = None
        # A NaN p-value (e.g. the spline when one unit has nonzero counts) is
        # a failed test too
        if pvalue is None or pvalue.isna().any():
            status = "wald_failed"
        else:
            selected = [t for t in terms if pvalue[t] < 0.05]
            features = ["time" if t == spline else t.replace(":", "*") for t in selected]
            if selected != terms:
                try:
                    final = fit("+".join(selected), best_alpha)
                except Exception:
                    pass  # keep the full model

    def predict(df):
        if final is None:
            return np.repeat(train_df[o].mean(), repeats=df.shape[0])
        # The linear predictor without the unit intercept (from a reference
        # unit), plus each unit's own intercept; a unit that was not in the
        # fit (no training rows, or all-zero training counts) gets the
        # pooled training mean count
        df = df.assign(
            uid=df["id"].astype(str),
            time=df["time"].clip(lower=fit_df["time"].min(), upper=fit_df["time"].max())
        )
        units = fit_df["uid"].unique()
        ref = units[0]
        intercept = pd.Series(
            np.log(np.asarray(final.predict(df.iloc[[0] * len(units)].assign(uid=units)))),
            index=units
        )
        in_fit = df["uid"].isin(units).to_numpy()
        eta = (np.log(np.asarray(final.predict(df.assign(uid=ref)))) - intercept[ref]
               + df["uid"].map(intercept).fillna(0.0).to_numpy())
        return np.where(in_fit, np.exp(eta), train_df[o].mean())

    scores, ok = _score_nb(
        o, [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)], predict,
        FALLBACK_NB_ALPHA if best_alpha is None else best_alpha, train_df[o].mean())
    if not ok:
        status, features = "nonfinite", []
    return {"features": ",".join(features), "status": status, **scores}


def run_simulation(
    input_df=None,
    kern_out=None,
    rate=50,
    num_units=10,
    epsilon=0,
    alpha=1,
    random_seed=0,
    num_jobs=-1,
    perm_checkpoint=None,
    search_checkpoint=None
):

    np.random.seed(random_seed)
    
    # Create output dataframe
    output_df = input_df.copy()
    output_df["features"] = ""
    # Each fit's status ("ok", or how it failed: "no_fit", "wald_failed",
    # "nonfinite", "error:<type>"), for sim_aggregate.py's fit_failures.csv
    output_df["fit_status"] = None
    output_df["train_all_zero"] = False
    output_df[["train_kl", "holdout_kl", "train_mse", "holdout_mse"]] = np.nan

    # Output names
    input_names = ["id", "treat", "time"]
    output_names = ["y1", "y2", "y3", "y4"]

    # First simulate some data
    print("Simulating data")
    sim_df, train_df, holdout_df, train_dict, holdout_dict = simulate_split(
        kern_out, rate, num_units, epsilon, alpha, random_seed
    )

    # End iteration if simulated data fails
    if sim_df is None:
        print("Simulating data failed!")
        return pd.DataFrame(), None, None

    # An outcome whose training counts are all zero holds no information for
    # any method; its scores are left out of sim_aggregate.py's summaries
    for o in output_names:
        output_df.loc[output_df["output"] == o, "train_all_zero"] = bool((train_df[o] == 0).all())

    # Get the full list of IDs

    # Track timing for each model
    start_time = time.time()
    resources = StageResources()

    ###########################
    # Perform GP penalization #
    ###########################
    print("GP penalization")
    gps_sim_pen = GPSearch(
        X=train_df[input_names],
        Y=train_df[output_names],
        unit_col="id",
        categorical_vars=["treat"],
        outcome_likelihood="negativebinomial",
        Y_transform=None
    )
    # Unpruned, so every outcome keeps the same candidate components and each
    # gets a permutation statistic; hits come from those, not from pruning.
    gps_sim_pen.penalized_optimization(
        random_seed=random_seed, num_jobs=num_jobs, prune_components=False
    )

    # Components fitted (the candidate set, not a selection): the penalized
    # hits are the permutation_draws below, scored after pooling replicates
    gpp_feats = retrieve_features_in_models(gps_sim_pen)
    for k, v in gpp_feats.items():
        output_df.loc[
            (output_df["model"] == "waveome_penalized") & (output_df["output"] == k),
            "features"
        ] = ",".join(v) if isinstance(v, list) else v
    
    # KL-divergence and MSE for both training and holdout set. A failed fit
    # keeps its candidate components: its calls come from the permutation
    # tests, which handle failed refits themselves.
    for o in output_names:
        pen_out = score_waveome(gps_sim_pen.models[o], o, train_df, holdout_df,
                                train_dict, holdout_dict, input_names)
        if pen_out["status"] != "ok":
            print(f"GP penalized {o}: {pen_out['status']}")
        output_df.loc[
            (output_df["model"] == "waveome_penalized") & (output_df["output"] == o),
            SCORE_KEYS + ["fit_status"]
        ] = [pen_out[k] for k in SCORE_KEYS + ["status"]]

    end_time = time.time()
    print(f"GP Penalized time: {end_time - start_time}")
    start_time = end_time
    resources.lap("penalized")

    # Permutation null for the penalized fit, as on iHMP. id is an adjuster:
    # relabelling units leaves its component unchanged, so it is not tested.
    # Only the raw draws (draw == -1 is the observed statistic) are kept:
    # p-values and BH are computed later over all replicates of a setting
    # pooled, not within these four outcomes.
    gps_sim_pen.permutation_significance(
        covariates=["treat", "time"],
        q_target=0.10,
        random_seed=9102,
        num_processes=num_jobs,
        checkpoint_path=perm_checkpoint,
    )
    perm_draws = gps_sim_pen.permutation_draws

    end_time = time.time()
    print(f"GP Penalized permutation time: {end_time - start_time}")
    start_time = end_time
    resources.lap("permutation")

    ##########################
    # Then perform GP search #
    ##########################
    print("GP search")
    gps_sim_search = GPSearch(
        X=train_df[input_names],
        Y=train_df[output_names],
        unit_col="id",
        categorical_vars=["treat"],
        outcome_likelihood="negativebinomial",
        Y_transform=None
    )
    gps_sim_search.run_search(
        random_seed=random_seed, num_jobs=num_jobs,
        checkpoint_dir=search_checkpoint
    )

    # Which features were chosen?
    gps_feats = retrieve_features_in_models(gps_sim_search)
    for k, v in gps_feats.items():
        output_df.loc[
            (output_df["model"] == "waveome_search") & (output_df["output"] == k),
            "features"
        ] = ",".join(v) if isinstance(v, list) else v

    # KL-divergence and MSE for both training and holdout set. A failed fit
    # makes no calls.
    for o in output_names:
        search_out = score_waveome(gps_sim_search.models[o], o, train_df, holdout_df,
                                   train_dict, holdout_dict, input_names)
        if search_out["status"] != "ok":
            print(f"GP search {o}: {search_out['status']}")
            search_out["features"] = ""
        else:
            search_out["features"] = output_df.loc[
                (output_df["model"] == "waveome_search") & (output_df["output"] == o),
                "features"].iloc[0]
        output_df.loc[
            (output_df["model"] == "waveome_search") & (output_df["output"] == o),
            ["features"] + SCORE_KEYS + ["fit_status"]
        ] = [search_out[k] for k in ["features"] + SCORE_KEYS + ["status"]]

    end_time = time.time()
    print(f"GP search time: {end_time - start_time}")
    start_time = end_time
    resources.lap("search")

    ###############################
    # Then perform mixed modeling #
    ###############################
    print("Mixed LM")
    for o in output_names:
        mm_out = run_baseline(fit_mixed, o, train_df, holdout_df, train_dict, holdout_dict)
        if mm_out["status"] != "ok":
            print(f"Mixed LM {o}: {mm_out['status']}")
        output_df.loc[
            (output_df["model"] == "mixed_lm") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "fit_status"]
        ] = [mm_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "status"]]

    end_time = time.time()
    print(f"Mixed LM time: {end_time - start_time}")
    start_time = end_time
    resources.lap("mixed_lm")

    #######################
    # Then perform NB GLM #
    #######################
    print("NB GLM")
    for o in output_names:
        glm_out = run_baseline(fit_nb_glm, o, train_df, holdout_df, train_dict, holdout_dict)
        if glm_out["status"] != "ok":
            print(f"NB GLM {o}: {glm_out['status']}")
        output_df.loc[
            (output_df["model"] == "glm") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "fit_status"]
        ] = [glm_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "status"]]

    end_time = time.time()
    print(f"NB-GLM time: {end_time - start_time}")
    start_time = end_time
    resources.lap("nb_glm")

    ####################
    # Then perform GAM #
    ####################
    print("GAM")
    for o in output_names:
        gam_out = run_baseline(fit_nb_gam, o, train_df, holdout_df, train_dict, holdout_dict)
        if gam_out["status"] != "ok":
            print(f"NB GAM {o}: {gam_out['status']}")
        output_df.loc[
            (output_df["model"] == "gam") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "fit_status"]
        ] = [gam_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "status"]]

    end_time = time.time()
    print(f"GAM time: {end_time - start_time}")
    start_time = end_time
    resources.lap("gam")

    ######################
    # Then perform LASSO #
    ######################
    print("LASSO")
    # The design matrix lasso, ARD and NB-ARD share (if it fails, each fit
    # tries again and records the error)
    try:
        design = lm_design(train_df, holdout_df)
    except Exception as exc:  # noqa: BLE001
        print(f"lm_design: {type(exc).__name__}: {exc}")
        design = None
    for o in output_names:
        lasso_out = run_baseline(fit_lasso, o, train_df, holdout_df, train_dict, holdout_dict, design)
        if lasso_out["status"] != "ok":
            print(f"LASSO {o}: {lasso_out['status']}")
        output_df.loc[
            (output_df["model"] == "lasso") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "fit_status"]
        ] = [lasso_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "status"]]

    end_time = time.time()
    print(f"LASSO time: {end_time - start_time}")
    start_time = end_time
    resources.lap("lasso")

    #######################
    # Then perform GP-ARD #
    #######################
    print("GP-ARD")
    for o in output_names:
        ard_out = run_baseline(fit_ard, o, train_df, holdout_df, train_dict, holdout_dict, design)
        if ard_out["status"] != "ok":
            print(f"GP-ARD {o}: {ard_out['status']}")
        output_df.loc[
            (output_df["model"] == "ard") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "fit_status"]
        ] = [ard_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "status"]]

    end_time = time.time()
    print(f"ARD time: {end_time - start_time}")
    start_time = end_time
    resources.lap("ard")

    ##########################
    # Then perform GP-ARD-NB #
    ##########################
    print("NB-ARD")
    for o in output_names:
        nb_ard_out = run_baseline(fit_nb_ard_baseline, o, train_df, holdout_df, train_dict, holdout_dict,
                                         design, random_seed)
        output_df.loc[
            (output_df["model"] == "nb_ard") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "fit_status"]
        ] = [nb_ard_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse", "status"]]

    end_time = time.time()
    print(f"NB-ARD time: {end_time - start_time}")
    start_time = end_time
    resources.lap("nb_ard")

    resources = resources.close()
    resources["n_train"] = len(train_df)
    return output_df, perm_draws, resources

def make_grid(run_id):
    """Cross-join of simulation settings; 32 contiguous rows per setting."""
    rate_list = [2, 4, 8, 16]
    units_list = [10, 50, 100, 500]
    # Latent noise sd (eps) and NB overdispersion (alpha), chosen so each knob
    # alone takes the signal share (R^2 of log(y+1) on the true latent signal)
    # from ~40% to ~10-20%, and the hardest setting is ~4%. sim_snr_table.py
    # computes the table. The earlier eps=10 and alpha=100 left <1% signal,
    # and eps=10 overflowed int64 counts.
    epsilon_list = [0, 1, 2]
    alpha_list = [0.5, 2, 10]
    model_list = [
        "waveome_penalized", "waveome_search",
        "mixed_lm", "glm",
        "gam", "lasso",
        "ard", "nb_ard"
    ]
    output_list = ["y1", "y2", "y3", "y4"]

    # Cross-join to get all possible combinations
    sim_output = pd.DataFrame(
        np.concatenate(
            [
                x.flatten()[:, None]
                for x in np.meshgrid(
                    rate_list,
                    units_list,
                    epsilon_list,
                    alpha_list,
                    run_id,
                    model_list,
                    output_list
                )
            ]
            , axis=1
        ),
        columns=[
            "rate", "units", 
            "epsilon", "alpha", "run_id", 
            "model", "output"
        ],
    )
    return sim_output.astype({
        "rate": float,
        "units": int,
        "epsilon": float,
        "alpha": float,
        "run_id": int,
        "model": str,
        "output": str
    })


# Cells expecting at least this many observations (units * rate) are "large":
# units=100 at rate 16, and every units=500 setting.
LARGE_CELL_OBS = 1000


def list_cells(num_replicates, size="all"):
    """Every (run_id, rate, units, epsilon, alpha) cell, largest first.

    Cells are ordered by expected observation count (units * rate),
    descending, so the slowest cells start first and do not become a long
    tail, and each task's chunk holds cells of similar cost. `size` keeps
    only the "small" or "large" cells (split at LARGE_CELL_OBS) so the two
    groups can be submitted with different resources.
    """
    settings = list(
        make_grid([0])
        .drop_duplicates(["rate", "units", "epsilon", "alpha"])
        [["rate", "units", "epsilon", "alpha"]]
        .itertuples(index=False)
    )
    cells = [
        (run_id, *setting)
        for run_id in range(num_replicates)
        for setting in settings
    ]
    if size == "small":
        cells = [c for c in cells if c[1] * c[2] < LARGE_CELL_OBS]
    elif size == "large":
        cells = [c for c in cells if c[1] * c[2] >= LARGE_CELL_OBS]
    # Stable sort: ties keep run_id-major order
    return sorted(cells, key=lambda c: -c[1] * c[2])


def _tree_sha256(root, rel_paths):
    """One hash over the given files under `root` (None if any is missing)."""
    h = hashlib.sha256()
    for rel in rel_paths:
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            return None
        h.update(rel.encode())
        with open(path, "rb") as handle:
            h.update(handle.read())
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def provenance():
    """The code and environment this process computes cells with.

    Stored with every cell, so each result can be traced to the exact code
    that produced it. The library is hashed both as installed and as it
    stands in this checkout: they differ when the checkout was updated
    without reinstalling (see sim_waveome_hpc_script.sh), and then the cells
    are not running the checkout's code.
    """
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        try:
            return subprocess.run(
                ["git", "-C", here, *args], capture_output=True, text=True,
                timeout=60, check=True
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    installed = os.path.dirname(os.path.abspath(waveome.__file__))
    rel_paths = sorted(
        os.path.relpath(path, installed)
        for path in glob.glob(os.path.join(installed, "**", "*.py"), recursive=True)
    )
    installed_sha = _tree_sha256(installed, rel_paths)
    checkout_sha = _tree_sha256(os.path.join(here, "..", "..", "waveome"), rel_paths)
    if installed_sha != checkout_sha:
        print(f"WARNING: the installed waveome ({installed}) differs from this "
              "checkout's; reinstall it (see sim_waveome_hpc_script.sh)")

    cpu_model = platform.processor()
    try:
        with open("/proc/cpuinfo") as handle:
            cpu_model = next(
                line.split(":", 1)[1].strip()
                for line in handle if line.startswith("model name")
            )
    except (OSError, StopIteration):
        pass

    versions = {}
    for name in ["waveome", "numpy", "scipy", "pandas", "statsmodels",
                 "scikit-learn", "tensorflow", "tensorflow-probability",
                 "gpflow", "ray", "psutil"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": None if dirty is None else bool(dirty),
        "waveome_path": installed,
        "waveome_sha256": installed_sha,
        "checkout_waveome_sha256": checkout_sha,
        "python": platform.python_version(),
        "packages": versions,
        "host": socket.gethostname(),
        "cpu_model": cpu_model,
    }


def run_cell(rate, units, epsilon, alpha, run_id, out_dir, num_jobs):
    """Run one setting and replicate, writing its own pickle.

    A cell whose pickle already exists is skipped, so a killed or timed-out
    job resumes where it stopped. The pickle is written to a temporary name
    and renamed, so an interrupted write never leaves a partial file that
    would later be skipped.
    """
    out_path = os.path.join(
        out_dir,
        f"cell_rate{rate:g}_units{units}_eps{epsilon:g}_alpha{alpha:g}_run{run_id}.pickle"
    )
    if os.path.exists(out_path):
        print(f"Skipping {out_path}: already done")
        return

    sim_output = make_grid([run_id])
    input_df = sim_output[
        (sim_output.rate == rate)
        & (sim_output.units == units)
        & (sim_output.epsilon == epsilon)
        & (sim_output.alpha == alpha)
    ]
    if input_df.shape[0] != 32:
        raise ValueError(
            f"(rate, units, epsilon, alpha) = ({rate}, {units}, {epsilon}, "
            f"{alpha}) is not a grid setting"
        )

    # Permutation draws are checkpointed as they land, so a cell killed
    # mid-permutation resumes them (the fits before it are deterministic)
    perm_checkpoint = out_path + ".perm.csv"
    # Likewise each outcome's search result, so a requeue loses at most the
    # outcomes still being searched
    search_checkpoint = out_path + ".search"

    # Up front, so a stale install stops the cell before hours of compute:
    # an older library would run older code (and could fail after them)
    prov = provenance()
    if prov["waveome_sha256"] != prov["checkout_waveome_sha256"]:
        raise RuntimeError(
            f"the installed waveome ({prov['waveome_path']}) differs from this "
            "checkout's; reinstall it (see sim_waveome_hpc_script.sh)")

    start_time = time.time()
    metrics, perm_draws, resources = run_simulation(
        input_df=input_df,
        kern_out=kern_out,
        rate=rate,
        num_units=units,
        epsilon=epsilon,
        alpha=alpha,
        random_seed=run_id,
        num_jobs=num_jobs,
        perm_checkpoint=perm_checkpoint,
        search_checkpoint=search_checkpoint
    )
    print("----%.2f seconds----"%(time.time() - start_time))

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as handle:
        pickle.dump(
            {
                "metrics": metrics,
                "permutation_draws": perm_draws,
                "resources": resources,
                "provenance": {
                    **prov,
                    "num_jobs": num_jobs,
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                },
            },
            handle, protocol=pickle.HIGHEST_PROTOCOL
        )
    os.replace(tmp_path, out_path)
    if os.path.exists(perm_checkpoint):
        os.remove(perm_checkpoint)
    shutil.rmtree(search_checkpoint, ignore_errors=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Single-output waveome simulation sweep. Each process runs "
        "its cells one after another; parallelism comes from running several "
        "processes (a SLURM array, or e.g. xargs -P locally). Pass an array "
        "task id to run that task's chunk of cells, or --single with one "
        "setting to run a single cell."
    )
    ap.add_argument("task_id", type=int, nargs="?",
                    help="1-based task id; runs cells "
                    "[(task_id-1)*cells_per_task, task_id*cells_per_task)")
    ap.add_argument("--cells-per-task", type=int, default=12)
    # 50 replicates per setting; rerunning with 75 adds replicates 50-74 and
    # skips the finished cells (each replicate's data come from its run_id)
    ap.add_argument("--num-replicates", type=int, default=50)
    ap.add_argument("--size", choices=["all", "small", "large"], default="all",
                    help=f"only cells with units * rate below (small) or at "
                    f"least (large) {LARGE_CELL_OBS}")
    ap.add_argument("--count-tasks", action="store_true",
                    help="print the number of array tasks needed and exit")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--rate", type=float, default=2)
    ap.add_argument("--units", type=int, default=10)
    ap.add_argument("--epsilon", type=float, default=0)
    ap.add_argument("--alpha", type=float, default=1)
    ap.add_argument("--run-id", type=int, default=0)
    ap.add_argument("--num-jobs", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)),
                    help="CPUs for each GPSearch fit's Ray cluster "
                    "(default: $SLURM_CPUS_PER_TASK, else 4, one per outcome)")
    ap.add_argument("--out-dir", default="./sim_waveome_output/cells")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.count_tasks:
        n_cells = len(list_cells(args.num_replicates, args.size))
        print(-(-n_cells // args.cells_per_task))
    elif args.single:
        run_cell(
            args.rate, args.units, args.epsilon, args.alpha, args.run_id,
            args.out_dir, args.num_jobs
        )
    elif args.task_id is not None:
        cells = list_cells(args.num_replicates, args.size)
        lo = (args.task_id - 1) * args.cells_per_task
        hi = min(args.task_id * args.cells_per_task, len(cells))
        if lo >= len(cells):
            ap.error(f"task {args.task_id} is past the last of {len(cells)} cells")
        print(f"Task {args.task_id}: cells {lo}-{hi - 1} of {len(cells)}")
        for run_id, rate, units, epsilon, alpha in cells[lo:hi]:
            run_cell(rate, units, epsilon, alpha, run_id, args.out_dir, args.num_jobs)
    else:
        ap.error("pass a task_id, or --single")
