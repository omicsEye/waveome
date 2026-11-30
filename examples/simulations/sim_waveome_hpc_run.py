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
from statsmodels.tools.sm_exceptions import ConvergenceWarning, MissingDataError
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

def mean_squared_error(y_true, y_pred, y_int=None):
    # Fill in missing predictions with training mean
    y_pred[np.isnan(y_pred)] = y_int
    return np.mean((y_true - y_pred) ** 2)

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

    # Now get significant fixed effects from best model
    wt = b_mod.wald_test_terms(scalar=True)
    fe_vals = wt.table.query("pvalue < 0.05").index.tolist()
    fe_vals = [x for x in fe_vals if "Intercept" not in x]

    # Refit on the selected fixed effects, with the chosen model's random
    # effects (by ML, as the candidates were fit)
    re_form = "1" + "".join("+" + x.replace("id*", "") for x in re_vals if x != "id")
    fe_form = f"{b_mod.model.endog_names} ~ {'+'.join(fe_vals) or '1'}"

    try:
        if isinstance(b_mod, sm.genmod.generalized_linear_model.GLMResultsWrapper):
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
            ).fit(reml=False)
    except:
        b_mod_out = b_mod

    return b_mod_out, ([x.replace(":", "*") for x in fe_vals] + re_vals)


def get_mixed_preds(mod, x_input):
    """Predictions on the model's (log) scale: the fixed effects plus, for a
    mixed model, each unit's predicted random effects times their regressors
    (1 for the random intercept, which statsmodels names after the grouping
    column, "id"; the covariate for a random slope). A unit the fit did not
    see gets random effects of 0. (This once multiplied the random intercept
    by the unit's id number.)"""
    preds = np.asarray(mod.predict(x_input), dtype=float)
    if hasattr(mod, "random_effects"):
        re = pd.DataFrame(mod.random_effects).T
        for name in re.columns:
            b = x_input["id"].map(re[name]).fillna(0.0).to_numpy(dtype=float)
            z = x_input[name].to_numpy(dtype=float) if name in ("time", "treat") else 1.0
            preds = preds + b * z
    return preds


def mixed_pred_sd(mod, x_input):
    """Predictive SD on the model's (log) scale for get_mixed_preds: the
    residual SD, plus, for a unit the fit did not see (whose random effects
    are unknown, not 0), the random effects' variance at its covariates."""
    var = np.full(len(x_input), float(mod.scale))
    if hasattr(mod, "random_effects"):
        cov = mod.cov_re
        z = np.column_stack([
            x_input[name].to_numpy(dtype=float) if name in ("time", "treat")
            else np.ones(len(x_input)) for name in cov.index])
        unseen = ~x_input["id"].isin(list(mod.random_effects)).to_numpy()
        var = var + unseen * np.einsum("ij,jk,ik->i", z, cov.to_numpy(), z)
    return np.sqrt(var)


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

    Returns the features, train/holdout KL and MSE, and a status: "ok" or
    "no_fit" (no model; the training mean and SD of log(y + 1)).
    """
    def log_scale(df):
        return df.assign(**{o: np.log(df[o] + 1)}).astype({"id": str})

    lm_train_df = log_scale(train_df)
    try:
        best, feats = return_linear_terms(**fit_mixed_models(lm_train_df, out_var=o), df=lm_train_df)
    except Exception:
        best, feats = None, []

    out = {"features": ",".join(feats), "status": "ok" if best is not None else "no_fit"}
    for part, df, true in [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)]:
        lm_df = log_scale(df)
        if best is None:
            mu = np.full(len(df), lm_train_df[o].mean())
            sd = np.full(len(df), lm_train_df[o].std())
        else:
            mu, sd = get_mixed_preds(best, lm_df), mixed_pred_sd(best, lm_df)
        y = df[o].to_numpy(dtype=float)
        out[f"{part}_kl"] = calc_kl_log_normal(true[o]["n"], true[o]["p"], y, mu, sd)
        out[f"{part}_mse"] = float(np.mean((y - log_normal_count_mean(mu, sd)) ** 2))
    return out


def calc_kl_all(n, p, x, y, est_m, m_type, log_y=False, y_pred = None, y_std = None,
                alpha=1.0):
    from scipy.special import kl_div
    from scipy.stats import nbinom, norm

    # Get prob of observations under true distribution
    p_x = true_pmf(n, p, y)

    # Transform outcome if on log scale
    if log_y:
        y_trans = np.log(y + 1)
    else:
        y_trans = y

    if m_type == "gp":
        q_x = np.exp(est_m.predict_log_density(
            (
                tf.convert_to_tensor(x),
                tf.convert_to_tensor(y_trans.values[:, None])
            )
        ))
        q_x[np.isnan(q_x)] = 0
        q_x[np.isinf(q_x)] = 1
    elif m_type == "mixed":
        if y_pred is None:
            mus = get_mixed_preds(est_m, x)
            if hasattr(est_m.model, "get_scale"):
                scale = np.sqrt(est_m.model.get_scale(
                    fe_params=est_m.fe_params,
                    cov_re=est_m.cov_re,
                    vcomp=est_m.vcomp
                ))
            else:
                scale = np.sqrt(est_m.model.scale)
        else:
            mus = y_pred
            scale = y_std
        scale += 1e-6
        q_x = norm.pdf(x=y_trans, loc=mus, scale=scale)

    elif m_type == "glm":
        if y_pred is None:
            nb_preds = est_m.predict(x)
        else:
            nb_preds = y_pred

        # alpha is the NB dispersion. (This once read est_m.k_constant, which
        # is statsmodels' count of constant columns, so it was always 1.)
        nb_sig2 = nb_preds + alpha * nb_preds ** 2 +  1e-6
        nb_p = nb_preds / nb_sig2 + 1e-6
        nb_n = nb_preds ** 2 / (nb_sig2 - nb_preds) + 1e-6
        q_x = nbinom(n=nb_n, p=nb_p).pmf(y_trans)
    elif m_type == "gam":
        # gam_preds = est_m.predict(
        #     exog = x[["id", "treat"]],
        #     exog_smooth = x["time"]
        # )
        gam_preds = y_pred
        nb_sig2 = gam_preds + alpha * gam_preds ** 2 + 1e-6
        nb_p = gam_preds / nb_sig2 + 1e-6
        nb_n = gam_preds ** 2 / (nb_sig2 - gam_preds) + 1e-6
        q_x = nbinom(n=nb_n, p=nb_p).pmf(y_trans)
    elif m_type == "lasso":
        # mus = est_m.predict(x)
        mus = y_pred
        scale = np.std(
            y_trans - mus
        ) + 1e-6
        q_x = norm.pdf(x=y_trans, loc=mus, scale=scale)
    else:
        ValueError("Unknown m_type requested.")

    # Truncate probabilities (p_x already is, in true_pmf)
    q_x[q_x <= 0] = 0.001
    q_x[q_x >= 1] = 0.999
    # q_x[np.isnan(q_x)] = np.nanmax(q_x)

    # return np.sum(kl_div(p_x, q_x))
    return np.mean(np.log(p_x / q_x))


def true_pmf(n, p, y):
    """Probability of each count under the true NB, floored as the KL always
    has (an underflow to 0 counts as 0.001), so every method's KL in a cell
    shares the same true-model term."""
    from scipy.stats import nbinom
    p_x = np.asarray(nbinom(n=n, p=p).pmf(y), dtype=float)
    p_x[p_x <= 0] = 0.001
    p_x[p_x >= 1] = 0.999
    return p_x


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
    """KL (mean log p_true / q over the observations) of a Gaussian model of
    log(y + 1) with mean mu and sd, on the count scale like the NB models: q
    is the probability of each observed count (log_count_prob). calc_kl_all's
    Gaussian branches used a density of log(y + 1) as q, which is on another
    scale from the true count pmf and put these methods ~0.3-1.5 nats per
    observation ahead of the NB methods."""
    return float(np.mean(np.log(true_pmf(n, p, y)) - log_count_prob(y, mu, sd)))


def log_normal_count_mean(mu, sd):
    """Mean count under a Normal(mu, sd) model of log(y + 1), the point
    prediction scored by MSE. (exp(mu) is the median of y + 1, not of y.)"""
    return np.exp(np.asarray(mu, dtype=float) + np.asarray(sd, dtype=float) ** 2 / 2) - 1


# NB-ARD uses waveome's own sparse approximation (SparseGP in
# model_classes.py): every training row as a fixed inducing point when there
# are at most this many, otherwise a seeded random subset of this size that is
# trained. An exact variational GP has a parameter per pair of training rows
# and does not finish at 6,400 observations.
NB_ARD_INDUCING = 500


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
        kernel=gpflow.kernels.SquaredExponential(
            lengthscales=ard_initial_lengthscales(x)
        ),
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
    likelihood parameters of each part. Deterministic in random_seed, so
    sim_baseline_refit.py can regenerate a finished cell's data. All None if the
    data simulation fails."""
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

    out = {"features": ",".join(features), "status": status}
    for part, df, true in [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)]:
        if final is None:
            hat = np.repeat(train_df[o].mean(), repeats=df.shape[0])
        else:
            hat = final.predict(df)
        out[f"{part}_kl"] = calc_kl_all(
            n=true[o]["n"],
            p=true[o]["p"],
            x=df[["id", "treat", "time"]],
            y=df[o],
            est_m=None,
            m_type="glm",
            y_pred=hat,
            alpha=1 if best_alpha is None else best_alpha
        )
        out[f"{part}_mse"] = mean_squared_error(y_true=df[o], y_pred=hat)
    return out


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
    and holdout units without training rows, get the mean fitted intercept:
    a zero in a unit's one or two training rows is weak evidence that its
    mean is 0, and predicting ~0 cost hundreds of nats of holdout KL when it
    was not. Holdout times are clipped to the training range (the spline's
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
        # unit), plus each unit's own intercept, or the mean one if it was not
        # in the fit (no training rows, or all-zero training counts)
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
        eta = (np.log(np.asarray(final.predict(df.assign(uid=ref)))) - intercept[ref]
               + df["uid"].map(intercept).fillna(intercept.mean()).to_numpy())
        return np.exp(eta)

    out = {"features": ",".join(features), "status": status}
    for part, df, true in [("train", train_df, train_dict), ("holdout", holdout_df, holdout_dict)]:
        hat = predict(df)
        out[f"{part}_kl"] = calc_kl_all(
            n=true[o]["n"],
            p=true[o]["p"],
            x=df[["id", "treat", "time"]],
            y=df[o],
            est_m=None,
            m_type="gam",
            y_pred=hat,
            alpha=1 if best_alpha is None else best_alpha
        )
        out[f"{part}_mse"] = mean_squared_error(y_true=df[o], y_pred=hat)
    return out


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

    # Also make transformations for Gaussian output models
    lm_train_df = (
        train_df
        .assign(
            y1=lambda x: np.log(x["y1"] + 1),
            y2=lambda x: np.log(x["y2"] + 1),
            y3=lambda x: np.log(x["y3"] + 1),
            y4=lambda x: np.log(x["y4"] + 1),
        ).astype({"id": str})
    )

    lm_holdout_df = (
        holdout_df
        .assign(
            y1=lambda x: np.log(x["y1"] + 1),
            y2=lambda x: np.log(x["y2"] + 1),
            y3=lambda x: np.log(x["y3"] + 1),
            y4=lambda x: np.log(x["y4"] + 1),
        ).astype({"id": str})
    )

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
    
    # KL-divergence and MSE for both training and holdout set
    for o in output_names:
        gpp_train_kl = calc_kl_all(
            n=train_dict[o]["n"],
            p=train_dict[o]["p"],
            x=train_df[input_names],
            y=train_df[o],
            est_m=gps_sim_pen.models[o],
            m_type="gp"
        )
        gpp_train_mse = mean_squared_error(
            y_true=train_df[o],
            y_pred=gps_sim_pen.models[o].predict_y(
                tf.convert_to_tensor(train_df[input_names])
            )[0].numpy().flatten(),
            y_int=train_df[o].mean()
        )
        output_df.loc[
            (output_df["model"] == "waveome_penalized") & (output_df["output"] == o),
            ["train_kl", "train_mse"]
        ] = gpp_train_kl, gpp_train_mse
        gpp_holdout_kl = calc_kl_all(
            n=holdout_dict[o]["n"],
            p=holdout_dict[o]["p"],
            x=holdout_df[input_names],
            y=holdout_df[o],
            est_m=gps_sim_pen.models[o],
            m_type="gp"
        )
        gpp_holdout_mse = mean_squared_error(
            y_true=holdout_df[o],
            y_pred=gps_sim_pen.models[o].predict_y(
                tf.convert_to_tensor(holdout_df[input_names])
            )[0].numpy().flatten(),
            y_int=train_df[o].mean()

        )
        output_df.loc[
            (output_df["model"] == "waveome_penalized") & (output_df["output"] == o),
            ["holdout_kl", "holdout_mse"]
        ] = gpp_holdout_kl, gpp_holdout_mse

    end_time = time.time()
    print(f"GP Penalized time: {end_time - start_time}")
    start_time = end_time
    resources.lap("penalized")

    # Permutation null for the penalized fit, as on iHMP. id is an adjuster:
    # relabelling units leaves its component unchanged, so it is not tested.
    # Only the raw draws (draw == -1 is the observed statistic) are kept:
    # p-values and BH are computed later over all replicates of a setting
    # pooled, not within these four outcomes.
    try:
        gps_sim_pen.permutation_significance(
            covariates=["treat", "time"],
            q_target=0.10,
            random_seed=9102,
            num_processes=num_jobs,
            checkpoint_path=perm_checkpoint,
        )
    except MissingDataError:
        # A refit whose BIC is NaN gives a NaN draw, and the in-cell p-value
        # step (quantile regression) rejects it. The draws are already saved
        # and this script only keeps them, so carry on; how NaN draws are
        # treated is decided where p-values are pooled over replicates.
        if getattr(gps_sim_pen, "permutation_draws", None) is None:
            raise
        n_bad = int((~np.isfinite(gps_sim_pen.permutation_draws.log_bf)).sum())
        print(f"Permutation p-values skipped: {n_bad} non-finite draw(s) kept as is")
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

    # KL-divergence and MSE for both training and holdout set
    for o in output_names:
        gps_train_kl = calc_kl_all(
            n=train_dict[o]["n"],
            p=train_dict[o]["p"],
            x=train_df[input_names],
            y=train_df[o],
            est_m=gps_sim_search.models[o],
            # est_m=gps_sim_search.models[o]["models"][gps_sim_search.models[o]["best_model"]]["model"],
            m_type="gp"
        )
        gps_train_mse = mean_squared_error(
            y_true=train_df[o],
            # y_pred=gps_sim_search.models[o]["models"][gps_sim_search.models[o]["best_model"]]["model"].predict_y(
            #     tf.convert_to_tensor(train_df[input_names])
            # )[0].numpy().flatten()
            y_pred=gps_sim_search.models[o].predict_y(
                tf.convert_to_tensor(train_df[input_names])
            )[0].numpy().flatten()
        )
        output_df.loc[
            (output_df["model"] == "waveome_search") & (output_df["output"] == o),
            ["train_kl", "train_mse"]
        ] = gps_train_kl, gps_train_mse
        gps_holdout_kl = calc_kl_all(
            n=holdout_dict[o]["n"],
            p=holdout_dict[o]["p"],
            x=holdout_df[input_names],
            y=holdout_df[o],
            est_m=gps_sim_search.models[o],
            # est_m=gps_sim_search.models[o]["models"][gps_sim_search.models[o]["best_model"]]["model"],
            m_type="gp"
        )
        gps_holdout_mse = mean_squared_error(
            y_true=holdout_df[o], 
            y_pred=gps_sim_search.models[o].predict_y(
                tf.convert_to_tensor(holdout_df[input_names])
            )[0].numpy().flatten()
        )
        output_df.loc[
            (output_df["model"] == "waveome_search") & (output_df["output"] == o),
            ["holdout_kl", "holdout_mse"]
        ] = gps_holdout_kl, gps_holdout_mse

    end_time = time.time()
    print(f"GP search time: {end_time - start_time}")
    start_time = end_time
    resources.lap("search")

    ###############################
    # Then perform mixed modeling #
    ###############################
    print("Mixed LM")
    for o in output_names:
        mm_out = fit_mixed(o, train_df, holdout_df, train_dict, holdout_dict)
        if mm_out["status"] != "ok":
            print(f"Mixed LM {o}: {mm_out['status']}")
        output_df.loc[
            (output_df["model"] == "mixed_lm") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse"]
        ] = [mm_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse"]]

    end_time = time.time()
    print(f"Mixed LM time: {end_time - start_time}")
    start_time = end_time
    resources.lap("mixed_lm")

    #######################
    # Then perform NB GLM #
    #######################
    print("NB GLM")
    for o in output_names:
        glm_out = fit_nb_glm(o, train_df, holdout_df, train_dict, holdout_dict)
        if glm_out["status"] != "ok":
            print(f"NB GLM {o}: {glm_out['status']}")
        output_df.loc[
            (output_df["model"] == "glm") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse"]
        ] = [glm_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse"]]

    end_time = time.time()
    print(f"NB-GLM time: {end_time - start_time}")
    start_time = end_time
    resources.lap("nb_glm")

    ####################
    # Then perform GAM #
    ####################
    print("GAM")
    for o in output_names:
        gam_out = fit_nb_gam(o, train_df, holdout_df, train_dict, holdout_dict)
        if gam_out["status"] != "ok":
            print(f"NB GAM {o}: {gam_out['status']}")
        output_df.loc[
            (output_df["model"] == "gam") & (output_df["output"] == o),
            ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse"]
        ] = [gam_out[k] for k in ["features", "train_kl", "train_mse", "holdout_kl", "holdout_mse"]]

    end_time = time.time()
    print(f"GAM time: {end_time - start_time}")
    start_time = end_time
    resources.lap("gam")

    ######################
    # Then perform LASSO #
    ######################
    print("LASSO")
    # Preprocessing
    ohe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    pf = PolynomialFeatures(include_bias=False, interaction_only=True)
    ss = StandardScaler()
    lm_train_X_dummies = pd.DataFrame(
        ohe.fit_transform(lm_train_df[["id"]]),
        columns=ohe.get_feature_names_out()
    ).assign(
        treat = lm_train_df["treat"].values,
        time = lm_train_df["time"].values
    )
    lm_train_X_dummies_int = pf.fit_transform(lm_train_X_dummies)
    lm_train_X_dummies_int_scaled = ss.fit_transform(lm_train_X_dummies_int)

    # Get rid of id x id interactions
    col_flags = np.array([x.count("id_") < 2 for x in pf.get_feature_names_out()])
    lm_train_X_dummies_int_scaled = lm_train_X_dummies_int_scaled[:, col_flags]

    # Do same for holdout set
    lm_holdout_X_dummies = pd.DataFrame(
        ohe.transform(lm_holdout_df[["id"]]),
        columns=ohe.get_feature_names_out()
    ).assign(
        treat = lm_holdout_df["treat"].values,
        time = lm_holdout_df["time"].values
    )
    lm_holdout_X_dummies_int = pf.transform(lm_holdout_X_dummies)
    lm_holdout_X_dummies_int_scaled = ss.transform(lm_holdout_X_dummies_int)
    lm_holdout_X_dummies_int_scaled = lm_holdout_X_dummies_int_scaled[:, col_flags]


    # Finally train model for each outcome
    for o in output_names:
        try:
            lcv = LassoCV()
            lcv.fit(
                lm_train_X_dummies_int_scaled,
                lm_train_df[o]
            )
        except:
            lcv = None
        
        if lcv is not None:
            # Get features that have at least some coefficient value
            non_zero_features = pf.get_feature_names_out()[col_flags][np.abs(lcv.coef_) > 0.01]
            # non_zero_features[np.array(["time" in x for x in non_zero_features])]

            # Transform output to be similar to other models
            lasso_feats = [re.sub(" ", "*", y) for y in set(
                    [re.sub("\_\d+\.0", "", x) for x in non_zero_features]
                )]
            output_df.loc[
                (output_df["model"] == "lasso") & (output_df["output"] == o),
                    "features"
            ] = ",".join(lasso_feats) if isinstance(lasso_feats, list) else lasso_feats

        # Calculate and store training KL and MSE
        lasso_train_kl, lasso_train_mse = np.nan, np.nan
        lasso_holdout_kl, lasso_holdout_mse = np.nan, np.nan

        # Calculate and store training KL and MSE
        try:
            lasso_train_hat = np.exp(
                lcv.predict(lm_train_X_dummies_int_scaled)
            )
        except AttributeError:
            lasso_train_hat = np.repeat(
                train_df[o].mean(),
                repeats=train_df.shape[0]
            )
        lasso_train_kl = calc_kl_all(
            n=train_dict[o]["n"],
            p=train_dict[o]["p"],
            x=lm_train_X_dummies_int_scaled,
            y=train_df[o],
            est_m=lcv,
            m_type="lasso",
            log_y=True,
            y_pred=np.log(lasso_train_hat)
        )
        lasso_train_mse = mean_squared_error(
            y_true=train_df[o],
            y_pred=lasso_train_hat
        )
        output_df.loc[
            (output_df["model"] == "lasso") & (output_df["output"] == o),
            ["train_kl", "train_mse"]
        ] = lasso_train_kl, lasso_train_mse

        # Calculate and store holdout KL and MSE
        try:
            lasso_holdout_hat = np.exp(
              lcv.predict(lm_holdout_X_dummies_int_scaled)
            )
        except AttributeError:
            lasso_holdout_hat = np.repeat(
                train_df[o].mean(),
                repeats=holdout_df.shape[0]
            )
        lasso_holdout_kl = calc_kl_all(
            n=holdout_dict[o]["n"],
            p=holdout_dict[o]["p"],
            x=lm_holdout_X_dummies_int_scaled,
            y=holdout_df[o],
            est_m=lcv,
            m_type="lasso",
            log_y=True,
            y_pred=np.log(lasso_holdout_hat)
        )
        lasso_holdout_mse = mean_squared_error(
            y_true=holdout_df[o],
            y_pred=lasso_holdout_hat
        )
        output_df.loc[
            (output_df["model"] == "lasso") & (output_df["output"] == o),
            ["holdout_kl", "holdout_mse"]
        ] = lasso_holdout_kl, lasso_holdout_mse

    end_time = time.time()
    print(f"LASSO time: {end_time - start_time}")
    start_time = end_time
    resources.lap("lasso")

    #######################
    # Then perform GP-ARD #
    #######################
    print("GP-ARD")
    for o in output_names:

        # Fit model
        gp_ard = gpflow.models.GPR(
            data=(
                tf.convert_to_tensor(lm_train_X_dummies_int_scaled, dtype=tf.dtypes.double),
                tf.convert_to_tensor(lm_train_df[o].values.reshape(-1, 1), dtype=tf.dtypes.double)
            ),
            kernel=gpflow.kernels.SquaredExponential(
                lengthscales=ard_initial_lengthscales(lm_train_X_dummies_int_scaled)
            ),
        )

        # Optimize hyperparameters
        try:
            gpflow.optimizers.Scipy().minimize(
                gp_ard.training_loss,
                gp_ard.trainable_variables
            )
        except:
            pass

        # Get features that have a low lengthscale value
        # (i.e. smaller than +/- 3 [or 6] given standardization)
        non_zero_features_ard = (
            pf.get_feature_names_out()
            [col_flags]
            [(gp_ard.kernel.lengthscales < 6) & (gp_ard.kernel.lengthscales > 0.01)]
        )
        ard_feats = [
            re.sub(" ", "*", y) for y in set(
                [re.sub("\_\d+\.0", "", x) for x in non_zero_features_ard]
            )]

        output_df.loc[
            (output_df["model"] == "ard") & (output_df["output"] == o),
                "features"
        ] = ",".join(ard_feats) if isinstance(ard_feats, list) else ard_feats


        ard_train_kl, ard_train_mse = np.nan, np.nan
        ard_holdout_kl, ard_holdout_mse = np.nan, np.nan

        # KL-divergence and MSE for training set
        try:
            ard_train_hat = np.exp(
                gp_ard.predict_y(lm_train_X_dummies_int_scaled)[0]
            ).flatten()
        except AttributeError:
            ard_train_hat = np.repeat(
                train_df[o].mean(),
                repeats=train_df.shape[0]
            )
        ard_train_hat[np.isnan(ard_train_hat)] = train_df[o].mean()
        ard_train_hat[np.isinf(ard_train_hat)] = train_df[o].mean()

        ard_train_kl = calc_kl_all(
            n=train_dict[o]["n"],
            p=train_dict[o]["p"],
            x=lm_train_X_dummies_int_scaled,
            y=train_df[o],
            est_m=gp_ard,
            m_type="gp",
            log_y=True
        )

        ard_train_mse = mean_squared_error(
            y_true=train_df[o],
            y_pred=ard_train_hat
        )
        output_df.loc[
            (output_df["model"] == "ard") & (output_df["output"] == o),
            ["train_kl", "train_mse"]
        ] = ard_train_kl, ard_train_mse

        # KL-divergence and MSE for holdout set
        try:
            ard_holdout_hat = np.exp(
                gp_ard.predict_y(lm_holdout_X_dummies_int_scaled)[0]
            ).flatten()
        except AttributeError:
            ard_holdout_hat = np.repeat(
                train_df[o].mean(),
                repeats=holdout_df.shape[0]
            )
        ard_holdout_hat[np.isnan(ard_holdout_hat)] = train_df[o].mean()
        ard_holdout_hat[np.isinf(ard_holdout_hat)] = train_df[o].mean()
        ard_holdout_kl = calc_kl_all(
            n=holdout_dict[o]["n"],
            p=holdout_dict[o]["p"],
            x=lm_holdout_X_dummies_int_scaled,
            y=holdout_df[o],
            est_m=gp_ard,
            m_type="gp",
            log_y=True
        )
        ard_holdout_mse = mean_squared_error(
            y_true=holdout_df[o],
            y_pred=ard_holdout_hat
        )
        output_df.loc[
            (output_df["model"] == "ard") & (output_df["output"] == o),
            ["holdout_kl", "holdout_mse"]
        ] = ard_holdout_kl, ard_holdout_mse

        # if o == "y4" and random_seed == 2:
        #     return {
        #         "model": gp_ard,
        #         "dict_params": train_dict[o],
        #         "x": lm_train_X_dummies_int_scaled,
        #         "y": train_df[o]
        #     }

    end_time = time.time()
    print(f"ARD time: {end_time - start_time}")
    start_time = end_time
    resources.lap("ard")

    ##########################
    # Then perform GP-ARD-NB #
    ##########################
    print("NB-ARD")
    nb_ard_inducing, nb_ard_train_inducing = nb_ard_inducing_points(
        lm_train_X_dummies_int_scaled, random_seed
    )
    for o in output_names:

        # Fit model
        gp_ard_nb = fit_nb_ard(
            lm_train_X_dummies_int_scaled,
            train_df[o].values,
            nb_ard_inducing,
            nb_ard_train_inducing
        )

        # Get features that have a low lengthscale value
        # (i.e. smaller than +/- 3 or 6 given standardization)
        non_zero_features_ard_nb = (
            pf.get_feature_names_out()
            [col_flags]
            [(gp_ard_nb.kernel.lengthscales < 6) & (gp_ard_nb.kernel.lengthscales > 0.01)]
        )
        ard_nb_feats = [
            re.sub(" ", "*", y) for y in set(
                [re.sub("\_\d+\.0", "", x) for x in non_zero_features_ard_nb]
            )]

        output_df.loc[
            (output_df["model"] == "nb_ard") & (output_df["output"] == o),
                "features"
        ] = ",".join(ard_nb_feats) if isinstance(ard_nb_feats, list) else ard_nb_feats

        # KL-divergence and MSE for training set
        try:
            nb_ard_train_hat = np.exp(
                gp_ard_nb.predict_y(lm_train_X_dummies_int_scaled)[0]
            ).flatten()
        except AttributeError:
            nb_ard_train_hat = np.repeat(
                train_df[o].mean(),
                repeats=train_df.shape[0]
            )
        nb_ard_train_hat[np.isnan(nb_ard_train_hat)] = train_df[o].mean()
        nb_ard_train_hat[np.isinf(nb_ard_train_hat)] = train_df[o].mean()
        ard_nb_train_kl = calc_kl_all(
            n=train_dict[o]["n"],
            p=train_dict[o]["p"],
            x=lm_train_X_dummies_int_scaled,
            y=train_df[o],
            est_m=gp_ard_nb,
            m_type="gp",
        )
        ard_nb_train_mse = mean_squared_error(
            y_true=train_df[o],
            y_pred=nb_ard_train_hat
        )
        output_df.loc[
            (output_df["model"] == "nb_ard") & (output_df["output"] == o),
            ["train_kl", "train_mse"]
        ] = ard_nb_train_kl, ard_nb_train_mse

        # KL-divergence and MSE for holdout set
        try:
            nb_ard_holdout_hat = np.exp(
                gp_ard_nb.predict_y(lm_holdout_X_dummies_int_scaled)[0]
            ).flatten()
        except AttributeError:
            nb_ard_holdout_hat = np.repeat(
                train_df[o].mean(),
                repeats=holdout_df.shape[0]
            )
        nb_ard_holdout_hat[np.isnan(nb_ard_holdout_hat)] = train_df[o].mean()
        nb_ard_holdout_hat[np.isinf(nb_ard_holdout_hat)] = train_df[o].mean()
        ard_nb_holdout_kl = calc_kl_all(
            n=holdout_dict[o]["n"],
            p=holdout_dict[o]["p"],
            x=lm_holdout_X_dummies_int_scaled,
            y=holdout_df[o],
            est_m=gp_ard_nb,
            m_type="gp"
        )
        ard_nb_holdout_mse = mean_squared_error(
            y_true=holdout_df[o],
            y_pred=nb_ard_holdout_hat
        )
        output_df.loc[
            (output_df["model"] == "nb_ard") & (output_df["output"] == o),
            ["holdout_kl", "holdout_mse"]
        ] = ard_nb_holdout_kl, ard_nb_holdout_mse

        # if o == "y4":
        #     return {
        #         "model": gp_ard_nb,
        #         "dict_params": holdout_dict[o],
        #         "x": lm_holdout_X_dummies_int_scaled,
        #         "y": holdout_df[o],
        #         "holdout_hat": nb_ard_holdout_hat
        #     }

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

    # Up front, so a stale install is reported before hours of compute
    prov = provenance()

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
