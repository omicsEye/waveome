import os
import re
import zlib
from urllib.parse import quote

from scipy.stats import rankdata
import time
import warnings

import gpflow
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import psutil
import ray
import scipy
import seaborn as sns
import tensorflow as tf
from gpflow.conditionals import conditional
from gpflow.kernels import Product
from gpflow.utilities import set_trainable
from joblib import Parallel, delayed
from ray.experimental import tqdm_ray

# from tensorflow_probability import distributions as tfd
from tqdm import tqdm

from .kernels import Categorical, Lin

# from .likelihoods import ZeroInflatedNegativeBinomial
from .model_classes import PSVGP, MultiOutputPSVGP
from .predictions import gp_predict_fun, pred_kernel_parts
from .regularization import full_kernel_build, make_folds
from .utilities import (
    calc_between_unit_fraction,
    calc_residuals,
    calc_bh_qvalues,
    calc_rsquare,
    check_if_model_exists,
    calc_permutation_pvalues,
    convert_data_to_tensors,
    find_variance_components,
    permute_covariate,
    print_kernel_names,
    replace_kernel_variables,
    run_ray_process,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["RAY_FUNCTION_SIZE_ERROR_THRESHOLD"] = "30000000"
f64 = gpflow.utilities.to_default_float

# Tiered thresholds for the collinearity input check: moderate collinearity
# only warns, strong collinearity halts unless explicitly acknowledged.
COLLINEARITY_WARN_CUTOFF = 0.8
COLLINEARITY_HALT_CUTOFF = 0.95


def _pooled_correlations(X_df, cont_idx):
    """Pairwise Pearson correlation among continuous covariates, computed
    across the whole dataset (not per-unit): two covariates that are only
    collinear within a unit but have enough spread *between* units are not
    flagged here, since that between-unit variation is real, usable
    information for telling them apart. A pair is skipped if either
    covariate has no variation at all (correlation undefined).

    Returns a dict {(i, j): r} keyed by original column index pairs
    (i < j), for every finite, computable pair.
    """
    cont_df = X_df.iloc[:, cont_idx]

    corr_out = {}
    n = len(cont_idx)
    for a in range(n):
        for b in range(a + 1, n):
            col_a, col_b = cont_df.iloc[:, a], cont_df.iloc[:, b]
            if col_a.std() < 1e-12 or col_b.std() < 1e-12:
                continue
            r = np.corrcoef(col_a, col_b)[0, 1]
            if np.isfinite(r):
                corr_out[(cont_idx[a], cont_idx[b])] = r
    return corr_out


# max_calls=1, max_retries=5: same rationale as penalized_optimization's own
# worker -- long sequences of GPflow/TF fits in one process accumulate an
# unbounded resource leak, and recycling per task avoids it.
@ray.remote(max_calls=1, max_retries=5)
def _permutation_draw_remote(model, X, y, unit_ids, col, targets, seed):
    """One permutation draw (seed=None -> the observed statistic).

    Refits the full model on the permuted data, then drops each target
    component and refits again, exactly mirroring
    calc_feature_importance_components. The observed statistic goes through
    this same path so optimizer/ELBO noise is common to both sides and
    cancels in the ranking.

    Returns ({kernel_index: log_bf}, error_string_or_None) -- one failed
    component must not abort a batch of tens of thousands of draws.
    """
    try:
        Xp = X
        if seed is not None:
            Xp = X.copy()
            Xp[:, col] = permute_covariate(
                X[:, col], unit_ids, np.random.default_rng(seed)
            )
        data = convert_data_to_tensors(Xp, y.reshape(-1, 1))
        optimizer = getattr(model, "optimizer", None) or "scipy"

        def _bic(m):
            # optimize_params(adam/gradient) leaves q_mu/q_sqrt untrainable,
            # which would skew calc_metric's parameter count; restore for the
            # measurement, then put the flags back.
            flags = (m.q_mu.trainable, m.q_sqrt.trainable)
            set_trainable(m.q_mu, True)
            set_trainable(m.q_sqrt, True)
            try:
                return m.calc_metric(data=data, metric="BIC")
            finally:
                set_trainable(m.q_mu, flags[0])
                set_trainable(m.q_sqrt, flags[1])

        full = gpflow.utilities.deepcopy(model)
        full.num_trainable_params = np.nan
        full.optimize_params(data=data, optimizer=optimizer)
        bic_full = _bic(full)
        # Every component's statistic would be non-finite: fail the draw now
        # (as below) rather than after refitting every reduced model
        if not np.isfinite(bic_full):
            return None, "non-finite BIC of the full refit"

        out = {}
        for idx in targets:
            reduced = gpflow.utilities.deepcopy(full)
            reduced.kernel.kernels.pop(idx)
            reduced.num_trainable_params = np.nan
            reduced.optimize_params(data=data, optimizer=optimizer)
            out[idx] = float(-0.5 * (bic_full - _bic(reduced)))
        # A refit whose BIC is NaN or inf gives no usable statistic. The whole
        # draw fails, as if it had raised: nothing is written for it, and a
        # resumed run re-queues it rather than keeping part of a draw.
        bad = [idx for idx, v in out.items() if not np.isfinite(v)]
        if bad:
            return None, f"non-finite log_bf for component(s) {bad}"
        return out, None
    except Exception as exc:  # noqa: BLE001 - reported per draw, not raised
        return None, str(exc)


# max_calls=1, max_retries=5: same rationale as the other Ray workers here.
@ray.remote(max_calls=1, max_retries=5)
def _subject_residuals_remote(model, X, y, drop_idx, resid_type):
    """Refit without a covariate's components; return per-observation residuals.

    The covariate is removed rather than retained so its signal stays IN the
    residuals -- that is what the subject-level test then looks for.
    """
    try:
        if len(drop_idx) == len(model.kernel.kernels):
            # Nothing left to fit. Any residual from a constant mean is an
            # affine map of y, which leaves the unit-mean ranks unchanged.
            return (y - y.mean()).ravel(), None
        data = convert_data_to_tensors(X, y.reshape(-1, 1))
        m = gpflow.utilities.deepcopy(model)
        for i in sorted(drop_idx, reverse=True):
            m.kernel.kernels.pop(i)
        m.num_trainable_params = np.nan
        m.optimize_params(
            data=data, optimizer=getattr(model, "optimizer", None) or "scipy")
        return calc_residuals(
            m, X=data[0], Y=data[1], resid_type=resid_type).ravel(), None
    except Exception as exc:  # noqa: BLE001 - reported per task, not raised
        return None, str(exc)


def _between_subject_drop_idx(cov_names, cov, unit_name, drop_unit_components):
    """Components the between-subject refit drops for covariate `cov`.

    With drop_unit_components (the default in between_subject_significance),
    every component involving `cov` or the unit column, interactions
    included: a per-unit term left in the refit would absorb the very
    between-unit signal the test looks for. Without it, only the components
    labelled exactly `cov` (the earlier behaviour, kept for comparison).
    """
    if drop_unit_components:
        return [i for i, c in enumerate(cov_names)
                if cov in c.split("*") or unit_name in c.split("*")]
    return [i for i, c in enumerate(cov_names) if c == cov]


def _component_covariate_names(kernel_name, feat_names):
    """Map each '+'-joined additive kernel component to its (kernel_type,
    covariate) label pair (product terms keep all factors, joined with
    '*')."""
    kernel_types, cov_names = [], []
    for term in kernel_name.split("+"):
        idxs = [int(x) for x in re.findall(r"\[(\d+)\]", term)]
        kernel_types.append(re.sub(r"\[\d+\]", "", term))
        cov_names.append(
            "*".join(feat_names[i] for i in idxs) if idxs else term
        )
    return kernel_types, cov_names


class GPSearch:
    """Gaussian process model search class.

    Parameters
    ----------
    X : pandas.DataFrame
        Design dataframe including covariates of interest to make up kernel

    Y : pandas.DataFrame
        Output dataframe, each column is one output vector

    unit_col : str
        Unit column name in X

    categorical_vars : list of str
        List of column names in X that represent categorical variables

    outcome_likelihood: str
        Likelihood distribution of Y variables. Only accepts one string and
        currently only supports 'gaussian', 'bernoulli',
        or 'poisson' (experimental)

    acknowledge_collinearity: bool
        If any two continuous covariates are strongly collinear across the
        whole dataset (correlation above COLLINEARITY_HALT_CUTOFF),
        initialization raises a ValueError unless this is set to True.
        Default False.

    Attributes
    ----------
    """

    def __init__(
        self,
        X,
        Y,
        unit_col=None,
        standardize_X=True,
        Y_transform=None,
        categorical_vars=[],
        outcome_likelihood="gaussian",
        acknowledge_collinearity=False,
    ):
        X = X.copy()

        # Check input types
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X is not a Pandas DataFrame")
        if not isinstance(Y, pd.DataFrame):
            raise TypeError("Y is not a Pandas DataFrame")

        # Add unit col to categorical variables if it isn't specified
        if unit_col is not None and unit_col not in categorical_vars:
            categorical_vars += [unit_col]

        # Transform any categorical columns to integers
        self.categorical_dict = {}

        for c in categorical_vars:
            if X[c].dtype in ["object", "string"]:
                print(f"Converting {c} to numeric")
                factor_out = pd.factorize(X[c])
                self.categorical_dict[c] = factor_out
                X.loc[:, c] = factor_out[0]
                X = X.astype({c: float})
        # Make sure all resulting columns are the same type
        float_match = X.columns.isin(X.select_dtypes(include=[float]).columns)
        if sum(float_match) != len(X.columns):
            try:
                X = X.astype(float)
            except:
                raise TypeError(
                    "X columns must all be float type."
                    f" Cast {X.columns[~float_match]} to float."
                    " Perhaps use pandas.factorize() and"
                    " pandas.DataFrame.astype()."
                )
        float_match = Y.columns.isin(Y.select_dtypes(include=[float]).columns)
        if sum(float_match) != len(Y.columns):
            try:
                Y = Y.astype(float)
            except:
                raise TypeError(
                    "Y columns must all be float type."
                    f" Cast {Y.columns[~float_match]} to float."
                    " Perhaps use pandas.factorize() and"
                    " pandas.DataFrame.astype()."
                )

        # Make sure there is no missing data
        assert (
            X.isna().sum().sum() == 0
        ), "NAs in X, waveome cannot currently handle missing values!"
        assert (
            Y.isna().sum().sum() == 0
        ), "NAs in Y, waveome cannot currently handle missing values!"

        # Load up attributes
        self.X = X.copy()
        self.Y = Y.copy()
        self.feat_names = X.columns.tolist()
        self.out_names = Y.columns.tolist()
        self.cat_idx = [self.feat_names.index(x) for x in categorical_vars]
        if unit_col is not None:
            self.unit_idx = self.feat_names.index(unit_col)
        else:
            self.unit_idx = None
        self.likelihood = outcome_likelihood

        # Pull off continuous column indexes
        self.cont_idx = np.where(~np.in1d(np.arange(X.shape[1]), self.cat_idx))[
            0
        ].tolist()

        # Collinearity input check, computed across the whole dataset (not
        # per-unit): moderate collinearity warns, strong collinearity halts
        # unless the caller explicitly acknowledges it -- no input()
        # prompts, so this is safe inside a batch/HPC job. Deliberately not
        # unit-centered: two covariates can be perfectly collinear within a
        # single unit's own timeline (e.g. elapsed time measured three
        # different ways) while still being genuinely distinguishable once
        # units with different offsets are compared -- that between-unit
        # spread is real, usable information, not noise to strip out.
        if len(self.cont_idx) > 1:
            corr_pairs = _pooled_correlations(X, self.cont_idx)
            halt_pairs = {
                p: r for p, r in corr_pairs.items() if abs(r) > COLLINEARITY_HALT_CUTOFF
            }
            warn_pairs = {
                p: r
                for p, r in corr_pairs.items()
                if COLLINEARITY_WARN_CUTOFF < abs(r) <= COLLINEARITY_HALT_CUTOFF
            }

            def _pair_str(pairs):
                return ", ".join(
                    f"{self.feat_names[i]}~{self.feat_names[j]} (r={r:.2f})"
                    for (i, j), r in pairs.items()
                )

            if warn_pairs:
                warnings.warn(
                    "Moderate collinearity detected between: "
                    f"{_pair_str(warn_pairs)}"
                )
            if halt_pairs:
                if not acknowledge_collinearity:
                    raise ValueError(
                        "Strong collinearity detected between: "
                        f"{_pair_str(halt_pairs)}. Pass "
                        "acknowledge_collinearity=True to GPSearch(...) to "
                        "proceed anyway."
                    )
                warnings.warn(
                    "Proceeding despite strong collinearity "
                    f"(acknowledge_collinearity=True): {_pair_str(halt_pairs)}"
                )

        # Standardize continuous X columns
        if standardize_X:
            self.X_means = self.X.iloc[:, self.cont_idx].mean(axis=0)
            self.X_stds = self.X.iloc[:, self.cont_idx].std(axis=0)
            self.X_original = self.X.copy()
            # self.X.iloc[:, np.array(self.cont_idx, dtype="float")] = (
            #     (
            #         self.X.iloc[:, self.cont_idx] - self.X_means
            #     ) / self.X_stds
            # ).astype(float)
            for c in self.cont_idx:
                cont_feat_name = self.feat_names[c]
                self.X[cont_feat_name] = (
                    self.X[cont_feat_name] - self.X_means[cont_feat_name]
                ) / self.X_stds[cont_feat_name]

        # Transform Y columns
        # It might only be useful for some likelihoods
        if Y_transform == "standardize":
            if self.likelihood != "gaussian":
                warnings.warn(
                    "Standardizing Y without a gaussian likelihood is"
                    " not advised! Maybe Y_transform='scale' is better?"
                )
            self.Y_means = self.Y.mean(axis=0)
            self.Y_stds = self.Y.std(axis=0)
            self.Y_original = self.Y.copy()
            self.Y = (self.Y - self.Y_means) / self.Y_stds
        elif Y_transform == "scale":
            if self.likelihood in ["binomial", "bernoulli"]:
                warnings.warn(
                    f"Scaling Y with {outcome_likelihood} is"
                    " not advised! Maybe pass as-is with Y_transform=None"
                    " is better?"
                )
            self.Y_stds = self.Y.std(axis=0)
            self.Y_original = self.Y.copy()
            self.Y = self.Y / self.Y_stds

        # Unclear if we still need this step
        # elif Y_transform is None and self.likelihood == "negativebinomial":
        #     self.Y_stds = self.Y.std(axis=0)

    def penalized_optimization(
        self,
        full_kernel=None,
        num_jobs=-1,
        verbose=False,
        mean_function=gpflow.mean_functions.Constant(),
        kernel_options={
            "second_order_numeric": False,
            "categorical_numeric_interactions": True,
            "unit_numeric_interactions": False,
            "kerns": [gpflow.kernels.SquaredExponential()],
        },
        penalization_factor=1.0,
        num_factor_iter=5,
        num_restart=0,
        sparse_options={},
        variational_options={},
        optimization_options={"optimizer": "scipy"},
        random_seed=None,
        ray_dashboard=False,
        ray_logging=False,
        prune_components=True,
    ):
        # Set model selection type
        self.model_selection_type = "penalized"

        # Set other configurables for traceability
        if not hasattr(self, "run_parameters"):
            self.run_parameters = {}
        args = locals()
        del args["self"]  # Don't need to store the object instance itself
        self.run_parameters["penalized_optimization"] = args

        # Set seed if requested
        if random_seed is not None:
            np.random.seed(random_seed)

        # If kernel is none then build out full kernel set
        if full_kernel is None:
            full_kernel, full_kernel_name = full_kernel_build(
                cat_vars=self.cat_idx,
                num_vars=self.cont_idx,
                unit_idx=self.unit_idx,
                var_names=self.feat_names,
                return_sum=True,
                **kernel_options,
            )
        else:
            full_kernel = gpflow.utilities.deepcopy(full_kernel)

        # Add likelihood information
        variational_options["likelihood"] = self.likelihood

        # Parallel model building function
        # max_calls=1: recycle the worker process after every metabolite --
        # long sequential GPflow/TF model fits in one process have been
        # observed to accumulate an unbounded resource leak, eventually
        # causing a fatal crash or a silent non-finite result. max_retries=5
        # recovers from the rare case where a worker dies mid-task. Do not
        # remove/relax either without re-validating against that failure
        # mode (confirmed via subprocess isolation: zero failures across
        # 150 isolated fits vs. frequent failures in one long-lived process).
        @ray.remote(max_calls=1, max_retries=5)
        def model_build_steps_remote(
            self_X,
            self_Y,
            self_likelihood,
            self_Y_stds,
            self_penalization_factor,
            self_mean_function,
            self_full_kernel,
            feat,
            tqdm_bar,
        ):

            if random_seed is not None:
                np.random.seed(random_seed)
                tf.random.set_seed(random_seed)

            # # Add scale if negative binomial
            # if (self_likelihood == "negativebinomial" and
            #         self_Y_stds is not None):
            #     variational_options["scale_value"] = self_Y_stds[feat]

            # Set penalization factor if None passed in
            if self_penalization_factor is None:
                num_params = len(
                    find_variance_components(self_full_kernel, sum_reduce=False)
                )

                # If we don't want to iterate sigma we set to one
                if num_factor_iter == 0:
                    sigma_hat = 1
                else:
                    sigma_hat = np.std(self_Y[feat])

                self_penalization_factor = (
                    2
                    * 1.1
                    * sigma_hat
                    * np.sqrt(self_X.shape[0])
                    * scipy.stats.norm().ppf(1 - (0.1 / (2 * num_params)))
                )

                self.iterating_penalization_factor = True

                if verbose:
                    print(
                        "Setting penalization factor to", f" {self_penalization_factor}"
                    )
            else:
                self.iterating_penalization_factor = False

            # Specify model
            mod = PSVGP(
                X=self_X.to_numpy(),
                Y=self_Y[feat].to_numpy().reshape(-1, 1),
                mean_function=gpflow.utilities.deepcopy(self_mean_function),
                kernel=gpflow.utilities.deepcopy(self_full_kernel),
                verbose=verbose,
                penalized_options={"penalization_factor": self_penalization_factor},
                sparse_options=sparse_options,
                variational_options=variational_options,
            )

            # Random restarts to find optimal parameters
            if num_restart > 0:
                mod.random_restart_optimize(
                    data=convert_data_to_tensors(
                        self_X.to_numpy(), self_Y[feat].to_numpy().reshape(-1, 1)
                    ),
                    num_restart=num_restart,
                    randomize_kwargs={"random_seed": random_seed},
                    optimize_kwargs=optimization_options,
                )
            else:
                mod.optimize_params(
                    data=convert_data_to_tensors(
                        self_X.to_numpy(), self_Y[feat].to_numpy().reshape(-1, 1)
                    ),
                    **optimization_options,
                )

            # If no penalization factor set then we iterater for number of steps
            if self.iterating_penalization_factor is True:

                for _ in np.arange(num_factor_iter):

                    # Store previous parameter dictionary
                    prev_params = gpflow.utilities.read_values(self)

                    # Estimate residual standard deviation
                    new_sd = np.sqrt(np.mean(mod.predict_y(self_X.values)[1]))

                    new_penalization_factor = (
                        2
                        * 1.1
                        * new_sd
                        * np.sqrt(self_X.shape[0])
                        * scipy.stats.norm().ppf(1 - (0.1 / (2 * num_params)))
                    )

                    if verbose:
                        print("New penalization factor:" f" {new_penalization_factor}")

                    # Break out if the new factor is similar to current factor
                    if abs(new_penalization_factor - mod.penalization_factor) <= 1e-3:
                        break

                    # Assign previous values and break out if new factor is larger
                    if new_penalization_factor > mod.penalization_factor:
                        if verbose:
                            print(
                                "Larger penalization factor, assigning previous values and exiting"
                            )
                        gpflow.utilities.multiple_assign(self, prev_params)
                        break

                    # Break out if the new factor is larger than the current factor
                    mod.set_penalization_factor(new_penalization_factor)

                    # Continue to optimize current parameters
                    mod.optimize_params(
                        **optimization_options,
                        data=convert_data_to_tensors(
                            self_X.to_numpy(), self_Y[feat].to_numpy().reshape(-1, 1)
                        ),
                    )

            # Clean up final model. cut_kernel_components does no
            # refitting -- it only discards components below the variance/
            # lengthscale cutoffs from the already-converged fit -- so
            # skipping it does not change the fitted model, only whether
            # near-zero components remain present for get_feature_importances
            # below to compute a log_bf for (via its existing clamp/refit
            # logic) instead of never seeing them at all. Set False to get
            # a log_bf for every originally-specified component on every
            # metabolite, not just the ones that survive pruning -- needed
            # to test significance against the full candidate population
            # rather than only the (pruning-selected) survivors.
            if prune_components:
                mod.cut_kernel_components(data=convert_data_to_tensors(self_X, self_Y))

            # TODO: Prune kernel (specifically interactions)

            mod.update_kernel_name()
            mod.get_feature_importances(
                data=convert_data_to_tensors(
                    self_X.to_numpy(), self_Y[feat].to_numpy().reshape(-1, 1)
                )
            )

            # Increment progress bar (add time for response)
            tqdm_bar.update.remote(1)
            time.sleep(10)

            return mod

        # # Joblib parallel for model building
        # out = ParallelTqdm(
        #     desc="Penalized optimization (no search)",
        #     total_tasks=len(self.out_names),
        #     n_jobs=num_jobs,
        #     backend="loky"
        # )([
        #     delayed(model_build_steps)(
        #         self.X,
        #         self.Y,
        #         self.likelihood,
        #         self.Y_stds,
        #         feat
        #     ) for feat in self.out_names
        # ])

        # Loop to build models on Ray cluster
        self.models = {}

        # Make sublists of outcomes
        if num_jobs == -1:
            num_processes = None
            num_feats_per_round = 1000 * psutil.cpu_count()
        else:
            num_processes = num_jobs
            num_feats_per_round = 1000 * num_processes

        grouped_feat_list = [
            self.out_names[x : x + num_feats_per_round]
            for x in range(0, len(self.out_names), num_feats_per_round)
        ]

        # Set up ray tqdm tracker
        remote_tqdm = ray.remote(tqdm_ray.tqdm)

        print(f"Building {len(self.out_names)} models...")
        start_time = time.time()
        c = 0
        num_feats = len(self.out_names)
        for i in grouped_feat_list:
            # Initialize ray
            try:
                ray.init(
                    num_cpus=num_processes,
                    include_dashboard=ray_dashboard,
                    configure_logging=ray_logging,
                )
            except RuntimeError:
                ray.shutdown()
                ray.init(
                    num_cpus=num_processes,
                    include_dashboard=ray_dashboard,
                    configure_logging=ray_logging,
                )

            # Put main information in shared data store
            # self_ref = ray.put(self)
            self_X = ray.put(self.X)
            self_Y = ray.put(self.Y)
            self_likelihood = ray.put(self.likelihood)
            if hasattr(self, "Y_stds"):
                self_Y_stds = ray.put(self.Y_stds)
            else:
                self_Y_stds = ray.put(None)
            self_penalization_factor = ray.put(penalization_factor)
            self_mean_function = ray.put(mean_function)
            self_full_kernel = ray.put(full_kernel)

            # # Load function
            # model_build_steps_remote = ray.remote(
            #     model_build_steps,
            #     max_calls=1,
            #     max_retries=5
            # )

            # Create progress bar
            bar = remote_tqdm.remote(total=len(i))

            # Retrieve models
            out = ray.get(
                [
                    model_build_steps_remote.remote(
                        self_X,
                        self_Y,
                        self_likelihood,
                        self_Y_stds,
                        self_penalization_factor,
                        self_mean_function,
                        self_full_kernel,
                        feat,
                        bar,
                    )
                    for feat in i  # self.out_names
                ]
            )

            # Add models to dictionary
            for m, feat in zip(out, i):
                self.models[feat] = m

            # Close progress bar
            bar.close.remote()

            # Shut down ray and remove temporary directory
            ray.shutdown()
            os.system("rm -rf /tmp/ray")

            # Add number of finished models
            c += len(i)

            # Print output
            # if c % 10 == 0 and c > 0:
            prop_done = int(np.round(100 * c / num_feats))
            elapsed_time = np.round((time.time() - start_time) / 60, 1)
            print(
                f"Finished {c} models ({prop_done}%),",
                f"elapsed time: {elapsed_time} minutes",
            )

        # # Load up model dictionary
        # self.models = {feat: mod for feat, mod in zip(self.out_names, out)}

        return None

    def multioutput_penalized_optimization(
        self,
        latent_kernels=None,
        penalization_factor=1.0,
        num_opt_iter=50000,
        adam_learning_rate=0.001,  # More stable learning for MOGP
        nat_gradient_gamma=0.1,
        constraint_weight=1.0,
        sparse_options={},
        variational_options={},
        verbose=False,
        random_seed=None,
        kernel_options=None,
        grad_clip_norm=1e6,
    ):
        """
        Fit a multi-output model using Linear Coregionalization.

        grad_clip_norm: global gradient clipping threshold applied only in this
            multi-output optimizer. Not used in single-output PSVGP, which relies
            on gpflow's Adam.minimize without manual gradient manipulation.
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            tf.random.set_seed(random_seed)

        # Add likelihood information
        variational_options["likelihood"] = self.likelihood

        # Instantiate MultiOutputPSVGP
        # Note: self.X and self.Y are DataFrames. self.Y has multiple columns.
        model = MultiOutputPSVGP(
            X=self.X.to_numpy(),
            Y=self.Y.to_numpy(),
            latent_kernels=latent_kernels,
            penalization_factor=penalization_factor,
            verbose=verbose,
            sparse_options=sparse_options,
            variational_options=variational_options,
            # Arguments for full kernel build
            kernel_options=kernel_options if kernel_options is not None else {},
            cat_vars=self.cat_idx,
            num_vars=self.cont_idx,
            unit_idx=self.unit_idx,
            var_names=self.feat_names,
        )

        # Optimize
        model.optimize_params(
            num_opt_iter=num_opt_iter,
            adam_learning_rate=adam_learning_rate,
            nat_gradient_gamma=nat_gradient_gamma,
            constraint_weight=constraint_weight,
            grad_clip_norm=grad_clip_norm,
        )

        self.models = {}
        self.models["multioutput"] = model

        # Return None and keep the trained model stored on the GPSearch instance
        return None

    def multioutput_lam_search(
        self,
        lam_list=None,
        num_lams=20,
        k_fold=5,
        num_opt_iter=2000,
        penalization_factors=None,
        sparse_options={},
        variational_options={},
        latent_kernels=None,
        kernel_options=None,
        random_seed=None,
        num_cpus=None,
        fit_best=True,
        prune_best=True,
        early_stopping=True,
        verbose=False,
        show_progress=True,
        use_tqdm_notebook=True,
    ):
        """Cross-validate penalization_factor for multioutput models using Ray.

        Returns a dict with CV log-likelihoods and best penalization.
        """
        # Set seed
        if random_seed is not None:
            np.random.seed(random_seed)
            tf.random.set_seed(random_seed)

        # Prepare data
        X_np = self.X.to_numpy()
        Y_np = self.Y.to_numpy()

        # Build lambda list if not provided
        if lam_list is None:
            max_lambda = 2 * np.var(Y_np)
            lam_list = np.insert(
                np.exp(
                    np.linspace(start=-10, stop=np.log(max_lambda), num=num_lams - 1)
                ),
                0,
                0,
            ).round(5)

        # If explicit penalization_factors provided, use them
        if penalization_factors is not None:
            lam_list = penalization_factors

        # Create folds (use unit-level if self.unit_idx is set)
        folds = make_folds(
            X=X_np, unit_col=self.unit_idx, k_fold=k_fold, random_seed=random_seed
        )

        # Ray init
        try:
            ray.init(num_cpus=num_cpus, ignore_reinit_error=True)
        except Exception:
            ray.shutdown()
            ray.init(num_cpus=num_cpus, ignore_reinit_error=True)

        @ray.remote(max_calls=1)
        def _multioutput_fold_worker(
            X_np,
            Y_np,
            train_idx,
            val_idx,
            latent_kernels,
            penalization_factor,
            num_opt_iter,
            adam_learning_rate,
            nat_gradient_gamma,
            constraint_weight,
            sparse_options,
            variational_options,
            kernel_options,
            cat_idx,
            cont_idx,
            unit_idx,
            feat_names,
            random_seed,
        ):
            import numpy as _np
            import tensorflow as _tf

            from waveome.model_classes import MultiOutputPSVGP as _MultiOutputPSVGP

            if random_seed is not None:
                _np.random.seed(random_seed)
                _tf.random.set_seed(int(random_seed))

            X_train = X_np[train_idx]
            Y_train = Y_np[train_idx]

            model = _MultiOutputPSVGP(
                X=_np.array(X_train),
                Y=_np.array(Y_train),
                latent_kernels=latent_kernels,
                penalization_factor=penalization_factor,
                verbose=False,
                sparse_options=sparse_options,
                variational_options=variational_options,
                kernel_options=kernel_options if kernel_options is not None else {},
                cat_vars=cat_idx,
                num_vars=cont_idx,
                unit_idx=unit_idx,
                var_names=feat_names,
            )

            # Optimize
            model.optimize_params(
                num_opt_iter=num_opt_iter,
                adam_learning_rate=adam_learning_rate,
                nat_gradient_gamma=nat_gradient_gamma,
                constraint_weight=constraint_weight,
            )

            # Score on validation fold
            try:
                val_log_lik = _np.mean(
                    model.predict_log_density((X_np[val_idx], Y_np[val_idx]))
                )
            except Exception:
                val_log_lik = _np.nan

            return model, float(val_log_lik)

        # Storage: initialize per-lambda lists
        cv_log_lik = {l: [] for l in lam_list}
        best_lam = None
        best_log_lik = None
        best_se = None

        # Launch ALL (lambda, fold) tasks in parallel
        all_futures = []
        ref_to_lam = {}
        for l_val in lam_list:
            if verbose:
                print(f"Scheduling penalization_factor = {l_val}")
            for f_idx in folds:
                train_idx = np.setdiff1d(np.arange(X_np.shape[0]), f_idx)
                val_idx = f_idx
                fut = _multioutput_fold_worker.remote(
                    X_np,
                    Y_np,
                    train_idx,
                    val_idx,
                    latent_kernels,
                    l_val,
                    num_opt_iter,
                    0.01,
                    0.1,
                    1.0,
                    sparse_options,
                    variational_options,
                    kernel_options,
                    self.cat_idx,
                    self.cont_idx,
                    self.unit_idx,
                    self.feat_names,
                    random_seed,
                )
                all_futures.append(fut)
                ref_to_lam[fut] = l_val

        # Collect results for all tasks; progress bar counts total tasks
        if show_progress:
            try:
                if use_tqdm_notebook:
                    from tqdm.notebook import tqdm
                else:
                    from tqdm import tqdm
            except Exception:
                from tqdm import tqdm

            remaining = list(all_futures)
            with tqdm(total=len(all_futures), desc="CV (lambda x fold)") as pbar:
                while remaining:
                    done, remaining = ray.wait(remaining, num_returns=1)
                    ref = done[0]
                    res = ray.get(ref)
                    lam_for_ref = ref_to_lam.get(ref, None)
                    if lam_for_ref is None:
                        # fallback: we couldn't map, ignore
                        pass
                    else:
                        cv_log_lik[lam_for_ref].append(res[1])
                    pbar.update(1)
        else:
            # Block until all complete and then aggregate
            results = ray.get(all_futures)
            # results correspond in order to all_futures
            for fut, res in zip(all_futures, results):
                lam_for_ref = ref_to_lam.get(fut, None)
                if lam_for_ref is not None:
                    cv_log_lik[lam_for_ref].append(res[1])

        # Compute mean and SE per lambda and choose best
        for l_val in lam_list:
            logliks = cv_log_lik.get(l_val, [])
            if len(logliks) == 0:
                mean_ll = np.nan
                se = np.nan
            else:
                mean_ll = np.nanmean(logliks)
                se = np.nanstd(logliks) / np.sqrt(len(logliks))

            if best_log_lik is None or (
                not np.isnan(mean_ll) and mean_ll >= best_log_lik
            ):
                best_lam = l_val
                best_log_lik = mean_ll
                best_se = se

        out = {"cv_log_lik": cv_log_lik, "best_penalization": best_lam}

        # Fit best model on full data and store
        if fit_best and best_lam is not None:
            if verbose:
                print(f"Fitting final multioutput model with penalization={best_lam}")
            # Use existing multioutput fitter which stores model on self
            self.multioutput_penalized_optimization(
                latent_kernels=latent_kernels,
                penalization_factor=best_lam,
                num_opt_iter=num_opt_iter,
                sparse_options=sparse_options,
                variational_options=variational_options,
                kernel_options=kernel_options,
                verbose=verbose,
                random_seed=random_seed,
            )

            if prune_best:
                try:
                    self.models["multioutput"].prune_latent_factors()
                except Exception:
                    pass

            out["final_model"] = self.models.get("multioutput", None)

        # Shutdown ray
        try:
            ray.shutdown()
        except Exception:
            pass

        return out

    # def run_penalized_search(
    #     self,
    #     full_kernel=None,
    #     num_jobs=-2,
    #     verbose=False,
    #     mean_function=gpflow.functions.Constant(c=0.0),
    #     kernel_options={
    #         "second_order_numeric": False,
    #         "kerns": [
    #             gpflow.kernels.SquaredExponential(),
    #             gpflow.kernels.Matern12(),
    #             gpflow.kernels.Periodic(gpflow.kernels.SquaredExponential()),
    #             Lin()
    #         ],
    #     },
    #     penalized_options={},
    #     search_options={
    #         "num_restart": 1
    #     },
    #     sparse_options={},
    #     variational_options={},
    #     optimization_options={},
    #     random_seed=None,
    # ):
    #     # Set model selection type
    #     self.model_selection_type = "penalized"

    #     # Set seed if requested
    #     if random_seed is not None:
    #         np.random.seed(random_seed)

    #         # Also add it to the search options if not requested
    #         if "random_seed" not in search_options.keys():
    #             search_options["random_seed"] = random_seed

    #     # If kernel is none then build out full kernel set
    #     if full_kernel is None:
    #         full_kernel, full_kernel_name = full_kernel_build(
    #             cat_vars=self.cat_idx,
    #             num_vars=self.cont_idx,
    #             var_names=self.feat_names,
    #             return_sum=True,
    #             **kernel_options,
    #         )
    #     else:
    #         full_kernel = gpflow.utilities.deepcopy(full_kernel)

    #     # Add likelihood information
    #     variational_options["likelihood"] = self.likelihood

    #     # Load up model dictionary
    #     self.models = {}
    #     for feat in self.out_names:
    #         self.models[feat] = PSVGP(
    #             X=self.X.to_numpy(),
    #             Y=self.Y[feat].to_numpy().reshape(-1, 1),
    #             mean_function=gpflow.utilities.deepcopy(mean_function),
    #             kernel=gpflow.utilities.deepcopy(full_kernel),
    #             verbose=verbose,
    #             penalized_options=penalized_options,
    #             sparse_options=sparse_options,
    #             variational_options=variational_options,
    #         )

    #     # Calculate total number of tasks needed to search over
    #     k_fold = (
    #         3
    #         if "k_fold" not in search_options.keys()
    #         else search_options["k_fold"]
    #     )
    #     n_factors = (
    #         5
    #         if "penalization_factor_list" not in search_options.keys()
    #         else len(search_options["penalization_factor_list"])
    #     )
    #     tot_tasks = len(self.out_names) * k_fold * n_factors

    #     with tqdm_joblib(tqdm(desc="GPPenalized", total=tot_tasks)) as _:
    #         with Parallel(n_jobs=num_jobs) as parallel:
    #             for outcome, model in self.models.items():
    #                 model.penalization_search(
    #                     data=convert_data_to_tensors(
    #                         self.X.to_numpy(),
    #                         self.Y[outcome].to_numpy().reshape(-1, 1)
    #                     ),
    #                     parallel_object=parallel,
    #                     optimization_options=optimization_options,
    #                     **search_options,
    #                 )

    #                 # Clean up models (prune)
    #                 model.cut_kernel_components(
    #                     data=convert_data_to_tensors(
    #                         self.X.to_numpy(),
    #                         self.Y[outcome].to_numpy().reshape(-1, 1)
    #                     )
    #                 )

    #                 # Update kernel names
    #                 model.update_kernel_name()

    #                 # Also attach variance explained
    #                 model.get_variance_explained(
    #                     data=convert_data_to_tensors(
    #                         self.X.to_numpy(),
    #                         self.Y[outcome].to_numpy().reshape(-1, 1)
    #                     )
    #                 )

    #     return None

    def run_penalized_search(
        self,
        full_kernel=None,
        num_jobs=-2,
        verbose=False,
        mean_function=gpflow.functions.Constant(c=0.0),
        kernel_options={
            "second_order_numeric": False,
            "kerns": [
                gpflow.kernels.SquaredExponential(),
                gpflow.kernels.Matern12(),
                gpflow.kernels.Periodic(gpflow.kernels.SquaredExponential()),
                Lin(),
            ],
        },
        penalized_options={},
        search_options={"num_restart": 1},
        sparse_options={},
        variational_options={},
        optimization_options={},
        random_seed=None,
        include_dashboard=False,
    ):

        raise NotImplementedError(
            "run_penalized_search is deprecated, use penalized_optimization instead."
        )

        # Set model selection type
        self.model_selection_type = "penalized"

        # Set seed if requested
        if random_seed is not None:
            np.random.seed(random_seed)

            # Also add it to the search options if not requested
            if "random_seed" not in search_options.keys():
                search_options["random_seed"] = random_seed

        # If kernel is none then build out full kernel set
        if full_kernel is None:
            full_kernel, full_kernel_name = full_kernel_build(
                cat_vars=self.cat_idx,
                num_vars=self.cont_idx,
                unit_idx=self.unit_idx,
                var_names=self.feat_names,
                return_sum=True,
                **kernel_options,
            )
        else:
            full_kernel = gpflow.utilities.deepcopy(full_kernel)

        # Add likelihood information
        variational_options["likelihood"] = self.likelihood

        def build_models(
            X,
            Y,
            mean_function,
            full_kernel,
            search_options,
            variational_options,
            feat,
            bar,
        ):

            # Instatiate new model with specifications
            model = PSVGP(
                X=X.to_numpy(),
                Y=Y[feat].to_numpy().reshape(-1, 1),
                mean_function=gpflow.utilities.deepcopy(mean_function),
                kernel=gpflow.utilities.deepcopy(full_kernel),
                verbose=verbose,
                penalized_options=penalized_options,
                sparse_options=sparse_options,
                variational_options=variational_options,
            )

            # Calculate total number of tasks needed to search over
            k_fold = (
                3 if "k_fold" not in search_options.keys() else search_options["k_fold"]
            )

            # Serial processing for each ray task (model)
            model.penalization_search(
                data=convert_data_to_tensors(
                    self.X.to_numpy(), self.Y[feat].to_numpy().reshape(-1, 1)
                ),
                parallel_object=None,
                max_jobs=1,
                optimization_options=optimization_options,
                k_fold=k_fold,
                show_progress=False,
                **search_options,
            )

            # Clean up models (prune)
            model.cut_kernel_components(
                data=convert_data_to_tensors(
                    self.X.to_numpy(), self.Y[feat].to_numpy().reshape(-1, 1)
                )
            )

            # Update kernel names
            model.update_kernel_name()

            # Also attach variance explained
            model.get_variance_explained(
                data=convert_data_to_tensors(
                    self.X.to_numpy(), self.Y[feat].to_numpy().reshape(-1, 1)
                )
            )

            # Update progress bar
            bar.update.remote(1)

            return model

        # Now run each of these tasks in parallel with Ray
        self.models = run_ray_process(
            num_jobs=num_jobs,
            model_output_names=self.out_names,
            func=build_models,
            stored_func_args={
                "X": self.X,
                "Y": self.Y,
                "mean_function": mean_function,
                "full_kernel": full_kernel,
                "search_options": search_options,
                "variational_options": variational_options,
            },
            include_ray_dashboard=include_dashboard,
        )

        return None

    def run_search(
        self,
        kernels=[
            gpflow.kernels.SquaredExponential(),
            gpflow.kernels.Matern12(),
            Lin(),
            gpflow.kernels.Periodic(gpflow.kernels.SquaredExponential()),
        ],
        max_depth=5,
        early_stopping=True,
        prune=True,
        keep_all=False,
        metric_diff=6,
        num_restart=1,
        random_seed=None,
        num_jobs=-1,
        verbose=False,
        debug=False,
        checkpoint_dir=None,
    ):
        """Run search process given search operator and kernels of interest.

        Parameters
        ----------
        checkpoint_dir : str, optional
            Save each outcome's selected model here as soon as its search
            finishes, and on a rerun load those instead of searching them
            again. Each outcome's search is seeded on its own, so a resumed
            run selects what an uninterrupted one would. Only valid for the
            same data and arguments; a run with different ones needs a fresh
            directory.

        Attributes
        ----------

        """

        # Set model selection type
        self.model_selection_type = "stepwise"
        self.verbose = verbose

        # # Calculate number of output columns
        # num_out = len(self.out_names)

        # # Take min of output or requested jobs for num_jobs
        # if num_jobs <= 0:
        #     num_jobs = os.cpu_count() + num_jobs + 1
        # num_jobs = min(num_out, num_jobs)

        # with tqdm_joblib(tqdm(desc="Kernel search", total=num_out)) as _:
        #     models_out = Parallel(n_jobs=num_jobs, verbose=1)(
        #         delayed(full_kernel_search)(
        #             X=self.X,
        #             Y=self.Y[self.out_names[i]],
        #             kern_list=kernels,
        #             cat_vars=self.cat_idx,
        #             max_depth=max_depth,
        #             early_stopping=early_stopping,
        #             prune=prune,
        #             keep_all=keep_all,
        #             lik=self.likelihood,
        #             metric_diff=metric_diff,
        #             num_restart=num_restart,
        #             random_seed=random_seed,
        #             verbose=verbose,
        #             debug=debug,
        #         )
        #         for i in range(num_out)
        #     )

        # # Make dictionary of outcomes as lookups
        # dict_out = {feat: mod for feat, mod in zip(self.out_names, models_out)}

        # self.search_info = dict_out
        # self.models = {
        #     feat: mod["models"][mod["best_model"]]["model"]
        #     for feat, mod in zip(self.out_names, models_out)
        # }

        # # Also calculate variance explained
        # for o, m in self.models.items():
        #     m.get_variance_explained(
        #         data=convert_data_to_tensors(
        #             self.X.to_numpy(),
        #             self.Y[o].to_numpy().reshape(-1, 1)
        #         )
        #     )

        # Updated process with Ray cluster
        self.models = {}

        # Make sublists of outcomes
        if num_jobs == -1:
            num_processes = None
            num_feats_per_round = 5 * psutil.cpu_count()
        else:
            num_processes = num_jobs
            num_feats_per_round = 5 * num_processes
        grouped_feat_list = [
            self.out_names[x : x + num_feats_per_round]
            for x in range(0, len(self.out_names), num_feats_per_round)
        ]

        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)

        print(f"Building {len(self.out_names)} models...")
        start_time = time.time()
        c = 0
        num_feats = len(self.out_names)

        # Loop through groups of outputs
        for i in grouped_feat_list:
            # Initialize ray
            try:
                ray.init(
                    num_cpus=num_processes,
                    include_dashboard=False,
                    configure_logging=False,
                )
            except RuntimeError:
                ray.shutdown()
                ray.init(
                    num_cpus=num_processes,
                    include_dashboard=False,
                    configure_logging=False,
                )

            # Put main information in shared data store
            self_X = ray.put(self.X)
            self_Y = ray.put(self.Y)
            self_cat_vars = ray.put(self.cat_idx)
            self_likelihood = ray.put(self.likelihood)
            if hasattr(self, "Y_stds"):
                self_Y_stds = ray.put(self.Y_stds)
            else:
                self_Y_stds = ray.put(None)

            # Load function
            full_kernel_search_remote = ray.remote(full_kernel_search)

            # Outcomes already searched by an interrupted run
            best = {}
            if checkpoint_dir:
                for feat in i:
                    path = _search_checkpoint_path(checkpoint_dir, feat)
                    if os.path.exists(path):
                        with open(path, "rb") as handle:
                            best[feat] = ray.cloudpickle.load(handle)
                if best:
                    print(f"resuming from {checkpoint_dir}: "
                          f"{len(best)} outcome(s) already searched")

            # Retrieve models, saving each outcome's as soon as it lands
            pending = {
                full_kernel_search_remote.remote(
                    X=self_X,
                    Y=self_Y,
                    kern_list=kernels,
                    cat_vars=self_cat_vars,
                    max_depth=max_depth,
                    early_stopping=early_stopping,
                    prune=prune,
                    keep_all=keep_all,
                    lik=self_likelihood,
                    scale_value=self_Y_stds,
                    metric_diff=metric_diff,
                    num_restart=num_restart,
                    random_seed=random_seed,
                    verbose=verbose,
                    debug=debug,
                    feature_name=feat,
                ): feat
                for feat in i
                if feat not in best
            }
            while pending:
                [ref], _ = ray.wait(list(pending), num_returns=1)
                feat = pending.pop(ref)
                m = ray.get(ref)
                best[feat] = m["models"][m["best_model"]]["model"]
                if checkpoint_dir:
                    path = _search_checkpoint_path(checkpoint_dir, feat)
                    with open(path + ".tmp", "wb") as handle:
                        ray.cloudpickle.dump(best[feat], handle)
                    os.replace(path + ".tmp", path)

            # TODO: Make dictionary of outcomes as lookups
            # self.search_info = {feat: mod for feat, mod in zip(self.out_names, out)}

            # Add models to dictionary and calculate explained values
            for feat in i:
                self.models[feat] = best[feat]
                self.models[feat].get_feature_importances(
                    data=convert_data_to_tensors(
                        self.X.to_numpy(), self.Y[feat].to_numpy().reshape(-1, 1)
                    ),
                    # This legacy stepwise path predates the refit-based
                    # significance work and isn't Ray-parallelized here --
                    # keep it on the pre-existing cheap plug-in behavior
                    # rather than silently inheriting refit=True's cost.
                    refit=False,
                )

            ray.shutdown()

            # Add number of finished models
            c += len(i)

            # Print output
            # if c % 10 == 0 and c > 0:
            prop_done = int(np.round(100 * c / num_feats))
            elapsed_time = np.round((time.time() - start_time) / 60, 1)
            print(
                f"Finished {c} models ({prop_done}%),",
                f"elapsed time: {elapsed_time} minutes",
            )

        return None

    # TODO: Add this functionality to create variance explained barchart
    # of outcomes
    # def plot_variance_explained(self, var_cutoff=0.8, feat=None):
    #
    #     # Subset to models that have feats of interest
    #
    #     # Get percent of variance explained for each component
    #
    #     # Normalize to get the percentage of variance explained
    #
    #     # Plot
    #     f, ax = plt.subplots(figsize=(6, 15))
    #     bp = sns.barplot(
    #         x=[var_explained[x] for x in np.argsort(var_explained)[::-1]],
    #         y=missing_mbx_list[:n_met][np.argsort(var_explained)[::-1]],
    #         color='black',
    #     )
    #     return bp

    def plot_heatmap(
        self,
        var_cutoff=0.8,
        metric_cutoff=None,
        feature_name=None,
        outcomes=None,
        show_vals=True,
        figsize=None,
        cluster=True,
        print_drop_count=False,
        **clustermap_kwargs,
    ):
        """Heatmap of per-component feature importance across outcomes.

        Shows where the model attributes explanatory power -- a magnitude
        question. It deliberately does not encode significance: colour here
        is deviance explained, most components in a saturated kernel are
        never tested at all, and layering a q-value cut on top of
        `var_cutoff` would stack two selections with unrelated
        justifications. Use `permutation_significance` /
        `between_subject_significance` for that, and pass the outcomes they
        select via `outcomes=` if you want the two views combined.

        Parameters
        ----------
        outcomes : list of str, optional
            Restrict to these outcomes (default: all). Lets a caller supply
            a selection made elsewhere -- e.g. the significant set from a
            permutation test -- while keeping the selection logic out of the
            plotting code.

            Note that `var_cutoff` still applies on top of this: it keeps
            only outcomes whose model explains at least that fraction of
            deviance, which is a strong filter (on the iHMP cohort the 0.8
            default keeps 5 of 564). Pass `var_cutoff=0` to plot a curated
            selection exactly as given.
        """
        # Specify output dataframe
        out_info = pd.DataFrame()

        if outcomes is None:
            outcomes = self.out_names
        else:
            unknown = [o for o in outcomes if o not in self.out_names]
            if unknown:
                raise ValueError(
                    f"plot_heatmap: unknown outcome(s) {unknown!r}; "
                    f"expected names from self.out_names."
                )
            if not len(outcomes):
                raise ValueError("plot_heatmap: `outcomes` is empty.")

        # Drop counters
        n_feature_drops = 0
        n_explained_drops = 0

        # Loop through the selected models
        for o in outcomes:

            # Copy model
            m_copy = gpflow.utilities.deepcopy(self.models[o])
            var_explained = m_copy.feature_importances

            # First see if a feature is in each model
            if feature_name is not None:

                # Get index of specified feature
                feature_index = np.where(self.X.columns == feature_name)[0][0]
                # Figure out where it is in the model kernel
                feature_kernel_flags = [
                    str(feature_index) in y
                    for y in [
                        re.findall(r"\[(\d+)\]", x)
                        for x in m_copy.kernel_name.split("+")
                    ]
                ]

                # If this feature is in the selected model then subset model
                if sum(feature_kernel_flags) > 0 and m_copy.kernel.name == "sum":
                    feature_kernel_index = list(np.where(feature_kernel_flags)[0])

                    if len(feature_kernel_index) > 1:
                        new_k = gpflow.kernels.Sum(
                            [m_copy.kernel.kernels[x] for x in feature_kernel_index]
                        )
                    else:
                        new_k = m_copy.kernel.kernels[feature_kernel_index[0]]

                    # Grab the specific explained component + leftovers
                    var_explained = [
                        m_copy.feature_importances[x]
                        for x in (feature_kernel_index + [-1])
                    ]

                    m_copy.kernel = new_k
                    m_copy.update_kernel_name()

                # If this feature doesn't exist in the model then pass
                elif sum(feature_kernel_flags) == 0:
                    n_feature_drops += 1
                    continue

            else:
                feature_index = None

            # Now check to make sure we have explained "enough" variance
            if (1 - var_explained[-1]) < var_cutoff:
                n_explained_drops += 1
                continue

            # Check if metric cutoff is specified and met
            if metric_cutoff is not None:
                if max(var_explained[:-1]) < metric_cutoff:
                    n_explained_drops += 1
                    continue

            # If we are still investigating this feature then save output for ploting
            kname = replace_kernel_variables(m_copy.kernel_name, self.feat_names)

            # Now add this row to our output dataframe
            new_row = pd.DataFrame(
                data=np.array(var_explained[:-1]).reshape(1, -1),
                columns=kname.split("+"),
                index=[o],
            )
            out_info = pd.concat(objs=[out_info, new_row])

        # Fill in missing explained boxes with zero
        out_info.fillna(value=0, inplace=True)

        if print_drop_count:
            if feature_name is not None:
                print(
                    f"Number of models dropped because feature not present: {n_feature_drops}"
                )
            print(
                f"Number of models dropped because of explained threshold not met: {n_explained_drops}"
            )

        # Now plot
        if cluster:
            col_cluster = True
            row_cluster = True
            assert len(out_info.index) > 1, (
                "Not enough models meet criteria (clustermap) requested! "
                f"(N={len(out_info.index)} of {len(outcomes)} outcomes). "
                f"{n_explained_drops} were dropped by var_cutoff={var_cutoff}"
                + (f" / metric_cutoff={metric_cutoff}"
                   if metric_cutoff is not None else "")
                + (f", {n_feature_drops} for lacking feature_name="
                   f"{feature_name!r}" if feature_name is not None else "")
                + ". var_cutoff keeps only outcomes whose model explains at "
                "least that fraction of deviance, and it applies on top of "
                "any `outcomes` you passed -- set var_cutoff=0 to plot a "
                "selection as given."
            )
        else:
            col_cluster = False
            row_cluster = False
            assert len(out_info.index) > 0, (
                "Not enough models meet criteria (heatmap) requested!"
                f" (N={len(out_info.index)})"
            )
        scale_size = 1
        if figsize is None:
            c_unit_h = 0.01
            c_unit_w = 0.01
            c_min_height = 0.1 * c_unit_h + 1
            c_min_width = 0.1 * c_unit_w + 1
            c_char_pad = 0.01
            width = max(c_unit_w * out_info.shape[1], c_min_width)
            width += c_char_pad * max(list(map(len, out_info.index.tolist())))
            height = max(c_unit_h * out_info.shape[0], c_min_height)
            height += c_char_pad * max(list(map(len, out_info.columns.tolist())))
            figsize = (width * scale_size, height * scale_size)

        if "dendrogram_ratio" not in clustermap_kwargs.keys():
            clustermap_kwargs["dendrogram_ratio"] = (0.05, 0.05)
        if "cbar_pos" not in clustermap_kwargs.keys():
            clustermap_kwargs["cbar_pos"] = (0.5, 0.05, 0.2, 0.03)
            clustermap_kwargs["cbar_kws"] = {
                "orientation": "horizontal",
                "use_gridspec": False,
                "label": "Feature importance",
            }
        clm = sns.clustermap(
            out_info.transpose(),
            figsize=figsize,
            annot=show_vals,
            annot_kws={"size": 6 * scale_size},
            robust=True,
            cmap="Greens",
            fmt="g",
            col_cluster=col_cluster,
            row_cluster=row_cluster,
            **clustermap_kwargs,
        )

        ax = clm.ax_heatmap
        # Adjust text for easier reading
        plt.setp(
            ax.xaxis.get_majorticklabels(), rotation=90, horizontalalignment="center"
        )
        plt.setp(ax.yaxis.get_majorticklabels(), rotation=0, horizontalalignment="left")
        # Add text if requested
        if show_vals:
            for t in ax.texts:
                if float(t.get_text()) > 0:
                    t.set_text(t.get_text())
                else:
                    t.set_text("")

        # Set xlabel on the heatmap axes
        ax.set_xlabel("Outcomes", fontweight="bold", fontsize=8 * scale_size)
        ax.set_ylabel("Kernel features", fontweight="bold", fontsize=8 * scale_size)
        ax.get_xaxis().set_tick_params(which="both", labelsize=6 * scale_size)
        ax.get_yaxis().set_tick_params(which="both", labelsize=6 * scale_size)
        # ax.set_title("Feature importance", fontweight='bold', fontsize=9*scale_size, loc='left')
        return clm

    def plot_parts(
        self, out_label, x_axis_label, reverse_transform_axes=False, **kwargs
    ):
        """Plot independent kernel components.

        Parameters
        ----------

        Attributes
        ----------

        """

        pkp = self.models[out_label].plot_parts(
            x_idx=self.feat_names.index(x_axis_label),
            unit_idx=self.unit_idx,
            col_names=self.feat_names,
            lik=self.likelihood,
            categorical_dict=self.categorical_dict,
            data=(self.X.values, self.Y[out_label].values.reshape(-1, 1)),
            **kwargs,
        )

        # Reverse transform if requested
        if reverse_transform_axes is True:
            if hasattr(self, "X_stds"):

                for a in pkp[1].flatten():

                    # Get feature name
                    xlab_name = a.get_xlabel()

                    # # Pass over residual plot for x-axis transform
                    if "fitted" in xlab_name:
                        break

                    ticks_loc = a.get_xticks().tolist()
                    a.xaxis.set_major_locator(mticker.FixedLocator(ticks_loc))
                    a.set_xticklabels(
                        self.reverse_transform(
                            array=ticks_loc, feature_name=xlab_name, input_type="X"
                        )
                    )

            if hasattr(self, "Y_stds"):
                for a in pkp[1].flatten():

                    # Pass over residual plot for x-axis transform
                    if "fitted" in xlab_name:
                        ticks_loc = a.get_xticks().tolist()
                        a.yaxis.set_major_locator(mticker.FixedLocator(ticks_loc))
                        a.set_yticklabels(
                            self.reverse_transform(
                                array=ticks_loc, feature_name=out_label, input_type="Y"
                            )
                        )
                    else:
                        ticks_loc = a.get_yticks().tolist()
                        a.yaxis.set_major_locator(mticker.FixedLocator(ticks_loc))
                        a.set_yticklabels(
                            self.reverse_transform(
                                array=ticks_loc, feature_name=out_label, input_type="Y"
                            )
                        )

        fig, axes = pkp[0], pkp[1]

        # Drop grid slots plot_parts left unused. An unused axes still draws
        # its frame, so it reads as a panel whose content failed to render
        # rather than as spare grid -- a 5-component model on a 4-column grid
        # showed three of them.
        for ax in list(np.asarray(axes).flatten()):
            if not (ax.has_data() or ax.get_title()):
                if ax in fig.axes:
                    fig.delaxes(ax)

        # Annotate each component with its q-value, when one exists. Without
        # this a panel shows deviance explained and log_bf but nothing about
        # significance, and those two can point the opposite way: a component
        # can draw a compelling curve at DE=8.5% that a third of permutations
        # reproduce. Components with no permutation result get no line at all
        # rather than a placeholder, so output is unchanged for anyone who
        # has not run permutation_significance.
        perm = getattr(self, "permutation_results", None)
        if perm is not None and len(perm):
            sub = perm[perm["metabolite"] == out_label]
            lut = {(r.kernel_type, r.covariate): r.q_value
                   for r in sub.itertuples()}
            for ax in np.asarray(axes).flatten():
                m = re.match(r"^(\w+)\[(\w+)\]", ax.get_title())
                if m is None:
                    continue
                q = lut.get((m.group(1), m.group(2)))
                if q is None:
                    continue
                ax.set_title(ax.get_title() + f"\nq={q:.3g}"
                             + ("  SIGNIFICANT" if q <= 0.10 else ""))

        return pkp

    def plot_feature_metrics(
        self,
        feature_name,
        print_drop_count=False,
        return_df=False,
        top_n=None,
        min_total_explained=0.8,
    ):

        # Drop counters
        n_feature_drops = 0
        n_explained_drops = 0

        out_names_list = []
        out_values_list = []

        # Loop through all models
        for o in self.out_names:
            # print(f"{o=}")

            # Copy model
            m_copy = gpflow.utilities.deepcopy(self.models[o])
            var_explained = m_copy.feature_importances

            if 1 - var_explained[-1] < min_total_explained:
                continue

            # First see if a feature is in each model
            if feature_name is not None:

                # Get index of specified feature
                feature_index = np.where(self.X.columns == feature_name)[0][0]
                # Figure out where it is in the model kernel
                feature_kernel_flags = [
                    str(feature_index) in y
                    for y in [
                        re.findall(r"\[(\d+)\]", x)
                        for x in m_copy.kernel_name.split("+")
                    ]
                ]
                # print(f"{feature_index=}, {feature_kernel_flags=}")

                # If this feature is in the selected model and the model has other compon
                if sum(feature_kernel_flags) > 0:
                    out_values_list.append(
                        max(
                            np.array(m_copy.feature_importances[:-1])[
                                np.array(feature_kernel_flags)
                            ]
                        )
                    )
                    out_names_list.append(o)

                # If this feature doesn't exist in the model then pass
                elif sum(feature_kernel_flags) == 0:
                    n_feature_drops += 1
                    # Don't need to check variance explained anymore
                    continue
            else:
                feature_index = None

        if print_drop_count:
            if feature_name is not None:
                print(
                    f"Number of models dropped because feature not present: {n_feature_drops}"
                )
            print(
                f"Number of models dropped because of explained threshold not met: {n_explained_drops}"
            )

        # Order output
        metric_df = pd.DataFrame(
            data={"name": out_names_list, "metric": out_values_list}
        ).sort_values("metric", ascending=False)

        # Truncate output
        if top_n is not None:
            metric_df = metric_df.head(top_n)

        if return_df:
            return metric_df
        else:
            # Plot
            p = sns.barplot(data=metric_df, y="name", x="metric")
            return p

    def get_significance_table(self, include_significance=True):
        """Flatten every metabolite's per-component log_bf and marginal
        deviance-explained into one long DataFrame, with the kernel type,
        covariate name, and a `stratum` label (= "kernel_type:covariate").

        `stratum` is the unit significance is assessed within: squared_
        exponential and lin components for the same covariate have different
        null distributions, so pooling them is wrong for both (frozen
        decision 4). Pass it as `groups=` to any stratified procedure, or
        join this table to `GPSearch.permutation_significance`'s output on
        (metabolite, kernel_type, covariate).

        Significance is not computed here -- it comes from
        `permutation_significance`, which builds its own null rather than
        assuming one for log_bf. If that has been run on this object, its
        p/q-values are joined on by default so callers do not have to merge
        by hand; components outside the covariates it tested get NaN, which
        is the honest value (they were never tested, and are not the same as
        tested-and-not-significant).

        Parameters
        ----------
        include_significance : bool
            Join `self.permutation_results` (default). Raises if they are
            absent rather than quietly returning a table with no p/q
            columns -- that silence surfaced later as a bare
            ``KeyError: 'q_value'`` in downstream code. Set False for
            evidence and magnitude alone.

        Returns
        -------
        pd.DataFrame with columns: metabolite, kernel_type, covariate,
        log_bf, deviance_explained, stratum, and -- when permutation results
        are available -- p_value, q_value, null_centre, null_sd, n_draws.
        One row per additive kernel component per metabolite (the trailing
        leftover-noise entry in feature_importance_detail, which has no
        covariate label, is excluded).
        """
        rows = []
        for name, model in self.models.items():
            kernel_types, cov_names = _component_covariate_names(
                model.kernel_name, self.feat_names
            )
            detail = getattr(model, "feature_importance_detail", None)
            if detail is None:
                raise ValueError(
                    f"get_significance_table: model {name!r} has no "
                    "feature_importance_detail -- call "
                    "get_feature_importances(refit=True) on it first "
                    "(refit=False and never-called models don't populate "
                    "the per-component detail this method needs)."
                )
            for kernel_type, cov_name, comp in (
                zip(kernel_types, cov_names, detail[:-1])
            ):
                if comp["log_bf"] is None or not np.isfinite(comp["log_bf"]):
                    continue
                rows.append({
                    "metabolite": name,
                    "kernel_type": kernel_type,
                    "covariate": cov_name,
                    "log_bf": comp["log_bf"],
                    "deviance_explained": comp["deviance_explained"],
                    "stratum": f"{kernel_type}:{cov_name}",
                })
        table = pd.DataFrame(rows)

        perm = getattr(self, "permutation_results", None)
        if include_significance:
            if perm is None or not len(perm):
                raise ValueError(
                    "get_significance_table: include_significance=True but "
                    "no permutation results are attached to this object.\n"
                    "Significance is NOT stored on the fitted model and is "
                    "NOT restored by unpickling one -- re-loading a saved "
                    "GPSearch discards it, which is the usual cause here.\n"
                    "Fix: run GPSearch.permutation_significance(...) and "
                    "assign its output to `.permutation_results`, or assign "
                    "a saved run read back from CSV.\n"
                    "Pass include_significance=False for evidence and "
                    "magnitude alone."
                )
            cols = [c for c in ("p_value", "q_value", "null_centre",
                                "null_sd", "n_draws") if c in perm.columns]
            table = table.merge(
                perm[["metabolite", "kernel_type", "covariate"] + cols],
                on=["metabolite", "kernel_type", "covariate"], how="left",
            )
        return table

    def permutation_significance(
        self,
        covariates,
        B0=10,
        B1=None,
        q_target=0.05,
        B1_min=100,
        B1_max=500,
        random_seed=9102,
        checkpoint_path=None,
        resume=True,
        num_processes=None,
        ray_dashboard=False,
        ray_logging=False,
        verbose=True,
    ):
        """Permutation significance for each kernel component of `covariates`.

        Each covariate is permuted at the level its variance lives at (see
        `permute_covariate`): values shuffled inside each unit for a
        covariate that varies within units, or the unit-level value shuffled
        across units for one that is constant within them. The drop-one
        `log_bf` is then recomputed on the permuted data exactly as on the
        real data -- the observed statistic is itself recomputed through this
        same path rather than read from `feature_importance_detail`, so
        optimizer and ELBO idiosyncrasies occur on both sides and cancel in
        the ranking.

        For a covariate that varies within units this tests the WITHIN-unit
        association. Between-unit structure is preserved by the shuffle, so
        it sits in the observed statistic and in every null draw alike: it
        can neither manufacture a hit nor be credited as one. A covariate
        holding much of its variance between units is therefore only
        partially covered, and a warning is emitted.

        A product component (e.g. treat x time) is tested under the
        permutation of each covariate it contains, in its own stratum per
        covariate. Permuting one factor also removes that factor's main
        effect, so the null is "the covariate plays no role", not "no
        interaction beyond the main effects": a rejection shows the covariate
        contributes through that component, not effect modification as such.

        Draws are allocated adaptively. Every component gets `B0` screening
        draws; only those whose null is non-degenerate, or whose observed
        value sits above a degenerate one, are topped up to `B1`. A component
        that collapses under every permutation AND on the real data has a
        point-mass null with the observed value on it, so more draws cannot
        change its p-value -- in simulation that was ~60% of components, and
        skipping them cut the work by roughly the same fraction. An observed
        value above a point-mass null has p = 1/(1 + n draws), so it is
        topped up like any live component.

        Parameters
        ----------
        covariates : list of str
            Covariate names (columns of X) to test.
        B0, B1 : int
            Screening and topped-up permutation counts.
        random_seed : int
            Base seed; each (component, draw) gets a deterministic offset.
        checkpoint_path : str, optional
            Append completed draws here as they land, rather than only at the
            end. Strongly recommended: a full run takes tens of hours, and
            without this an interruption forfeits all of it.
        resume : bool
            If True (default) and `checkpoint_path` exists, reload it and
            queue only the draws it is missing. Seeds are a deterministic
            function of (metabolite, covariate, draw) and `random_seed`, so a
            resumed draw is identical to the one it replaces -- resuming does
            not perturb the null. Screening draws in particular are reusable
            across runs over the same covariates and seed.

        Returns
        -------
        pd.DataFrame with one row per (metabolite, kernel_type, covariate):
        log_bf, null_centre, null_sd, n_draws, p_value, q_value, stratum.
        Also stored as `self.permutation_results`, and the raw draws as
        `self.permutation_draws` so diagnostics never need a re-run.
        """
        # Fail now, not in ~23 h. calc_permutation_pvalues imports
        # statsmodels lazily at the very END of this method, so a missing
        # install would surface only after every draw had been computed.
        try:
            import statsmodels.api  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "permutation_significance needs statsmodels (the conditional "
                "quantile regression in calc_permutation_pvalues uses "
                "QuantReg), and it is not importable. Install it before "
                "starting -- the p-value step runs only after every "
                "permutation draw, so this would otherwise fail at the very "
                "end of a run that takes hours."
            ) from exc

        names = list(self.models.keys())
        if not names:
            raise ValueError("permutation_significance: no fitted models")

        prior = pd.DataFrame(columns=["metabolite", "covariate", "kernel_type",
                                      "kernel_idx", "draw", "log_bf"])
        done_keys = set()
        if resume and checkpoint_path and os.path.exists(checkpoint_path):
            prior = pd.read_csv(checkpoint_path)
            # A kill during the final append can leave a truncated line, which
            # parses as a row with NaNs. Drop those outright -- otherwise they
            # enter done_keys as bogus entries and (because groupby drops NaN
            # keys) slip past the completeness check below.
            n_raw = len(prior)
            prior = prior.dropna(
                subset=["metabolite", "covariate", "draw", "log_bf"]
            ).reset_index(drop=True)
            n_torn = n_raw - len(prior)
            # A checkpoint written before non-finite draws failed (TODO A2)
            # can hold inf. Drop those rows too: the partial-draw check below
            # then re-queues their draws.
            finite = np.isfinite(prior["log_bf"].astype(float))
            n_nonfinite = int((~finite).sum())
            prior = prior[finite].reset_index(drop=True)
            prior["draw"] = prior["draw"].astype(int)
            # A re-queued draw is appended whole, beside its rows already on
            # disk, and would otherwise count twice on the next resume. A
            # resumed draw is identical to the one it replaces: keep one row
            # per component and draw.
            n_kept = len(prior)
            prior = prior.drop_duplicates(
                ["metabolite", "covariate", "kernel_idx", "draw"], keep="last"
            ).reset_index(drop=True)
            n_dup = n_kept - len(prior)
            # Keep only the covariates being tested now. A checkpoint is
            # shared across runs, so it can hold covariates this call does not
            # target -- topping up one covariate from a full run is the normal
            # case. Their rows are irrelevant here (and the completeness check
            # below has no `targets` entry for them). The file itself is only
            # ever appended to, so their draws stay on disk.
            # Scope to BOTH axes of this call, not just covariates: a run
            # over a subset of metabolites would otherwise compute its top-up
            # set from metabolites it does not hold, and names.index() on one
            # of them raises.
            prior = prior[
                prior["covariate"].isin(covariates)
                & prior["metabolite"].isin(names)
            ].reset_index(drop=True)
            done_keys = set(
                zip(prior["metabolite"], prior["covariate"], prior["draw"])
            )
            if verbose:
                other = n_raw - n_torn - n_nonfinite - n_dup - len(prior)
                print(f"resuming from {checkpoint_path}: {len(prior)} rows, "
                      f"{len(done_keys)} draws already complete"
                      + (f"; {n_torn} truncated row(s) dropped" if n_torn else "")
                      + (f"; {n_nonfinite} non-finite row(s) dropped"
                         if n_nonfinite else "")
                      + (f"; {n_dup} duplicate row(s) dropped" if n_dup else "")
                      + (f"; {other} row(s) outside this run's scope ignored"
                         if other else ""))
        kernel_types, cov_names = _component_covariate_names(
            self.models[names[0]].kernel_name, self.feat_names
        )
        unit_ids = self.X.iloc[:, self.unit_idx].to_numpy()

        targets = {}
        for cov in covariates:
            if cov not in self.feat_names:
                raise ValueError(f"unknown covariate {cov!r}")
            # Every component that reads the covariate, products included:
            # the permutation scrambles the column for all of them at once
            idxs = [i for i, c in enumerate(cov_names) if cov in c.split("*")]
            if not idxs:
                raise ValueError(f"covariate {cov!r} has no kernel components")
            targets[cov] = idxs
            frac = calc_between_unit_fraction(
                self.X[cov].to_numpy(), unit_ids
            )
            varies = any(
                np.ptp(self.X[cov].to_numpy()[unit_ids == u]) > 0
                for u in np.unique(unit_ids)
            )
            if verbose:
                print(f"{cov}: components {idxs} "
                      f"({[kernel_types[i] for i in idxs]}), "
                      f"between-unit variance fraction {frac:.2f}")
            if varies and frac > 1 / 3:
                warnings.warn(
                    f"{cov}: {frac:.0%} of its variance is between-unit, but "
                    "it varies within units so the within-unit test is used. "
                    "That component of its variation is NOT covered -- a "
                    "non-significant result understates the covariate. "
                    "(At ~100% between-unit, e.g. baseline age recorded at "
                    "each visit, the within-unit test is uninformative.)"
                )

        if done_keys:
            # A draw writes one row per kernel component of its covariate, and
            # a kill mid-append can leave a group short. Re-queue any such
            # group rather than resuming on a truncated draw.
            counts = prior.groupby(["metabolite", "covariate", "draw"]).size()
            partial = {k for k, n in counts.items()
                       if n < len(targets[k[1]])}
            if partial:
                keep = ~prior.set_index(
                    ["metabolite", "covariate", "draw"]).index.isin(partial)
                prior = prior[keep].reset_index(drop=True)
                done_keys -= partial
                if verbose:
                    print(f"  discarded {len(partial)} incomplete draw(s) "
                          "from the checkpoint")

        try:
            ray.init(num_cpus=num_processes, include_dashboard=ray_dashboard,
                     configure_logging=ray_logging)
        except RuntimeError:
            ray.shutdown()
            ray.init(num_cpus=num_processes, include_dashboard=ray_dashboard,
                     configure_logging=ray_logging)

        X_ref = ray.put(self.X.to_numpy())
        unit_ref = ray.put(unit_ids)
        model_refs = {n: ray.put(self.models[n]) for n in names}
        y_refs = {n: ray.put(self.Y[n].to_numpy()) for n in names}

        def _launch(items):
            futs = []
            for name, cov, b in items:
                mi = names.index(name)
                seed = (None if b < 0 else
                        random_seed + 100003 * mi
                        + 7919 * covariates.index(cov) + b)
                futs.append((name, cov, b, _permutation_draw_remote.remote(
                    model_refs[name], X_ref, y_refs[name], unit_ref,
                    self.feat_names.index(cov), targets[cov], seed)))
            return futs

        def _collect(futs, label):
            if verbose:
                print(f"{len(futs)} {label} draws queued")
            rows, n_fail, done_n = [], 0, 0
            pending = [f[3] for f in futs]
            meta = {f[3]: f[:3] for f in futs}
            t0 = time.time()
            while pending:
                done, pending = ray.wait(
                    pending, num_returns=min(100, len(pending)))
                batch = []
                for ref in done:
                    name, cov, b = meta[ref]
                    res, err = ray.get(ref)
                    done_n += 1
                    if err is not None:
                        n_fail += 1
                        continue
                    for idx, val in res.items():
                        batch.append({
                            "metabolite": name, "covariate": cov,
                            "kernel_type": kernel_types[idx],
                            "kernel_idx": idx, "draw": b, "log_bf": val,
                        })
                rows.extend(batch)
                if checkpoint_path and batch:
                    # Flush every batch: a run of this length that persists
                    # nothing until the end forfeits everything if it is
                    # interrupted, and re-screening alone costs ~10 hours.
                    header = not os.path.exists(checkpoint_path)
                    pd.DataFrame(batch).to_csv(
                        checkpoint_path, mode="a", header=header, index=False)
                if verbose:
                    el = time.time() - t0
                    print(f"  {done_n}/{len(futs)} ({el/60:.1f} min, "
                          f"{el/max(done_n,1):.2f} s/draw, {n_fail} failed)",
                          flush=True)
            return pd.DataFrame(rows)

        def _todo(items):
            """Drop (metabolite, covariate, draw) triples already on disk."""
            return [it for it in items if it not in done_keys]

        screen = [(n, c, b) for c in covariates for n in names
                  for b in range(-1, B0)]
        todo = _todo(screen)
        if verbose and len(todo) < len(screen):
            print(f"resuming: {len(screen) - len(todo)} of {len(screen)} "
                  "screening draws already done")
        new = _collect(_launch(todo), "screening") if todo else None
        parts = [d for d in (prior, new) if d is not None and len(d)]
        draws = pd.concat(parts, ignore_index=True) if parts else prior

        keys = ["metabolite", "covariate", "kernel_type"]
        null = draws[draws.draw >= 0].groupby(keys)["log_bf"]
        sd = null.std()
        # A collapsed null with the observed value ABOVE it is not settled:
        # its p-value is 1/(1 + n draws), so it needs the top-up as well.
        # (Same tie tolerance as calc_permutation_pvalues.)
        excess = (draws[draws.draw == -1].groupby(keys)["log_bf"].max()
                  - null.median())
        need = sorted({(m, c) for (m, c, k), v in sd.items()
                       if pd.notna(v)
                       and (v >= 1e-6 or excess.get((m, c, k), 0) > 1e-3)})

        # How many draws the top-up needs is a function of how many survived
        # the screen, which is only knowable now -- so derive it rather than
        # make the caller guess. The finest p obtainable is 1/N over the
        # pooled live draws, and BH's rank-1 threshold is q/m, so
        #
        #     B1  >=  (m / n_live) / q_target
        #
        # Draws are pooled, so each live component's draws serve every other
        # one: the more that survive, the fewer each needs. m/n_live is a
        # degeneracy multiplier, and it is what made two covariates in the
        # same study need different budgets (hbi 2.0x, time_from_max 4.4x).
        #
        # Per COVARIATE rather than per stratum, because one draw yields
        # log_bf for every kernel type of that covariate at once.
        #
        # Clipped below by B1_min because the resolution requirement says
        # nothing about how stably each component's own null SD is estimated
        # -- that is a separate failure mode (FINDINGS 27), where B=60 was
        # unbiased but noisy enough to flip a call. Clipped above by B1_max
        # so a stratum where almost everything collapsed cannot demand an
        # unbounded run.
        B1_by_cov = {}
        for c in covariates:
            live_c = len({m_ for (m_, c_) in need if c_ == c})
            if B1 is not None:
                B1_by_cov[c] = B1
            else:
                req = int(np.ceil((len(names) / max(live_c, 1)) / q_target))
                B1_by_cov[c] = int(np.clip(req, B1_min, B1_max))
                if verbose:
                    print(f"  {c}: {live_c} live of {len(names)} -> "
                          f"resolution wants B1>={req} at q={q_target}"
                          f"; using {B1_by_cov[c]}"
                          + (" (B1_min floor)" if req < B1_min else "")
                          + (" (B1_max cap -- q_target NOT reachable)"
                             if req > B1_max else ""))
        if verbose:
            print(f"topping up {len(need)} of {len(names)*len(covariates)} "
                  f"components with a non-degenerate null to "
                  f"B={ {c: B1_by_cov[c] for c in covariates} }")
        if need:
            top = _todo([(m, c, b) for (m, c) in need
                         for b in range(B0, B1_by_cov[c])])
            if verbose and not top:
                print("resuming: all top-up draws already done")
            if top:
                draws = pd.concat([draws, _collect(_launch(top), "top-up")],
                                  ignore_index=True)
        ray.shutdown()
        self.permutation_draws = draws

        # A failed observed draw (an error, or a non-finite refit) leaves its
        # components with no statistic to test. Say so rather than letting
        # them drop out of the results unnoticed.
        has_obs = set(zip(draws.loc[draws.draw == -1, "metabolite"],
                          draws.loc[draws.draw == -1, "covariate"]))
        untestable = [(m, c) for c in covariates for m in names
                      if (m, c) not in has_obs]
        if untestable:
            warnings.warn(
                f"permutation_significance: {len(untestable)} (outcome, "
                "covariate) pair(s) have no observed statistic -- the refit "
                "on the real data failed or was non-finite -- so their "
                f"components get no p-value: {untestable[:10]}"
                + (" ..." if len(untestable) > 10 else ""))
        # Likewise an observed statistic whose every null draw failed
        has_null = set(zip(draws.loc[draws.draw >= 0, "metabolite"],
                           draws.loc[draws.draw >= 0, "covariate"]))
        no_null = sorted(has_obs - has_null)
        if no_null:
            warnings.warn(
                f"permutation_significance: {len(no_null)} (outcome, "
                "covariate) pair(s) have an observed statistic but no null "
                "draw -- every permuted refit failed or was non-finite -- so "
                f"their components get no p-value: {no_null[:10]}"
                + (" ..." if len(no_null) > 10 else ""))

        out = []
        for (cov, kt), g in draws.groupby(["covariate", "kernel_type"]):
            obs = g[g.draw == -1].set_index("metabolite")["log_bf"].to_dict()
            nul = {m: v["log_bf"].to_numpy()
                   for m, v in g[g.draw >= 0].groupby("metabolite")}
            if not any(m in nul for m in obs):
                continue
            res = calc_permutation_pvalues(obs, nul)
            res["q_value"] = calc_bh_qvalues(res["p_value"].to_numpy())
            res = res.reset_index().rename(columns={"key": "metabolite"})
            res["covariate"], res["kernel_type"] = cov, kt
            res["stratum"] = f"{kt}:{cov}"
            res["log_bf"] = res["metabolite"].map(obs)
            out.append(res)

        # Nothing testable (every observed or null refit failed): an empty
        # table, after the warnings above, rather than a crash
        results = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
            columns=["metabolite", "p_value", "null_centre", "null_sd", "n_draws",
                     "q_value", "covariate", "kernel_type", "stratum", "log_bf"])

        # Warn when the permutation budget is too coarse for BH to work.
        # The finest p obtainable is 1/N over the pooled non-degenerate
        # draws. If that floor sits ABOVE BH's rank-1 threshold (q/m) then
        # the most extreme test in the stratum cannot be rejected however
        # extreme it is, and the budget -- not the data -- is deciding.
        #
        # Being merely TIED at the floor is a different, milder condition:
        # those tests are genuinely more extreme than every pooled draw, so
        # the answer is right but they cannot be ranked against each other.
        # Reported separately, because conflating the two cries wolf: at
        # B1=60 lin:hbi had 85 tests tied at the floor while its floor
        # (6e-05) still cleared BH's threshold (8.9e-05) comfortably.
        # lin:time_from_max did NOT clear it, and is exactly the stratum
        # where doubling B1 later moved a hit from q=0.009 to q=1.00
        # (FINDINGS 27).
        Q_REF = 0.05
        for stratum, g in results.groupby("stratum"):
            live = g[g["null_sd"] > 1e-6]
            if not len(live):
                continue
            pooled = int(live["n_draws"].sum())
            floor = 1.0 / max(pooled, 1)
            bh_rank1 = Q_REF / len(g)
            n_tied = int((g["p_value"] <= floor * 1.01).sum())
            if floor > bh_rank1:
                need = int(np.ceil(len(g) / (Q_REF * len(live))))
                warnings.warn(
                    f"{stratum}: permutation budget too coarse for "
                    f"q={Q_REF}. Finest attainable p is {floor:.2g} but BH "
                    f"needs {bh_rank1:.2g} to reject the top-ranked test; "
                    f"the budget is deciding, not the data. B1="
                    f"{B1_by_cov.get(stratum.split(':')[1], B1)} gave "
                    f"{pooled:,} pooled draws over {len(live)} live tests; "
                    f"B1>={need} is required. Raise B1 and re-run with "
                    "resume=True to top up.",
                    stacklevel=2,
                )
            elif n_tied > 1:
                warnings.warn(
                    f"{stratum}: {n_tied} tests are tied at the resolution "
                    f"floor p={floor:.2g} (their observed statistic beats "
                    "every pooled draw). Their q-values are bounds and they "
                    "cannot be ranked against one another; raise B1 to "
                    "separate them. BH itself is unaffected -- the floor "
                    f"({floor:.2g}) clears its threshold ({bh_rank1:.2g}).",
                    stacklevel=2,
                )

        self.permutation_results = results
        return results

    def between_subject_significance(
        self,
        covariates,
        n_permutations=20000,
        random_seed=9102,
        resid_type="pearson",
        num_processes=None,
        ray_dashboard=False,
        ray_logging=False,
        verbose=True,
        drop_unit_components=True,
    ):
        """Subject-level significance -- the complement to
        `permutation_significance`.

        A within-unit permutation preserves each unit's own covariate values,
        so between-unit association sits in the null on both sides of the
        comparison and can neither create a hit nor be credited as one. For a
        covariate carrying much of its variance between units (see
        `calc_between_unit_fraction`; hbi is 41% in the iHMP cohort,
        time_from_max 47%) that leaves a real share of its variation
        untested. This covers it.

        Per (outcome, covariate):
          1. refit with ALL of that covariate's kernel components dropped,
             and every unit-specific component too, so the residuals retain
             whatever the rest of the model cannot explain -- including any
             covariate signal, which is the point (a unit term left in would
             absorb it)
          2. reduce each unit to two numbers: mean covariate, mean residual
          3. Spearman correlation across units (rank-based, since a clinical
             index is typically bounded and discrete -- hbi has 14 distinct
             values and skew +2.03)
          4. permute the unit-level covariate means and recompute
          5. empirical p, then Benjamini-Hochberg within each covariate

        Exact and design-agnostic: each unit contributes exactly ONE number,
        so units are freely exchangeable under the null however many
        observations each has. It is the move OmicsLonDA makes with a
        subject-level group label, applied to a continuous value.

        Cost is one refit per (outcome, covariate). The permutation itself is
        arithmetic -- Spearman is Pearson on ranks, so permuting the unit
        means just permutes their ranks and every draw is one matrix product.

        Parameters
        ----------
        covariates : list of str
            Covariate names to test.
        n_permutations : int
            Must satisfy n >= m/q for Benjamini-Hochberg to be able to reject
            at rank 1 (m outcomes, level q); at m=564 and q=0.05 that is
            11,280. The default is deliberately generous because these draws
            cost almost nothing -- an earlier version used 200 and floored
            every p-value at 5e-3, 56x above the threshold, reporting a
            meaningless zero.
        drop_unit_components : bool
            True (default) drops every component involving the covariate or
            the unit column, interactions included, as step 1 describes.
            False drops only the components labelled exactly as the
            covariate -- the earlier behaviour, kept so results can be
            compared. It leaves the unit kernel in the refit, which absorbs
            part of each unit's mean, shrinking it by a factor that depends
            on the unit's number of observations; with unequal counts that
            reorders the units and costs power (validity is unaffected).

        Returns
        -------
        pd.DataFrame with one row per (outcome, covariate): spearman_abs,
        p_value, q_value, n_units. Also stored as
        `self.between_subject_results`.
        """
        names = list(self.models.keys())
        if not names:
            raise ValueError("between_subject_significance: no fitted models")
        kernel_types, cov_names = _component_covariate_names(
            self.models[names[0]].kernel_name, self.feat_names
        )
        X = self.X.to_numpy()
        unit_ids = X[:, self.unit_idx]
        units = np.unique(unit_ids)

        unit_name = self.feat_names[self.unit_idx]
        targets = {}
        for cov in covariates:
            if cov not in self.feat_names:
                raise ValueError(f"unknown covariate {cov!r}")
            idxs = _between_subject_drop_idx(
                cov_names, cov, unit_name, drop_unit_components)
            if not idxs:
                raise ValueError(f"covariate {cov!r} has no kernel components")
            targets[cov] = idxs
            if verbose:
                print(f"{cov}: dropping components {idxs} "
                      f"({[kernel_types[i] for i in idxs]}) to build residuals")

        floor = n_permutations + 1
        if verbose:
            print(f"{len(units)} units; p-value floor 1/{floor} = "
                  f"{1 / floor:.2g} (BH rank-1 at q=0.05 needs "
                  f"{0.05 / len(names):.2g})")

        try:
            ray.init(num_cpus=num_processes, include_dashboard=ray_dashboard,
                     configure_logging=ray_logging)
        except RuntimeError:
            ray.shutdown()
            ray.init(num_cpus=num_processes, include_dashboard=ray_dashboard,
                     configure_logging=ray_logging)
        X_ref = ray.put(X)
        jobs = []
        for cov in covariates:
            for n in names:
                jobs.append((n, cov, _subject_residuals_remote.remote(
                    ray.put(self.models[n]), X_ref,
                    ray.put(self.Y[n].to_numpy()), targets[cov], resid_type)))

        if verbose:
            print(f"\n{len(jobs)} refits queued "
                  f"({len(names)} outcomes x {len(covariates)} covariates)")
        t0 = time.time()
        resid, n_fail, done = {}, 0, 0
        pending = [j[2] for j in jobs]
        meta = {j[2]: j[:2] for j in jobs}
        while pending:
            ready, pending = ray.wait(
                pending, num_returns=min(100, len(pending)))
            for ref in ready:
                res, err = ray.get(ref)
                done += 1
                if err is None:
                    resid[meta[ref]] = res
                else:
                    n_fail += 1
            if verbose:
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} ({el/60:.1f} min, "
                      f"{n_fail} failed)", flush=True)
        ray.shutdown()

        rng = np.random.default_rng(random_seed)
        rows = []
        for cov in covariates:
            ci = self.feat_names.index(cov)
            cov_mean = np.array([X[unit_ids == u, ci].mean() for u in units])
            # The unit-level covariate means are the same vector for every
            # outcome, so one permutation set serves all of them.
            rc = rankdata(cov_mean)
            rc = (rc - rc.mean()) / np.linalg.norm(rc - rc.mean())
            perms = np.array([rng.permutation(rc)
                              for _ in range(n_permutations)])
            for n in names:
                r = resid.get((n, cov))
                if r is None:
                    continue
                y_mean = np.array([r[unit_ids == u].mean() for u in units])
                ry = rankdata(y_mean)
                denom = np.linalg.norm(ry - ry.mean())
                if denom == 0:          # residuals tied across every unit
                    continue
                ry = (ry - ry.mean()) / denom
                obs = abs(float(rc @ ry))
                null = np.abs(perms @ ry)
                rows.append({
                    "metabolite": n, "covariate": cov,
                    "spearman_abs": obs, "n_units": len(units),
                    "p_value": (1 + int(np.sum(null >= obs))) / (1 + len(null)),
                })

        results = pd.DataFrame(rows)
        for cov, g in results.groupby("covariate"):
            results.loc[g.index, "q_value"] = calc_bh_qvalues(
                g["p_value"].to_numpy())
        self.between_subject_results = results
        return results

    def plot_marginal(
        self,
        out_label,
        x_axis_label,
        unit_label=None,
        num_funs=10,
        ax=None,
        plot_points=True,
        reverse_transform_axes=False,
        **kwargs,
    ):
        # Pull off specific model from trained models
        m = self.models[out_label]

        # Also get index of x axis variable
        x_idx = self.feat_names.index(x_axis_label)
        y_idx = self.out_names.index(out_label)

        # if self.model_selection_type == "penalized":
        gpf = m.plot_functions(
            data=convert_data_to_tensors(
                self.X.to_numpy(), self.Y[out_label].to_numpy().reshape(-1, 1)
            ),
            x_idx=x_idx,
            col_names=self.feat_names,
            unit_idx=self.unit_idx,
            unit_label=unit_label,
            num_funs=num_funs,
            ax=ax,
            plot_points=plot_points,
            **kwargs,
        )

        # Reverse transform if requested
        if reverse_transform_axes is True:
            if hasattr(self, "X_stds"):

                # for a in gpf[1].flatten():

                # Get feature name
                xlab_name = gpf.get_xlabel()

                # # Pass over residual plot for x-axis transform
                # if "fitted" in xlab_name:
                #     break

                ticks_loc = gpf.get_xticks().tolist()
                gpf.xaxis.set_major_locator(mticker.FixedLocator(ticks_loc))
                gpf.set_xticklabels(
                    self.reverse_transform(
                        array=ticks_loc, feature_name=xlab_name, input_type="X"
                    )
                )

            if hasattr(self, "Y_stds"):
                # for a in gpf[1].flatten():

                # # Pass over residual plot for x-axis transform
                # if "fitted" in xlab_name:
                #     ticks_loc = a.get_xticks().tolist()
                #     a.yaxis.set_major_locator(mticker.FixedLocator(ticks_loc))
                #     a.set_yticklabels(
                #         self.reverse_transform(
                #             array=ticks_loc,
                #             feature_name=out_label,
                #             input_type="Y"
                #         )
                #     )
                # else:
                ticks_loc = gpf.get_yticks().tolist()
                gpf.yaxis.set_major_locator(mticker.FixedLocator(ticks_loc))
                gpf.set_yticklabels(
                    self.reverse_transform(
                        array=ticks_loc, feature_name=out_label, input_type="Y"
                    )
                )

        return gpf

    def reverse_transform(
        self, array, feature_name=None, input_type="X", round_digits=1
    ):
        """Return input values on original scale."""

        if input_type == "X":
            assert hasattr(self, "X_stds"), "Standardize_X wasn't called in GPSearch()"

            if feature_name is None:
                scale_vals = self.X_stds.values
                shift_vals = self.X_means.values
            else:
                scale_vals = self.X_stds[feature_name]
                shift_vals = self.X_means[feature_name]

        elif input_type == "Y":
            assert hasattr(self, "Y_stds"), "Y_transform wasn't called in GPSearch()"

            if feature_name is None:
                scale_vals = self.Y_stds.values
            else:
                scale_vals = self.Y_stds[feature_name]

            if hasattr(self, "Y_means"):
                if feature_name is None:
                    shift_vals = self.Y_means.values
                else:
                    shift_vals = self.Y_means[feature_name]
            else:
                shift_vals = np.zeros_like(scale_vals)
        else:
            raise ValueError("Unknown type requested for transform!")

        # Perform transformation
        array_transformed = np.round(
            scale_vals * np.array(array) + shift_vals, decimals=round_digits
        )

        return array_transformed

    def plot_latent_processes(self, X_df=None, figsize=(12, 4), top_n_weights=20):
        """
        Plots latent processes and their mixing weights for a fitted multioutput model.

        Parameters
        - `X_df`: pandas.DataFrame, optional design dataframe to use for plotting.
          If None, `self.X_original` (if available) or `self.X` is used.
        - `figsize`: tuple passed to matplotlib for figure sizing.
        """
        if not hasattr(self, "models") or "multioutput" not in self.models:
            raise ValueError(
                "self.models['multioutput'] not found. Run self.multioutput_penalized_optimization(...) first."
            )
        model = self.models["multioutput"]

        W = model.kernel.W.numpy()
        num_outputs, num_latents = W.shape
        output_names = (
            self.out_names
            if hasattr(self, "out_names")
            else [f"Out {i}" for i in range(num_outputs)]
        )

        # prefer original (unscaled) X for axis labels and reference point
        ref_point_original = (
            self.X_original.median() if hasattr(self, "X_original") else self.X.median()
        )

        for i in range(num_latents):
            fig, axes = plt.subplots(
                1, 2, figsize=figsize, gridspec_kw={"width_ratios": [2.5, 1]}
            )
            ax_proc, ax_w = axes

            kernel_i = model.kernel.kernels[i]

            # --- Plotting based on kernel type ---
            is_product = isinstance(kernel_i, Product)
            is_categorical = isinstance(kernel_i, Categorical) or (
                hasattr(kernel_i, "base_kernel")
                and isinstance(kernel_i.base_kernel, Categorical)
            )

            if is_product:
                # --- Interaction Term Plot ---
                k1, k2 = kernel_i.kernels

                # Identify which kernel is categorical and which is continuous
                cat_kernel = (
                    k1
                    if isinstance(k1, Categorical)
                    else (k2 if isinstance(k2, Categorical) else None)
                )
                cont_kernel = (
                    k1
                    if not isinstance(k1, Categorical)
                    else (k2 if not isinstance(k2, Categorical) else None)
                )

                # --- Interaction: Continuous * Categorical ---
                if cat_kernel and cont_kernel:
                    cont_dim = cont_kernel.active_dims[0]
                    cat_dim = cat_kernel.active_dims[0]
                    cont_feature_name = self.feat_names[cont_dim]
                    cat_feature_name = self.feat_names[cat_dim]

                    k_cont_name = getattr(
                        cont_kernel, "name", cont_kernel.__class__.__name__
                    )
                    k_cat_name = getattr(
                        cat_kernel, "name", cat_kernel.__class__.__name__
                    )
                    title = f"Latent {i} (Interaction): {k_cont_name}({cont_feature_name}) * {k_cat_name}({cat_feature_name})"
                    ax_proc.set_title(title, fontweight="bold")

                    unique_categories = (
                        sorted(self.X_original[cat_feature_name].unique())
                        if hasattr(self, "X_original")
                        else sorted(self.X[cat_feature_name].unique())
                    )
                    base_pal = sns.color_palette("Set1")
                    colors = [
                        base_pal[i % len(base_pal)]
                        for i in range(len(unique_categories))
                    ]

                    for cat_idx, cat_val in enumerate(unique_categories):
                        pX_raw_feature = np.linspace(
                            self.X_original[cont_feature_name].min(),
                            self.X_original[cont_feature_name].max(),
                            100,
                        )
                        pX_design = pd.DataFrame(
                            [ref_point_original] * 100, columns=self.feat_names
                        )
                        pX_design[cont_feature_name] = pX_raw_feature

                        # Set the categorical feature level (internal id)
                        cat_mask = (
                            (self.X_original[cat_feature_name] == cat_val).values
                            if hasattr(self, "X_original")
                            else (self.X[cat_feature_name] == cat_val).values
                        )
                        internal_cat_id = self.X[cat_feature_name][cat_mask].iloc[0]
                        pX_design[cat_feature_name] = internal_cat_id

                        # Scale continuous columns
                        pX_scaled = pX_design.copy()
                        for c_idx in self.cont_idx:
                            c_name = self.feat_names[c_idx]
                            pX_scaled[c_name] = (
                                pX_scaled[c_name] - self.X_means[c_name]
                            ) / self.X_stds[c_name]

                        mean_g, _ = conditional(
                            tf.convert_to_tensor(
                                pX_scaled.to_numpy(), dtype=gpflow.default_float()
                            ),
                            model.inducing_variable.inducing_variables[i],
                            kernel_i,
                            model.q_mu[:, i : i + 1],
                            q_sqrt=model.q_sqrt[i : i + 1, :, :],
                            white=True,
                        )

                        # Reverse-map numeric code to original string label
                        if cat_feature_name in self.categorical_dict:
                            _, uniques = self.categorical_dict[cat_feature_name]
                            display_val = (
                                str(uniques[int(cat_val)])
                                if 0 <= int(cat_val) < len(uniques)
                                else str(cat_val)
                            )
                        else:
                            display_val = str(cat_val)
                        ax_proc.plot(
                            pX_raw_feature,
                            mean_g.numpy().flatten(),
                            color=colors[cat_idx],
                            label=f"{cat_feature_name}={display_val}",
                        )

                    ax_proc.set_xlabel(cont_feature_name)

                # --- Interaction: Continuous * Continuous ---
                else:
                    dim1, dim2 = k1.active_dims[0], k2.active_dims[0]
                    name1, name2 = self.feat_names[dim1], self.feat_names[dim2]
                    k1_name = getattr(k1, "name", k1.__class__.__name__)
                    k2_name = getattr(k2, "name", k2.__class__.__name__)
                    title = f"Latent {i} (Interaction): {k1_name}({name1}) * {k2_name}({name2})"
                    ax_proc.set_title(title, fontweight="bold")

                    quantiles = (
                        np.percentile(self.X_original[name2], [10, 50, 90])
                        if hasattr(self, "X_original")
                        else np.percentile(self.X[name2], [10, 50, 90])
                    )
                    colors = sns.color_palette("viridis", n_colors=len(quantiles))

                    for q_idx, q_val in enumerate(quantiles):
                        pX_raw_feature = np.linspace(
                            self.X_original[name1].min(),
                            self.X_original[name1].max(),
                            100,
                        )
                        pX_design = pd.DataFrame(
                            [ref_point_original] * 100, columns=self.feat_names
                        )
                        pX_design[name1] = pX_raw_feature
                        pX_design[name2] = q_val

                        pX_scaled = pX_design.copy()
                        for c_idx in self.cont_idx:
                            c_name = self.feat_names[c_idx]
                            pX_scaled[c_name] = (
                                pX_scaled[c_name] - self.X_means[c_name]
                            ) / self.X_stds[c_name]

                        mean_g, _ = conditional(
                            tf.convert_to_tensor(
                                pX_scaled.to_numpy(), dtype=gpflow.default_float()
                            ),
                            model.inducing_variable.inducing_variables[i],
                            kernel_i,
                            model.q_mu[:, i : i + 1],
                            q_sqrt=model.q_sqrt[i : i + 1, :, :],
                            white=True,
                        )
                        ax_proc.plot(
                            pX_raw_feature,
                            mean_g.numpy().flatten(),
                            color=colors[q_idx],
                            label=f"{name2} at {q_val:.2f}",
                        )

                    ax_proc.set_xlabel(name1)

            elif is_categorical:
                # --- Categorical Feature: Bar Plot ---
                primary_dim = kernel_i.active_dims[0]
                feature_name = self.feat_names[primary_dim]

                unique_categories = (
                    sorted(self.X_original[feature_name].unique())
                    if hasattr(self, "X_original")
                    else sorted(self.X[feature_name].unique())
                )
                latent_means = []

                for cat in unique_categories:
                    cat_mask = (
                        (self.X_original[feature_name] == cat).values
                        if hasattr(self, "X_original")
                        else (self.X[feature_name] == cat).values
                    )
                    if not np.any(cat_mask):
                        continue
                    internal_cat_id = self.X[feature_name][cat_mask].iloc[0]

                    pX_design = pd.DataFrame(
                        [ref_point_original], columns=self.feat_names
                    )
                    pX_design[feature_name] = internal_cat_id

                    pX_scaled = pX_design.copy()
                    for col_idx in self.cont_idx:
                        c_name = self.feat_names[col_idx]
                        pX_scaled[c_name] = (
                            pX_scaled[c_name] - self.X_means[c_name]
                        ) / self.X_stds[c_name]

                    pX_tensor = tf.convert_to_tensor(
                        pX_scaled.to_numpy(), dtype=gpflow.default_float()
                    )

                    iv_i = (
                        model.inducing_variable.inducing_variables[i]
                        if hasattr(model.inducing_variable, "inducing_variables")
                        else model.inducing_variable
                    )
                    mean_g, _ = conditional(
                        pX_tensor,
                        iv_i,
                        kernel_i,
                        model.q_mu[:, i : i + 1],
                        q_sqrt=model.q_sqrt[i : i + 1, :, :],
                        white=True,
                    )
                    latent_means.append(mean_g.numpy().flatten()[0])

                # Reverse-map numeric codes to original string labels if available
                if feature_name in self.categorical_dict:
                    _, uniques = self.categorical_dict[feature_name]
                    bar_labels = [
                        (
                            str(uniques[int(cat)])
                            if 0 <= int(cat) < len(uniques)
                            else str(cat)
                        )
                        for cat in unique_categories
                    ]
                else:
                    bar_labels = [str(cat) for cat in unique_categories]
                base_pal = sns.color_palette("Set1")
                bar_colors = [
                    base_pal[i % len(base_pal)] for i in range(len(unique_categories))
                ]
                ax_proc.bar(bar_labels, latent_means, color=bar_colors)
                ax_proc.set_title(
                    f"Latent {i} ({kernel_i.name}): {feature_name}", fontweight="bold"
                )
                if len(unique_categories) > 10:
                    ax_proc.set_xticks([])
                ax_proc.set_ylabel("Latent Value G(x)")

            else:
                # --- Continuous Main Effect: Line Plot ---
                active_dims = None
                if hasattr(kernel_i, "active_dims"):
                    active_dims = kernel_i.active_dims
                elif hasattr(kernel_i, "base_kernel") and hasattr(
                    kernel_i.base_kernel, "active_dims"
                ):
                    active_dims = kernel_i.base_kernel.active_dims

                if isinstance(active_dims, slice):
                    primary_dim = 0
                elif active_dims is not None and len(active_dims) > 0:
                    primary_dim = active_dims[0]
                else:
                    primary_dim = 0

                feature_name = self.feat_names[primary_dim]

                x_min, x_max = (
                    (
                        self.X_original[feature_name].min(),
                        self.X_original[feature_name].max(),
                    )
                    if hasattr(self, "X_original")
                    else (self.X[feature_name].min(), self.X[feature_name].max())
                )
                pX_raw_feature = np.linspace(x_min, x_max, 100)

                pX_design = pd.DataFrame(
                    [ref_point_original] * 100, columns=self.feat_names
                )
                pX_design[feature_name] = pX_raw_feature

                pX_scaled = pX_design.copy()
                for col_idx in self.cont_idx:
                    c_name = self.feat_names[col_idx]
                    pX_scaled[c_name] = (
                        pX_scaled[c_name] - self.X_means[c_name]
                    ) / self.X_stds[c_name]

                pX_tensor = tf.convert_to_tensor(
                    pX_scaled.to_numpy(), dtype=gpflow.default_float()
                )

                iv_i = (
                    model.inducing_variable.inducing_variables[i]
                    if hasattr(model.inducing_variable, "inducing_variables")
                    else model.inducing_variable
                )
                q_mu_i = model.q_mu[:, i : i + 1]
                q_sqrt_i = model.q_sqrt[i : i + 1, :, :]

                mean_g, var_g = conditional(
                    pX_tensor, iv_i, kernel_i, q_mu_i, q_sqrt=q_sqrt_i, white=True
                )
                mean_g, var_g = mean_g.numpy().flatten(), var_g.numpy().flatten()

                ax_proc.plot(pX_raw_feature, mean_g, color="black", linewidth=2)
                lower, upper = mean_g - 1.96 * np.sqrt(var_g), mean_g + 1.96 * np.sqrt(
                    var_g
                )
                ax_proc.fill_between(
                    pX_raw_feature, lower, upper, color="black", alpha=0.15
                )

                ax_proc.set_title(
                    f"Latent {i} ({kernel_i.name}): {feature_name}", fontweight="bold"
                )
                ax_proc.set_xlabel(feature_name)
                ax_proc.set_ylabel("Latent Value G(x)")

            # --- Plot Mixing Weights: top N by absolute value ---
            weights = W[:, i]
            top_idx = np.argsort(np.abs(weights))[::-1][:top_n_weights]
            top_weights = weights[top_idx]
            top_names = [output_names[j] for j in top_idx]
            colors = ["#1f77b4" if w >= 0 else "#d62728" for w in top_weights]
            y_pos = np.arange(len(top_idx))
            ax_w.barh(y_pos, top_weights, align="center", color=colors)
            ax_w.set_yticks(y_pos)
            ax_w.set_yticklabels(top_names, fontsize=7)
            ax_w.axvline(0, color="black", linewidth=0.8, linestyle="--")
            ax_w.set_title(f"Top {len(top_idx)} Mixing Weights")
            ax_w.set_xlabel("Weight Value")

            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Tight layout not applied.*",
                        category=UserWarning,
                    )
                    plt.tight_layout()
            except Exception:
                plt.subplots_adjust(hspace=0.3, wspace=0.3)
            plt.show()

    def plot_multioutput_predictions(
        self, X_df=None, Y_df=None, x_obs=None, unit_col=None, figsize_per_output=3
    ):
        """
        Plots multi-output GP predictions without importing external helpers.

        If `unit_col` is provided, it plots separate trajectories for each unit.
        """
        if not hasattr(self, "models") or "multioutput" not in self.models:
            raise ValueError(
                "self.models['multioutput'] not found. Run self.multioutput_penalized_optimization(...) first."
            )
        model = self.models["multioutput"]

        if X_df is None:
            X_df = self.X_original if hasattr(self, "X_original") else self.X
        if Y_df is None:
            Y_df = self.Y

        num_outputs = Y_df.shape[1]
        y_obs_np = Y_df.to_numpy()

        # Determine the primary continuous feature for the x-axis
        if unit_col and unit_col in X_df.columns:
            # Select the first column that is not the unit column as the x-axis
            x_axis_col = next(
                (col for col in X_df.columns if col != unit_col), X_df.columns[0]
            )
        else:
            # Fallback to the first column if no unit_col or if it's not in X_df
            x_axis_col = X_df.columns[0]

        fig, axes = plt.subplots(
            num_outputs, 1, sharex=True, figsize=(12, figsize_per_output * num_outputs)
        )
        if num_outputs == 1:
            axes = [axes]

        # --- Plotting Logic ---
        if unit_col is None or unit_col not in X_df.columns:
            # Plot a single global prediction based on median of other features
            ref_point = self.X.median()
            pX_raw = np.linspace(X_df[x_axis_col].min(), X_df[x_axis_col].max(), 100)

            pX_design = pd.DataFrame([ref_point] * len(pX_raw), columns=self.X.columns)
            pX_design[x_axis_col] = pX_raw

            pX_scaled = pX_design.copy()
            for col_idx in self.cont_idx:
                col_name_str = self.feat_names[col_idx]
                if col_name_str in pX_scaled.columns:
                    pX_scaled[col_name_str] = (
                        pX_scaled[col_name_str] - self.X_means[col_name_str]
                    ) / self.X_stds[col_name_str]

            pY, pYv = model.predict_y(pX_scaled.to_numpy())
            pY = pY.numpy() if hasattr(pY, "numpy") else pY
            pYv = pYv.numpy() if hasattr(pYv, "numpy") else pYv

            for i in range(num_outputs):
                ax = axes[i]
                ax.plot(
                    X_df[x_axis_col],
                    y_obs_np[:, i],
                    "o",
                    alpha=0.4,
                    label="Observed",
                    markersize=4,
                    color="gray",
                )
                ax.plot(
                    pX_raw, pY[:, i], label="Mean Prediction", color="C0", linewidth=2
                )
                lower = pY[:, i] - 1.96 * np.sqrt(pYv[:, i])
                upper = pY[:, i] + 1.96 * np.sqrt(pYv[:, i])
                ax.fill_between(
                    pX_raw.flatten(),
                    lower,
                    upper,
                    color="C0",
                    alpha=0.2,
                    label="95% CI",
                )
                ax.set_ylabel(Y_df.columns[i])
                if i == 0:
                    ax.set_title("Multi-output Penalized Optimization Fit")
                ax.legend(loc="upper right", fontsize="small")

        else:
            # Plot trajectories for each unit
            unique_units = (
                sorted(self.X_original[unit_col].unique())
                if hasattr(self, "X_original")
                else sorted(self.X[unit_col].unique())
            )
            base_pal = sns.color_palette("Set1")
            colors = [base_pal[i % len(base_pal)] for i in range(len(unique_units))]

            ref_point = self.X.median()

            for i in range(num_outputs):
                ax = axes[i]
                ax.plot(
                    X_df[x_axis_col],
                    y_obs_np[:, i],
                    "o",
                    alpha=0.15,
                    markersize=4,
                    color="gray",
                    label="_nolegend_",
                )

                for unit_idx, unit_id in enumerate(unique_units):
                    color = colors[unit_idx]

                    unit_mask = (
                        (self.X_original[unit_col] == unit_id).values
                        if hasattr(self, "X_original")
                        else (self.X[unit_col] == unit_id).values
                    )
                    if not np.any(unit_mask):
                        continue
                    internal_unit_id = self.X[unit_col][unit_mask].iloc[0]

                    ax.plot(
                        X_df[x_axis_col][unit_mask],
                        y_obs_np[unit_mask, i],
                        "o",
                        color=color,
                        markersize=5,
                        alpha=0.8,
                    )

                    pX_raw = np.linspace(
                        X_df[x_axis_col].min(), X_df[x_axis_col].max(), 100
                    )

                    pX_design = pd.DataFrame(
                        [ref_point] * len(pX_raw), columns=self.X.columns
                    )
                    pX_design[x_axis_col] = pX_raw
                    pX_design[unit_col] = internal_unit_id

                    pX_scaled = pX_design.copy()
                    for col_idx in self.cont_idx:
                        col_name_str = self.feat_names[col_idx]
                        if col_name_str in pX_scaled.columns:
                            pX_scaled[col_name_str] = (
                                pX_scaled[col_name_str] - self.X_means[col_name_str]
                            ) / self.X_stds[col_name_str]

                    pY, pYv = model.predict_y(pX_scaled.to_numpy())
                    pY = pY.numpy() if hasattr(pY, "numpy") else pY

                    ax.plot(
                        pX_raw,
                        pY[:, i],
                        color=color,
                        linewidth=2.5,
                        label=f"Unit {unit_id}",
                    )

                ax.set_ylabel(Y_df.columns[i])
                if i == 0:
                    ax.set_title(f"Multi-output Fit by {unit_col}")
                if len(unique_units) <= 10:
                    ax.legend(loc="best", fontsize="small")

        axes[-1].set_xlabel(x_axis_col)
        plt.tight_layout()
        return fig, axes


def kernel_test(
    X,
    Y,
    k,
    mean_function=gpflow.mean_functions.Constant(),
    num_restart=5,
    random_init=True,
    random_seed=None,
    verbose=False,
    likelihood="gaussian",
    scale_value=None,
    use_priors=True,
    keep_data=False,
    X_holdout=None,
    Y_holdout=None,
    split=False,
    inducing_seed=None,
):
    """
    This function evaluates a particular kernel selection on a set of data.

    Inputs:
        X (array): design matrix
        Y (array): output matrix
        k (gpflow kernel): specified kernel
        inducing_seed (int, optional): seeds the random choice of inducing
            points (made only when there are more observations than
            inducing points), so the fit does not depend on what consumed
            the global RNG before it

    Outputs:
        m (gpflow model): fitted GPflow model

    """
    # Specify model structure
    best_model = PSVGP(
        X=X,
        Y=Y,
        mean_function=mean_function,
        kernel=k,
        verbose=verbose,
        penalized_options={"penalization_factor": 0.0},
        sparse_options=(
            {} if inducing_seed is None else {"random_seed": inducing_seed}
        ),
        variational_options={
            "likelihood": likelihood,
            # "scale_value": scale_value
            # "variational_priors": use_priors
        },
    )

    if random_init and num_restart > 1:
        best_model.random_restart_optimize(
            data=convert_data_to_tensors(X, Y),
            num_restart=num_restart,
            randomize_kwargs={"random_seed": random_seed},
        )
    elif num_restart > 1:
        best_model.random_restart_optimize(
            data=convert_data_to_tensors(X, Y),
            num_restart=num_restart,
            randomize_kwargs={"scale": 0.0, "random_seed": random_seed},
        )
    else:
        best_model.optimize_params(data=convert_data_to_tensors(X, Y))

    # Calculate information criteria
    if split:
        yhat_holdout = best_model.predict_f(X_holdout)
        estimated_loglik = (
            best_model.likelihood.predict_log_density(
                yhat_holdout[0], yhat_holdout[1], Y_holdout
            )
            .numpy()
            .sum()
        )
        bic = round(-1 * estimated_loglik, 2)
    else:
        # Same BIC as the penalized path: from the ELBO, not the log
        # posterior. The lengthscale prior every model carries would
        # otherwise be counted on top of BIC's k*log(n) term, charging
        # lengthscale kernels 4.5 units at lengthscale 1 and 10.5 at 0.5
        # (see calc_metric; FINDINGS 21-22).
        bic = round(
            float(best_model.calc_metric(data=convert_data_to_tensors(X, Y))),
            2,
        )

    # Print out info if requested
    if verbose:
        print(f"Model: {print_kernel_names(k)}, BIC: {bic}")

    # Delete data from model object
    if not keep_data:
        best_model.data = None

    # Return fitted GP model and bic
    # Predictions
    #     print(best_model.predict_f(X))
    return best_model, bic


def set_feature_kernels(f, kern_list, cat_vars):
    if f in cat_vars:
        k_list = [Categorical(active_dims=[f])]
    else:
        k_list = kern_list.copy()
        for k_ in k_list:
            k_.active_dims = np.array([f])
    return k_list


def _candidate_seed(seed_base, k_info):
    """Seed for one candidate fit, from the search seed and the kernel name.

    Keyed by name rather than by fitting order, so a candidate gets the same
    seed whether candidates are fitted one after another or concurrently.
    """
    if seed_base is None:
        return None
    return (int(seed_base) + zlib.crc32(k_info.encode())) % 2**32


def _search_checkpoint_path(checkpoint_dir, feat):
    """File holding one outcome's selected model (outcome names can hold '/')."""
    return os.path.join(checkpoint_dir, quote(str(feat), safe="") + ".pkl")


@ray.remote(max_retries=5)
def _kernel_test_remote(X, Y, k, fit_kwargs):
    """kernel_test as a Ray task; returns (result, error_string_or_None)."""
    try:
        return kernel_test(X, Y, k, **fit_kwargs), None
    except Exception as exc:  # noqa: BLE001 - re-raised or skipped by caller
        return None, f"{type(exc).__name__}: {exc}"


class _CandidateFits:
    """The candidate kernels of one search step, fitted together.

    The candidates loc_kernel_search proposes are independent fits. When Ray
    is running (as inside run_search, where each outcome's search is itself
    a Ray task holding one CPU) they are fitted as concurrent Ray tasks;
    otherwise one after another, as before. Each fit is seeded from the
    search seed and the candidate's kernel name, so the two give the same
    models.

    Workers are reused across fits (no max_calls=1): each outcome's search
    already ran all of its fits in one process, so this recycles no less
    often than before, and a fit at small n is shorter than starting a
    worker.
    """

    def __init__(self, X, Y, seed_base, fit_kwargs):
        self.X, self.Y = X, Y
        self.seed_base = seed_base
        self.fit_kwargs = fit_kwargs
        self.pending = []

    def add(self, k_info, kernel, depth, parent, on_error="skip"):
        """Queue a candidate. on_error: "skip", "report" (print and skip) or
        "raise" -- matching what each call site did with a failed fit."""
        self.pending.append((k_info, kernel, depth, parent, on_error))

    def fit(self):
        """Fit every queued candidate; return {k_info: search entry}."""
        def kwargs(k_info):
            return dict(self.fit_kwargs,
                        inducing_seed=_candidate_seed(self.seed_base, k_info))

        if ray.is_initialized() and len(self.pending) > 1:
            X_ref, Y_ref = ray.put(self.X), ray.put(self.Y)
            outs = ray.get([
                _kernel_test_remote.remote(X_ref, Y_ref, kern, kwargs(k_info))
                for k_info, kern, *_ in self.pending
            ])
        else:
            outs = []
            for k_info, kern, *_, on_error in self.pending:
                try:
                    outs.append((kernel_test(self.X, self.Y, kern,
                                             **kwargs(k_info)), None))
                except Exception as exc:
                    if on_error == "raise":
                        raise
                    outs.append((None, f"{type(exc).__name__}: {exc}"))

        results = {}
        for (k_info, kern, depth, parent, on_error), (res, err) in zip(
            self.pending, outs
        ):
            if err is not None:
                if on_error == "raise":
                    raise RuntimeError(f"kernel_test failed for {k_info}: {err}")
                if on_error == "report":
                    print(err)
                    print(f"Error with product kernel test {k_info}")
                continue
            m, bic = res
            results[k_info] = {
                "kernel": kern,
                "model": m,
                "bic": bic,
                "depth": depth,
                "parent": parent,
                "try_next": True,
            }
        self.pending = []
        return results


def loc_kernel_search(
    X,
    Y,
    kern_list,
    base_kern=None,
    base_name=None,
    cat_vars=[],
    depth=0,
    operation="sum",
    prod_index=None,
    prev_models=None,
    lik="gaussian",
    scale_value=None,
    verbose=False,
    num_restart=5,
    random_seed=None,
    X_holdout=None,
    Y_holdout=None,
    split=False,
    seed_base=None,
):
    """
    This function performs the local kernel search.

    The candidates are queued and fitted together at the end (concurrently
    when Ray is running; see _CandidateFits). `seed_base` seeds each
    candidate's fit from its kernel name.
    """

    bic_dict = {}
    fits = _CandidateFits(
        X, Y, seed_base,
        dict(likelihood=lik, scale_value=scale_value, verbose=verbose,
             num_restart=num_restart, random_seed=random_seed,
             X_holdout=X_holdout, Y_holdout=Y_holdout, split=split),
    )

    if verbose:
        print(f"Base kernel: {base_name}")

    # Search over features in X
    for f in np.arange(X.shape[1]):
        if verbose:
            print(f"Working on feature {f} now")

        temp_kern_list = [gpflow.utilities.deepcopy(x) for x in kern_list]
        # Set kernel list based on feature currently searching
        k_list = set_feature_kernels(f=f, kern_list=temp_kern_list, cat_vars=cat_vars)
        # Add no /static/ kernel to test if first level and first feature
        if f == 0 and depth == 1:  # and lik=='gaussian':
            # print(f'Current list of kernels: {k_list}')
            empty_kernel = gpflow.kernels.Constant(variance=f64(1e-6))
            set_trainable(empty_kernel.variance, False)
            k_list += [empty_kernel]
            # k_list += [Empty()]

        # Search over kernels
        for k in k_list:
            # Get kernel name and dimension
            k_info = k.name + str(k.active_dims) if k.name != "constant" else k.name
            if verbose:
                print("Current kernel being tested: {}".format(k_info))

            # Update kernel information with base if possible
            if base_kern is not None:
                # Make copy of base_kern
                base_kern_ = gpflow.utilities.deepcopy(base_kern)

                # Set parameters back to zero
                for p in base_kern_.trainable_parameters:
                    p.assign(1.0)

                if operation == "sum":
                    # Skip operation if categorical kernel exists
                    if "categorical[" + str(f) + "]" in base_name:
                        continue
                    #    # print('Sum kernel being performed.')
                    try:
                        # Get order correct
                        if base_name < k_info:
                            k = gpflow.kernels.Sum(kernels=[base_kern_, k])
                            k_info = base_name + "+" + k_info
                        else:
                            k = gpflow.kernels.Sum(kernels=[k, base_kern_])
                            k_info = k_info + "+" + base_name

                        # Make sure this is something that hasn't been tested
                        # yet
                        if check_if_model_exists(k_info, prev_models):
                            continue

                        fits.add(k_info, k, depth, base_name)
                    except Exception:
                        None

                elif operation == "product":
                    # Skip operation if categorical kernel exists
                    if "categorical[" + str(f) + "]" in base_name:
                        continue
                    #     #print('Product kernel being performed.')

                    # Skip if already a product
                    # (only allow two-way interactions)
                    if "*" in base_name:
                        continue

                    try:
                        # Set new variance to 1, don't train
                        try:
                            set_trainable(k.variance, False)
                        except Exception:
                            set_trainable(k.base_kernel.variance, False)

                        # Get order correct
                        if base_name < k_info:
                            k = gpflow.kernels.Product(kernels=[base_kern_, k])
                            k_info = base_name + "*" + k_info
                        else:
                            k = gpflow.kernels.Product(kernels=[k, base_kern_])
                            k_info = k_info + "*" + base_name

                        # Make sure this is something that hasn't been tested
                        # yet
                        if check_if_model_exists(k_info, prev_models):
                            continue

                        fits.add(k_info, k, depth, base_name)
                    except Exception:
                        None

                elif operation == "split_product":
                    # print('Split product being tested.')
                    # Set new variance to 1, don't train
                    # (need base if periodic)
                    try:
                        set_trainable(k.variance, False)
                    except Exception:
                        set_trainable(k.base_kernel.variance, False)
                    prod_kernel_creation(
                        base_kernel=base_kern_,
                        base_name=base_name,
                        new_kernel=k,
                        prev_models=prev_models,
                        depth=depth,
                        fits=fits,
                    )
            else:
                fits.add(k_info, k, depth, "None", on_error="raise")

    bic_dict.update(fits.fit())
    return bic_dict


def prod_kernel_creation(
    base_kernel,
    base_name,
    new_kernel,
    depth,
    fits,
    prev_models=[],
):
    """
    Produce kernel for product operation; candidates are queued on `fits`
    (a _CandidateFits), which loc_kernel_search fits with the rest.
    """

    for feat in range(len(base_kernel.kernels)):
        temp_kernel = gpflow.utilities.deepcopy(base_kernel)
        # temp_kernel.kernels[feat] = temp_kernel.kernels[feat] * new_kernel
        temp_name = base_name.split("+")
        k_info = new_kernel.name + str(new_kernel.active_dims)
        # Skip operation if categorical kernel exists
        # print('k_info:',k_info,'temp_name:',temp_name[feat])
        if "categorical" + str(new_kernel.active_dims) not in temp_name[feat]:
            # print('Testing feature')

            # Only allow two-way interactions currently
            if "*" in temp_name[feat]:
                continue

            try:
                # Get order correct of product term, and higher order correct
                # with the overall sum term
                if temp_name[feat] < k_info:
                    temp_name[feat] = temp_name[feat] + "*" + k_info
                    temp_kernel.kernels[feat] = gpflow.kernels.Product(
                        kernels=[temp_kernel.kernels[feat], new_kernel]
                    )

                else:
                    temp_kernel.kernels[feat] = gpflow.kernels.Product(
                        kernels=[new_kernel, temp_kernel.kernels[feat]]
                    )

                    # Insert new starting product kernel in the right sum place
                    # print('Figuring out indexing')
                    # print(f'temp_name: {temp_name}')
                    # print(np.where([k_info < x for x in temp_name]))
                    try:
                        new_idx = np.where([k_info < x for x in temp_name])[0][0]
                    except Exception:
                        new_idx = len(temp_name) - 1
                    cur_component_name = temp_name.pop(feat)
                    # print(f'new_idx: {new_idx}')
                    # print(f'cur_component_name: {cur_component_name}')
                    cur_component_name = k_info + "*" + cur_component_name
                    temp_name.insert(new_idx, cur_component_name)
                    # print(f'temp_name: {temp_name}')

                # Join everything back together
                k_info = "+".join(temp_name)
                # print(f'k_info: {k_info}')

                # Make sure this is something that hasn't been tested yet
                if check_if_model_exists(k_info, prev_models):
                    continue
                fits.add(k_info, temp_kernel, depth, base_name, on_error="report")

            except Exception as e:
                print(e)
                print(f"Error with product kernel test {k_info}")
                None


def check_if_better_metric(model_dict, depth):  # previous_dict, current_dict):
    """
    Check to see if a better metric was found in current layer,
    otherwise end search.
    """

    prev_vals = [x["bic"] for x in model_dict.values() if x["depth"] == (depth - 1)]
    new_vals = [x["bic"] for x in model_dict.values() if x["depth"] == (depth)]
    if len(prev_vals) > 0 and len(new_vals) > 0:
        best_prev = min(prev_vals)
        best_new = min(new_vals)
    else:
        return False

    return True if best_new < best_prev else False


def keep_top_k(res_dict, depth, metric_diff=6, split=False):
    best_bic = np.Inf
    out_dict = res_dict.copy()

    # Specify transform function if needed
    if split:

        def t_func(x):
            return np.log(x)  # np.exp(x)

    else:

        def t_func(x):
            return x

    # Find results from the current depth
    best_bic = min([v["bic"] for k, v in res_dict.items() if v["depth"] == depth])
    #     for k,v in res_dict.items():
    #         if v[3] == depth and v[2] < best_bic:

    # Only keep results in diff window
    for k, v in res_dict.items():
        if v["depth"] == depth and v["bic"] - best_bic > t_func(metric_diff):
            v["try_next"] = False
            # out_dict.pop(k)

    return out_dict


def prune_best_model(
    res_dict,
    depth,
    lik,
    scale_value=None,
    verbose=False,
    num_restart=5,
    random_seed=None,
):
    out_dict = res_dict.copy()

    # Get best model from current depth
    best_bic, best_model_name, best_model = min(
        [(i["bic"], k, i["model"]) for k, i in res_dict.items()]
    )
    #     print(f'Best model: {best_model_name}')

    # Split kernel name to sum pieces
    kernel_names = best_model_name.split("+")

    # Loop through each kernel piece and prune out refit and evaluate
    if len(kernel_names) <= 1:
        #         print('No compound terms to prune!')
        return res_dict

    for i in range(len(kernel_names)):
        # k = gpflow.kernels.Sum(
        #     kernels = [k_ for i_, k_ in enumerate(best_model.kernel.kernels)
        #                if i_ != i])
        k_info = "+".join([x_ for i_, x_ in enumerate(kernel_names) if i_ != i])
        kerns = [k_ for i_, k_ in enumerate(best_model.kernel.kernels) if i_ != i]
        if len(kerns) > 1:
            k = gpflow.kernels.Sum(kernels=kerns)
        else:
            k = kerns[0]

        # Check to see if this model has already been fit previously
        if check_if_model_exists(k_info, list(res_dict.keys())):
            continue

        m, bic = kernel_test(
            best_model.data[0],
            best_model.data[1],
            k,
            likelihood=lik,
            scale_value=scale_value,
            verbose=verbose,
            num_restart=num_restart,
            random_seed=random_seed,
        )
        # If better model found then save it
        if bic < best_bic:
            #             print(f'New better model found: {k_info}')
            # out_dict[k_info] = [k, m, bic, depth, best_model_name]
            out_dict[k_info] = {
                "kernel": m.kernel,
                "model": m,
                "bic": bic,
                "depth": depth,
                "parent": best_model_name,
                "try_next": True,
            }
    return out_dict


def prune_best_model2(
    res_dict,
    depth,
    lik,
    scale_value=None,
    verbose=False,
    num_restart=5,
    random_seed=None,
    seed_base=None,
):
    out_dict = res_dict.copy()

    # Get best model from current depth
    best_bic, best_model_name, best_model = min(
        [(i["bic"], k, i["model"]) for k, i in res_dict.items() if i["depth"] == depth]
    )
    # print(f'Best model: {best_model_name}')

    # Copy so as not to overwrite best current model
    best_model = gpflow.utilities.deepcopy(best_model)

    # Split kernel name to sum pieces
    kernel_names = re.split("\+", best_model_name)
    # print(kernel_names)

    # Loop through each kernel piece and prune out refit and evaluate
    if len(kernel_names) <= 1 and "*" not in kernel_names[0]:
        # print('No compound terms to prune!')
        return res_dict

    for i in range(len(kernel_names)):
        if verbose:
            print(f"Current kernel component: {kernel_names[i]}")
        # Glue together the kernel pieces that are not currently being pruned
        k_info = "+".join([x_ for i_, x_ in enumerate(kernel_names) if i_ != i])
        kerns = [k_ for i_, k_ in enumerate(best_model.kernel.kernels) if i_ != i]

        # TODO: Still can't figure out product term issue
        # Check if this term is a product term, add to end if so
        if "*" in kernel_names[i]:
            if verbose:
                print("Currently dealing with product terms!")

            # Deal with a single product term versus multiple terms
            if len(kernel_names) == 1:
                prod_kernel = best_model.kernel
                other_kernel = None
                other_name = ""
            else:
                prod_kernel = best_model.kernel.kernels[i]
                other_kernel = kerns
                other_name = k_info

            out_dict = prune_prod_kernel(
                prod_kernel=prod_kernel,
                prod_name=kernel_names[i],
                res_dict=out_dict,
                best_model=best_model,
                best_bic=best_bic,
                best_model_name=best_model_name,
                depth=depth,
                other_kernel=other_kernel,
                other_name=other_name,
                lik=lik,
                scale_value=scale_value,
                verbose=verbose,
                num_restart=num_restart,
                random_seed=random_seed,
                seed_base=seed_base,
            )

            # Skip the rest of the iteration if product was involved
            continue

        if len(kerns) > 1:
            k = gpflow.kernels.Sum(kernels=kerns)
        else:
            k = kerns[0]

        # Check to see if this model has already been fit previously
        if check_if_model_exists(k_info, list(res_dict.keys())):
            continue
        else:
            # Reset parameters
            for p in k.trainable_parameters:
                p.assign(f64(1))
            m, bic = kernel_test(
                best_model.data[0],
                best_model.data[1],
                k,
                likelihood=lik,
                scale_value=scale_value,
                verbose=verbose,
                num_restart=num_restart,
                random_seed=random_seed,
                inducing_seed=_candidate_seed(seed_base, k_info),
            )
        # If better model found then save it
        if bic < best_bic:
            if verbose:
                print(f"New better model found: {k_info}")
            # out_dict[k_info] = [k, m, bic, depth, best_model_name]
            out_dict[k_info] = {
                "kernel": m.kernel,
                "model": m,
                "bic": bic,
                "depth": depth,
                "parent": best_model_name,
                "try_next": True,
            }
    return out_dict


def prune_prod_kernel(
    prod_kernel,
    prod_name,
    res_dict,
    best_model,
    best_bic,
    best_model_name,
    depth,
    other_kernel=None,
    other_name="",
    lik="gaussian",
    scale_value=None,
    verbose=False,
    num_restart=5,
    random_seed=None,
    seed_base=None,
    **kwargs,
):
    out_dict = res_dict.copy()
    other_kernel = gpflow.utilities.deepcopy(other_kernel)
    prod_kernel = gpflow.utilities.deepcopy(prod_kernel)

    # Split product kernel name
    kernel_parts = prod_name.split("*")

    # Try to check if there are other kernels in the prod piece
    if prod_kernel.name != "product":
        if verbose:
            print(f"Prod kernel issues with {prod_kernel}. Exiting.\n")
        return out_dict

    # Loop through each kernel piece
    for i in range(len(prod_kernel.kernels)):
        # Get new kernel name
        try:
            new_piece = kernel_parts[i]
        except IndexError:
            print(f"IndexError with index {i} in kernel_parts {kernel_parts}")
            return out_dict
        if verbose:
            print(f"New kernel piece being tested: {new_piece}")

        if other_name == "":
            k_info = new_piece
            k = prod_kernel.kernels[i]
        else:
            order_set = np.argsort([other_name, new_piece])
            k_info = "+".join(np.array([other_name, new_piece])[order_set])

            # Get new kernel piece
            # print(other_kernel)
            if not isinstance(other_kernel, list):
                other_kernel = [other_kernel]
            kerns = list(np.array(other_kernel + [prod_kernel.kernels[i]])[order_set])
            k = gpflow.kernels.Sum(kernels=kerns)

        if verbose:
            print(f"Model about to be fit: {k_info}")
        # Check to see if kernel has already been tested
        if check_if_model_exists(k_info, list(res_dict.keys())):
            if verbose:
                print(f"{k_info} has already been fit. Skipping!")
            continue

        else:
            # Reset kernel parameters
            for p in k.trainable_parameters:
                p.assign(f64(1))

            # Test kernel if appropriate
            m, bic = kernel_test(
                X=best_model.data[0],
                Y=best_model.data[1],
                k=k,
                likelihood=lik,
                scale_value=scale_value,
                verbose=verbose,
                num_restart=num_restart,
                random_seed=random_seed,
                inducing_seed=_candidate_seed(seed_base, k_info),
            )

            if verbose:
                print(f"model = {k_info}, BIC = {bic}")

        # Save if better kernel
        if bic < best_bic:
            if verbose:
                print(f"Found better kernel! {k_info}")
            out_dict[k_info] = {
                "kernel": m.kernel,
                "model": m,
                "bic": bic,
                "depth": depth,
                "parent": best_model_name,
                "try_next": True,
            }

    return out_dict


def full_kernel_search(
    X,
    Y,
    kern_list,
    cat_vars=[],
    max_depth=5,
    keep_all=False,
    metric_diff=6,
    early_stopping=True,
    prune=True,
    num_restart=5,
    lik="gaussian",
    scale_value=None,
    verbose=False,
    debug=False,
    keep_only_best=True,
    softmax_select=False,
    random_seed=None,
    feature_name=None,
):
    """
    This function runs the entire kernel search, calling helpers along the way.
    """

    # Set seed if requested
    if random_seed is not None:
        np.random.seed(random_seed)

    # Create initial dictionaries to insert
    search_dict = {}
    edge_list = []

    # Make sure the inputs are in the correct format
    x_dim = 1
    if len(X.shape) == 2:
        x_dim = X.shape[1]
    X = X.to_numpy().reshape(-1, x_dim)

    if feature_name is None:
        Y = Y.to_numpy().reshape(-1, 1)
        scale_value = (
            None if scale_value is None else scale_value.to_numpy().reshape(1, 1)
        )
    else:
        Y = Y[feature_name].to_numpy().reshape(-1, 1)
        scale_value = None if scale_value is None else scale_value[feature_name]

    # Flag for missing values
    x_idx = ~np.isnan(X).any(axis=1)
    y_idx = ~np.isnan(Y).flatten()

    # Get complete cases
    comp_X = X[x_idx & y_idx]
    comp_y = Y[x_idx & y_idx]

    X = comp_X
    Y = comp_y

    # Go through each level of depth allowed
    for d in range(1, max_depth + 1):
        if verbose:
            print(f"Working on depth {d} now")
        # If first level then there is no current dictionary to update
        if d == 1:
            search_dict = loc_kernel_search(
                X=X,
                Y=Y,
                kern_list=kern_list,
                cat_vars=cat_vars,
                depth=d,
                lik=lik,
                scale_value=scale_value,
                verbose=debug,
                num_restart=num_restart,
                seed_base=random_seed,
            )
        else:
            # Create temporary dictionary to hold new results
            temp_dict = search_dict.copy()
            for k in search_dict.keys():
                # Make sure to only search through the previous depth
                # and that it is a kernel we want to continue searching down
                # and it isn't constant
                if (
                    search_dict[k]["depth"] != d - 1
                    or search_dict[k]["try_next"] is False
                    or k == "constant"
                ):
                    continue

                # # Make sure to not continue the search for constant kernel
                # if k == 'constant':
                #     continue

                cur_kern = search_dict[k]["kernel"]

                new_res = loc_kernel_search(
                    X=X,
                    Y=Y,
                    kern_list=kern_list,
                    base_kern=cur_kern,
                    base_name=k,
                    cat_vars=cat_vars,
                    depth=d,
                    lik=lik,
                    scale_value=scale_value,
                    operation="sum",
                    prev_models=temp_dict.keys(),
                    verbose=debug,
                    num_restart=num_restart,
                    seed_base=random_seed,
                )
                temp_dict.update(new_res)

                # Update graph dictionary
                for k_ in new_res.keys():
                    edge_list += [(k, k_)]

                # For product break up base kernel and push in each possibility
                # else just simple product with single term
                op = "split_product" if cur_kern.name == "sum" else "product"
                new_res = loc_kernel_search(
                    X=X,
                    Y=Y,
                    kern_list=kern_list,
                    base_kern=cur_kern,
                    base_name=k,
                    cat_vars=cat_vars,
                    depth=d,
                    lik=lik,
                    scale_value=scale_value,
                    operation=op,
                    prev_models=temp_dict.keys(),
                    verbose=debug,
                    num_restart=num_restart,
                    seed_base=random_seed,
                )
                temp_dict.update(new_res)

                # Update graph dictionary
                for k_ in new_res.keys():
                    edge_list += [(k, k_)]

            # found_better = check_if_better_metric(search_dict, temp_dict)

            # Overwrite search dictionary with temporary results
            search_dict = temp_dict

        # What is the best model we have right now?
        # [x['bic'] for x in model_dict.values() if x['depth'] == (depth)]

        best_model_name = min(
            [
                (i["bic"], i["depth"], k)
                for k, i in search_dict.items()
                if i["depth"] == d
            ]
        )[2]
        if verbose:
            print(f"Best model for depth {d} is {best_model_name}")

        # Add data back in for the best model
        search_dict[best_model_name]["model"].data = (
            tf.convert_to_tensor(X),
            tf.convert_to_tensor(Y),
        )

        # If the best model is constant then end search
        if best_model_name == "constant":
            if verbose:
                print("Best model is constant, going to stop searching now")
            break

        # Early stopping?
        if early_stopping and d > 1:
            found_better = check_if_better_metric(model_dict=search_dict, depth=d)

            # If no better kernel found then exit search
            if not found_better:
                if verbose:
                    print("No better kernel found in layer, exiting search!")
                # Prune best model
                if prune:
                    if verbose:
                        print("Pruning now")
                    search_dict = prune_best_model2(
                        search_dict,
                        depth=d,
                        lik=lik,
                        scale_value=scale_value,
                        verbose=verbose,
                        num_restart=num_restart,
                        seed_base=random_seed,
                    )

                break
            else:
                None

        # Do we want to filter out results to conitnue searching in the future?
        # Only do this if it isn't the last layer
        if d != max_depth:
            # Filter out results from current depth to just keep best kernel
            # options
            if not keep_all:
                search_dict = keep_top_k(search_dict, depth=d, metric_diff=metric_diff)

            # If softmax is model selection option then choose best model
            if softmax_select:
                model_info_list = [(i["bic"], k) for k, i in search_dict.items()]
                model_name_selected = softmax_kernel_selection(
                    bic_list=[x[0] for x in model_info_list],
                    name_list=[x[1] for x in model_info_list],
                )

                # Subset this depth to only model selected
                search_dict_copy = search_dict.copy()
                for k, v in search_dict_copy.items():
                    if v["depth"] == d and k != model_name_selected:
                        v["try_next"] = False
                        # search_dict.pop(k)

        # Add data back in for the best model
        best_model_name = min(
            [
                (i["bic"], i["depth"], k)
                for k, i in search_dict.items()
                if i["depth"] == d
            ]
        )[2]
        search_dict[best_model_name]["model"].data = (
            tf.convert_to_tensor(X),
            tf.convert_to_tensor(Y),
        )

        # Prune best model
        if prune:
            if verbose:
                print("Pruning now")
            search_dict = prune_best_model2(
                search_dict,
                depth=d,
                lik=lik,
                scale_value=scale_value,
                verbose=verbose,
                num_restart=num_restart,
                seed_base=random_seed,
            )

        if verbose:
            # # Look for best model
            # best_model_name = min([(i['bic'], i['depth'], k)
            #                        for k, i in search_dict.items()])[2]
            # print(f'Best model for depth {d} is {best_model_name}')
            if d == max_depth:
                print("Reached max depth, ending search.")
            else:
                print("-----------\n")

    # Look for best model
    # best_model_name = min([(i[2], k) for k, i in search_dict.items()])[1]
    best_model_name = min([(i["bic"], i["depth"], k) for k, i in search_dict.items()])[
        2
    ]
    if verbose:
        print(f"Best model for depth {d} is {best_model_name}")

    # Add data back in for the best model
    search_dict[best_model_name]["model"].data = (
        tf.convert_to_tensor(X),
        tf.convert_to_tensor(Y),
    )

    # Calc R2 of best model
    var_percent = calc_rsquare(
        search_dict[best_model_name]["model"]  # ,
        # best_model_name,
        # lik=lik
    )

    # Keep only the final best model?
    if keep_only_best:
        search_dict = {best_model_name: search_dict[best_model_name]}

    # Return output
    return {
        "models": search_dict,
        "edges": edge_list,
        "best_model": best_model_name,
        "var_exp": var_percent,
    }


def split_kernel_search(
    X,
    Y,
    kern_list,
    unit_idx,
    training_percent=0.7,
    cat_vars=[],
    max_depth=5,
    keep_all=False,
    metric_diff=1,
    early_stopping=True,
    prune=True,
    num_restart=5,
    lik="gaussian",
    scale_value=None,
    verbose=False,
    debug=False,
    keep_only_best=True,
    softmax_select=False,
    random_seed=None,
):
    """
    This function runs the entire kernel search, calling helpers along the way.
    It is different from full_kernel_search() because it splits the data based
    on unit id into training and holdout for evaluation purposes.
    """

    # Set seed if requested
    if random_seed is not None:
        np.random.seed(random_seed)

    # Create initial dictionaries to insert
    search_dict = {}
    edge_list = []

    # Make sure the inputs are in the correct format
    X = X.to_numpy().reshape(-1, X.shape[1])
    Y = Y.to_numpy().reshape(-1, 1)

    # Flag for missing values
    x_idx = ~np.isnan(X).any(axis=1)
    y_idx = ~np.isnan(Y).flatten()

    # Get complete cases
    comp_X = X[x_idx & y_idx]
    comp_y = Y[x_idx & y_idx]

    X = comp_X
    Y = comp_y

    # Subset data
    unique_ids = np.unique(X[:, unit_idx])
    train_ids = np.random.choice(
        unique_ids,
        size=round(training_percent * len(unique_ids)),
        replace=False,
    )
    Y_holdout = Y[np.isin(X[:, unit_idx], train_ids, invert=True)]
    Y = Y[np.isin(X[:, unit_idx], train_ids)]
    X_holdout = X[np.isin(X[:, unit_idx], train_ids, invert=True), :]
    X = X[np.isin(X[:, unit_idx], train_ids), :]

    # Go through each level of depth allowed
    for d in range(1, max_depth + 1):
        if verbose:
            print(f"Working on depth {d} now")
        # If first level then there is no current dictionary to update
        if d == 1:
            search_dict = loc_kernel_search(
                X=X,
                Y=Y,
                kern_list=kern_list,
                cat_vars=cat_vars,
                depth=d,
                lik=lik,
                scale_value=scale_value,
                verbose=debug,
                num_restart=num_restart,
                X_holdout=X_holdout,
                Y_holdout=Y_holdout,
                split=True,
            )
        else:
            # Create temporary dictionary to hold new results
            temp_dict = search_dict.copy()
            for k in search_dict.keys():
                # Make sure to only search through the previous depth
                # and that it is a kernel we want to continue searching down
                # and it isn't constant
                if (
                    search_dict[k]["depth"] != d - 1
                    or search_dict[k]["try_next"] is False
                    or k == "constant"
                ):
                    continue

                # # Make sure to not continue the search for constant kernel
                # if k == 'constant':
                #     continue

                cur_kern = search_dict[k]["kernel"]

                new_res = loc_kernel_search(
                    X=X,
                    Y=Y,
                    kern_list=kern_list,
                    base_kern=cur_kern,
                    base_name=k,
                    cat_vars=cat_vars,
                    depth=d,
                    lik=lik,
                    scale_value=scale_value,
                    operation="sum",
                    prev_models=temp_dict.keys(),
                    verbose=debug,
                    num_restart=num_restart,
                    X_holdout=X_holdout,
                    Y_holdout=Y_holdout,
                    split=True,
                )
                temp_dict.update(new_res)

                # Update graph dictionary
                for k_ in new_res.keys():
                    edge_list += [(k, k_)]

                # For product break up base kernel and push in each possibility
                # else just simple product with single term
                op = "split_product" if cur_kern.name == "sum" else "product"
                new_res = loc_kernel_search(
                    X=X,
                    Y=Y,
                    kern_list=kern_list,
                    base_kern=cur_kern,
                    base_name=k,
                    cat_vars=cat_vars,
                    depth=d,
                    lik=lik,
                    scale_value=scale_value,
                    operation=op,
                    prev_models=temp_dict.keys(),
                    verbose=debug,
                    num_restart=num_restart,
                    X_holdout=X_holdout,
                    Y_holdout=Y_holdout,
                    split=True,
                )
                temp_dict.update(new_res)

                # Update graph dictionary
                for k_ in new_res.keys():
                    edge_list += [(k, k_)]

            # found_better = check_if_better_metric(search_dict, temp_dict)

            # Overwrite search dictionary with temporary results
            search_dict = temp_dict

        # Early stopping?
        if early_stopping and d > 1:
            found_better = check_if_better_metric(model_dict=search_dict, depth=d)

            # If no better kernel found then exit search
            if not found_better:
                if verbose:
                    print("No better kernel found in layer, exiting search!")
                # Prune best model
                if prune:
                    if verbose:
                        print("Pruning now")
                    search_dict = prune_best_model2(
                        search_dict,
                        depth=d,
                        lik=lik,
                        scale_value=scale_value,
                        verbose=verbose,
                        num_restart=num_restart,
                    )

                break
            else:
                None

        # Do we want to filter out results to conitnue searching in the future?
        # Only do this if it isn't the last layer
        if d != max_depth:
            # Filter out results from current depth to just keep best kernel
            # options
            if not keep_all:
                search_dict = keep_top_k(
                    search_dict, depth=d, metric_diff=metric_diff, split=True
                )

            # If softmax is model selection option then choose best model
            if softmax_select:
                model_info_list = [(i["bic"], k) for k, i in search_dict.items()]
                model_name_selected = softmax_kernel_selection(
                    bic_list=[x[0] for x in model_info_list],
                    name_list=[x[1] for x in model_info_list],
                )

                # Subset this depth to only model selected
                search_dict_copy = search_dict.copy()
                for k, v in search_dict_copy.items():
                    if v["depth"] == d and k != model_name_selected:
                        v["try_next"] = False
                        # search_dict.pop(k)

        else:  # d == max_depth
            # Prune best model
            if prune:
                if verbose:
                    print("Pruning now")
                search_dict = prune_best_model2(
                    search_dict,
                    depth=d,
                    lik=lik,
                    scale_value=scale_value,
                    verbose=verbose,
                    num_restart=num_restart,
                )

        if verbose:
            if d == max_depth:
                print("Reached max depth, ending search.")
            else:
                print("-----------\n")

    # Look for best model
    # best_model_name = min([(i[2], k) for k, i in search_dict.items()])[1]
    best_model_name = min([(i["bic"], i["depth"], k) for k, i in search_dict.items()])[
        2
    ]
    if verbose:
        print(best_model_name)

    # Variance decomposition of best model
    var_percent = calc_rsquare(
        search_dict[best_model_name]["model"]  # ,
        # best_model_name,
        # lik=lik
    )

    # Keep only the final best model?
    if keep_only_best:
        search_dict = {best_model_name: search_dict[best_model_name]}

    # Return output
    return {
        "models": search_dict,
        "edges": edge_list,
        "best_model": best_model_name,
        "var_exp": var_percent,
        "X_holdout": X_holdout,
        "Y_holdout": Y_holdout,
        "X": X,
        "Y": Y,
    }


def softmax_kernel_selection(bic_list, name_list):
    """
    Takes in BICs, normalizes, and returns an option
    """

    # print(bic_list)
    # print(name_list)

    # Set seed for reproducibility
    # np.random.seed(9102)

    # Filter out "bad" models
    # print(bic_list)
    name_list = [name_list[x] for x in range(len(bic_list)) if bic_list[x] != np.Inf]
    bic_list = [x for x in bic_list if x != np.Inf]

    # If there is just a single model then return that one
    if len(bic_list) == 1:
        return name_list[0]

    # Negate values because lower BIC is better
    bic_list = np.array([-x for x in bic_list])

    # Standardize the values to between 0 and 1
    norm_bic_list = (bic_list - min(bic_list)) / (max(bic_list) - min(bic_list))

    # Make a probability distribution
    prob_list = np.exp(norm_bic_list) / sum(np.exp(norm_bic_list))

    # Select one model
    model_selected = np.random.choice(a=np.arange(len(prob_list)), p=prob_list)

    return name_list[model_selected]


def softmax_kernel_search(
    X,
    Y,
    kern_list,
    num_trials=5,
    cat_vars=[],
    max_depth=5,
    lik="gaussian",
    verbose=False,
):
    # Set seed
    # np.random.seed(9102)

    # Set return variables
    best_bic = np.Inf
    best_search_dict = {}
    best_edge_list = []
    best_final_name = ""
    best_var_percent = []
    search_book = {}

    # Run through kernel space for a number of trials using softmax exploration
    for i in range(num_trials):
        search_dict, edge_list, best_name, var_percent = full_kernel_search(
            X=X,
            Y=Y,
            kern_list=kern_list,
            cat_vars=cat_vars,
            max_depth=max_depth,
            keep_all=True,
            early_stopping=False,
            prune=False,
            lik=lik,
            verbose=verbose,
            keep_only_best=False,  # True,
            softmax_select=True,
        )

        search_book[i] = search_dict

        print(best_name)
        print(search_dict[best_name][2])
        # Check if BIC is better
        if search_dict[best_name][2] < best_bic:
            print(f"Better model! {best_name}: {search_dict[best_name][2]}")
            best_bic = search_dict[best_name][2]
            best_search_dict = search_dict
            best_edge_list = edge_list
            best_final_name = best_name
            best_var_percent = var_percent

    return (
        best_search_dict,
        best_edge_list,
        best_final_name,
        best_var_percent,
        search_book,
    )
