"""The simulation gives every cell both treatment arms in its training split.

sim_data drew prob_treat from Beta(1, 1), so a cell could have every unit in
one arm (~18% of cells at 10 units), or lose an arm in the 80/20 split, and no
method could then learn a treatment effect. It now redraws until both arms
have training rows. Checked here:

  1. train_rows is simulate_split's split (the expression it replaced);
  2. every seed's training split has both arms, at the sizes where one-arm
     cells were common;
  3. a seed whose first draw already had both arms in training keeps that
     draw (so its data are as before the change), and any other seed gets a
     different draw;
  4. fewer than 2 units is an error rather than an endless redraw.

No pytest in this environment, so this runs directly:

    python tests/test_sim_treat_arms.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "examples", "simulations")
# The checkout's waveome, not an installed copy
sys.path.insert(0, ROOT)
sys.path.insert(0, SIM)
import sim_waveome_hpc_run as h  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = range(50)
SIZES = [(10, 2), (10, 4), (10, 16), (50, 2), (100, 4)]


def first_draw_one_arm(run_id, units, rate):
    """True if sim_data's first draw for this seed lacks an arm in training
    (so it is redrawn). The sweep uses fixed_num=False."""
    np.random.seed(run_id)
    treat_group = np.random.binomial(n=1, p=np.random.beta(a=1, b=1), size=units)
    num_obs = np.random.poisson(lam=rate, size=units)
    row_treat = np.repeat(treat_group, num_obs)
    return len(np.unique(row_treat[h.train_rows(len(row_treat), run_id)])) < 2


def design(run_id, units, rate):
    """sim_data's id / treat / time rows (no outcomes, so it is fast)."""
    df, _ = h.sim_data(rate=rate, num_units=units, kern_out=None, random_seed=run_id)
    return df


def check_train_rows():
    for n, seed in [(17, 0), (400, 3), (6400, 48)]:
        old = pd.DataFrame({"a": np.zeros(n)}).sample(frac=0.8, random_state=seed).index.to_numpy()
        assert np.array_equal(h.train_rows(n, seed), old), (n, seed)
    print("[ok] train_rows is the split simulate_split made before")


def check_both_arms():
    for units, rate in SIZES:
        for seed in SEEDS:
            df = design(seed, units, rate)
            train = df.iloc[h.train_rows(len(df), seed)]
            assert train.treat.nunique() == 2, (units, rate, seed)
    print(f"[ok] both arms in every training split ({len(SIZES)} sizes x {len(SEEDS)} seeds)")


def check_kept_and_redrawn():
    n_kept = n_redrawn = 0
    for units, rate in SIZES:
        for seed in SEEDS:
            np.random.seed(seed)
            treat = np.random.binomial(1, np.random.beta(1, 1), size=units)
            num_obs = np.random.poisson(rate, size=units)
            df = design(seed, units, rate)
            got_treat = df.groupby("id").treat.first()
            got_obs = df.groupby("id").size()
            first = (np.array_equal(got_treat.to_numpy(), treat[num_obs > 0])
                     and np.array_equal(got_obs.to_numpy(), num_obs[num_obs > 0])
                     and np.array_equal(got_treat.index.to_numpy(), np.flatnonzero(num_obs > 0)))
            if first_draw_one_arm(seed, units, rate):
                assert not first, (units, rate, seed)
                n_redrawn += 1
            else:
                assert first, (units, rate, seed)
                n_kept += 1
    assert n_redrawn > 0
    print(f"[ok] {n_kept} seeds keep their first draw; the other {n_redrawn} are redrawn")


def check_too_few_units():
    try:
        h.sim_data(num_units=1, kern_out=None, random_seed=0)
    except ValueError:
        print("[ok] one unit is an error, not an endless redraw")
    else:
        raise AssertionError("sim_data accepted one unit")


def main():
    check_train_rows()
    check_both_arms()
    check_kept_and_redrawn()
    check_too_few_units()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
