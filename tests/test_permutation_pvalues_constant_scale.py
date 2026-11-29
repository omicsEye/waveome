"""calc_permutation_pvalues when every test in a stratum shares one null SD.

The quantile regression's design is [1, null SD]. When the null SD does not
vary -- a stratum with a single live test, or tests with identical nulls --
statsmodels' add_constant saw the SD column as a constant and did not add
the intercept, so the fit had one coefficient and reading the second raised
IndexError. Checked here:

  1. a single live test: its p-value matches its own empirical tail;
  2. several tests with identical nulls: no error, and their p-values are
     the same as for a single one of them.

No pytest in this environment, so this runs directly:

    python tests/test_permutation_pvalues_constant_scale.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from waveome.utilities import calc_permutation_pvalues  # noqa: E402

SEED = 9102


def check_single_test():
    draws = np.random.default_rng(SEED).normal(2.0, 1.5, 500)
    centred = draws - np.median(draws)
    for q in [0.5, 0.9, 0.98]:
        obs = np.median(draws) + np.quantile(centred, q)
        p = calc_permutation_pvalues({"a": obs}, {"a": draws}).loc["a", "p_value"]
        p_emp = np.mean(centred >= np.quantile(centred, q) - 1e-3)
        assert abs(p - p_emp) < 0.03, (q, p, p_emp)
        print(f"[ok] single test at the {q:.0%} quantile: p {p:.3f}, empirical {p_emp:.3f}")


def check_identical_nulls():
    draws = np.random.default_rng(SEED).normal(0.0, 1.0, 200)
    obs = {"a": 0.0, "b": 1.5, "c": 3.0}
    many = calc_permutation_pvalues(obs, {k: draws for k in obs})["p_value"]
    for k, v in obs.items():
        one = calc_permutation_pvalues({k: v}, {k: draws}).loc[k, "p_value"]
        assert abs(many[k] - one) < 0.03, (k, many[k], one)
    assert many["a"] > many["b"] > many["c"], many
    print(f"[ok] identical nulls: p {many.round(3).to_dict()}")


def main():
    check_single_test()
    check_identical_nulls()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
