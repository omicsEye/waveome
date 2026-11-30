"""List the sweep cells whose data changed when sim_data began requiring both
treatment arms in the training split.

Before that change a cell could have every unit in one arm (prob_treat is
drawn from Beta(1, 1)), or lose an arm in the 80/20 split, and then had no
treatment contrast to learn from. sim_data now redraws until both arms have
training rows. A seed whose first draw already had them is unchanged, so only
the cells listed here have new data: their finished results are stale and
they must be rerun.

Prints, for each SIZE, the array task ids to resubmit (sim_waveome_hpc_script.sh
with CELLS_PER_TASK=1, in TASK_OFFSET chunks of 1000). With --files, prints
only the existing files of those cells, one per line, to delete before
resubmitting: the pickle and any permutation / search checkpoint, which hold
results from the old data. Run from examples/simulations, after the running
sweep has finished:

    python sim_redrawn_cells.py
    python sim_redrawn_cells.py --files ./sim_waveome_output/cells
"""
import argparse
import os

import numpy as np

import sim_waveome_hpc_run as h


def first_draw_one_arm(run_id, units, rate):
    """True if sim_data's first draw for this seed lacks an arm in training,
    i.e. if sim_data now redraws it (the sweep uses fixed_num=False)."""
    np.random.seed(run_id)
    prob_treat = np.random.beta(a=1, b=1)
    treat_group = np.random.binomial(n=1, p=prob_treat, size=units)
    num_obs = np.random.poisson(lam=rate, size=units)
    row_treat = np.repeat(treat_group, num_obs)
    return len(np.unique(row_treat[h.train_rows(len(row_treat), run_id)])) < 2


def cell_name(run_id, rate, units, epsilon, alpha):
    return f"cell_rate{rate:g}_units{units}_eps{epsilon:g}_alpha{alpha:g}_run{run_id}.pickle"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--num-replicates", type=int, default=50)
    ap.add_argument("--files", metavar="CELL_DIR",
                    help="print only the existing files of those cells")
    args = ap.parse_args()

    for size in ["large", "small"]:
        cells = h.list_cells(args.num_replicates, size)
        tasks = [i + 1 for i, (run_id, rate, units, _, _) in enumerate(cells)
                 if first_draw_one_arm(run_id, int(units), rate)]
        if args.files:
            for t in tasks:
                base = os.path.join(args.files, cell_name(*cells[t - 1]))
                for path in [base, base + ".perm.csv", base + ".search", base + ".tmp"]:
                    if os.path.exists(path):
                        print(path)
            continue
        print(f"{size}: {len(tasks)} of {len(cells)} cells to rerun")
        for offset in range(0, len(cells), 1000):
            chunk = [t - offset for t in tasks if offset < t <= offset + 1000]
            if chunk:
                print(f"  TASK_OFFSET={offset} --array={','.join(map(str, chunk))}")


if __name__ == "__main__":
    main()
