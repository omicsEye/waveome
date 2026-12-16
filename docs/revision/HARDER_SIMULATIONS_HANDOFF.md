# Harder simulations: handoff for the agent building them

Written 2026-12-15 for an agent that owns the harder-simulation work (reviewer
items R1.M2, R2.m4, R1.M3, R2.4, R1.M4, R2.m1, R1.m6): planning, building,
running on Pegasus through the author, monitoring, and fixing. The design is
settled; this file is the operational context that is not in it.

## 1. Read first, in this order

1. `CLAUDE.md` (repo root): standing rules. They apply in full.
2. `docs/revision/HARDER_SIMULATIONS_DESIGN.md`: the design. **All decisions in
   its section 9 are answered** (2026-12-15); its section 10 is the build order
   (R1-R7, R6b), each step with an acceptance check.
3. `docs/revision/IMPLEMENTATION_PLAN.md`, section "Frozen decisions": the
   statistic, the permutation null, BH pooling and the scoring are locked.
4. `docs/revision/TODO.md`, items A3 and A4: what was fixed in the main
   simulation harness, and why. The regimes must reuse those fixes.
5. `examples/simulations/sim_waveome_hpc_run.py`: the main harness the regime
   script imports from. Read `run_simulation`, the scoring functions
   (`LOG_FLOOR`, `kl_from_log_prob`, `calc_kl_nb`, `calc_kl_log_normal`,
   `log_count_prob`, `score_nb_gp`), `run_baseline`, the `fit_*` baselines,
   `lm_design`, `sim_data`, `train_rows`, `list_cells`, `run_cell`.
6. `examples/simulations/sim_waveome_hpc_script.sh`: the sbatch wrapper. Its
   comments record every Pegasus lesson so far.

## 2. Working rules (from CLAUDE.md and the author)

- **One build step at a time.** Implement one row of the design's section 10,
  run its acceptance check, report it, and stop for the author's review before
  the next.
- **Methodology is locked.** If a frozen decision or a design decision looks
  wrong, flag it and stop; do not change it silently.
- **Seed 9102** wherever new randomness is introduced (the design specifies
  `np.random.default_rng([9102, run_id])` for regime additions).
- **No `input()`**; batch runs must not hang.
- **Do not edit** `multioutput/` (copy what you need from
  `multioutput/benchmarks/simulation/effects.py` into the regime script), and
  never edit manuscript text.
- **Commits:** no "Co-Authored-By" trailer. Commit and push only when the
  author asks.
- **Long runs** happen on Pegasus, submitted by the author. Do not launch
  multi-hour runs locally.

## 3. Do not disturb the main sweep (running now)

The 7,200-cell main sweep was resubmitted on 2026-12-09 and will run for weeks
from the Pegasus checkout `/GWSPH/groups/rahlab/projects/waveome` (branch
`revision/simulation-rerun`). Each queued task reads
`examples/simulations/sim_waveome_hpc_run.py` when it starts, and stops at once
if the installed `waveome` library differs from that checkout's `waveome/`.
Therefore, until the main sweep has finished:

- **Never edit `sim_waveome_hpc_run.py` or anything under `waveome/`** on a
  branch that the Pegasus checkout could pull. The regime code goes in a new
  script, `examples/simulations/sim_regimes_hpc_run.py`, with its own sbatch
  wrapper, and imports from the main harness without changing it.
- **Do not reinstall the shared venv** (`/GWSPH/groups/rahlab/venvs/waveome`).
  A library change (possible only for regime D's ZINB likelihood, design
  section 6) waits for the main sweep to finish.
- **On Pegasus, run regime jobs from a separate clone**, e.g.
  `/GWSPH/groups/rahlab/projects/waveome-regimes`, never from the sweep
  checkout. The shared venv's library passes the regime script's stale-install
  check as long as `waveome/` is unchanged.
- The regime sweep competes with the main sweep for the queue; when to submit
  it is the author's call (design section 10, R7).

## 4. Branch and working copy

Work on branch `revision/harder-sims`, created from `revision/simulation-rerun`,
in its own git worktree so that it does not collide with the manuscript work
going on in the main working copy at the same time. Merge back only when the
author asks.

## 5. Local environment

- Conda env `waveome`; `waveome` is an editable install of the main working
  copy. Tests insert their checkout's root on `sys.path` so that they import
  that checkout's library; new tests must do the same.
- No pytest: each test file runs as `python tests/<file>.py` and ends with
  "all checks passed". Follow the pattern of `tests/test_sim_kl.py`.
- Ray: give every process its own short temp dir
  (`RAY_TMPDIR=/tmp/ray_<short>`; macOS caps socket paths at 104 characters),
  or parallel runs delete each other's session files.
- Pass `num_processes` / `num_jobs` explicitly to anything that starts Ray
  (`permutation_significance`, `penalized_optimization`, `run_search`). With
  the default, Ray starts a worker per core on the machine; on a Pegasus node
  that ran a 16 GB job out of memory.
- Local statsmodels is 0.14.6; Pegasus has 0.15.0 (pandas 2.3.3 and gpflow
  2.9.1 on both). Pegasus has Ray 2.59, local 2.46: Ray configuration cannot be
  tested locally.

## 6. Pegasus: what the author runs, and the lessons so far

You cannot reach Pegasus. Give the author exact commands to paste, and ask for
the output.

- Every login: `module load gcc/12.2.0 python3/3.10.11`, then
  `. /GWSPH/groups/rahlab/venvs/waveome/bin/activate`. Without the modules the
  venv's Python fails (`libpython3.10.so.1.0` not found).
- Paths start with `/GWSPH/groups/rahlab/...` (not `/groups/...`).
- Partition `cpu` (14-day limit, nodes with at least 96 GB). `--array` chunks of
  at most 1,000; use a `TASK_OFFSET` for longer ranges, as the main script does.
- **Use `sbatch --wrap` or a script, not `srun`, for anything over a few
  minutes**: an SSH drop kills `srun`.
- **A job's exit state is that of its last command**: print the Python exit
  code explicitly (`echo "exit: ${PIPESTATUS[0]}"`) rather than trusting
  `COMPLETED`.
- **Ray temp dir on `/local`.** A node's `/tmp` is an in-memory root
  filesystem (43 GB, shared by every job on the node) that filled up and killed
  tasks ("No space left on device"). `/local` is a 697 GB local disk. Copy the
  `RAY_TMPDIR` block of `sim_waveome_hpc_script.sh`.
- Ray may misjudge free memory on a busy node and refuse to start ("Attempting
  to cap object store memory ... minimum allowed is"). It was seen once, in a
  test job; resubmitting fixed it.
- Memory: the main grid's 500 units x rate 16 cells needed 8 CPUs and 90 GB.
  Fewer CPUs per task means fewer parallel model copies and less memory.
- Failed tasks are found by comparing the expected cells with the pickles and
  the queue (`squeue -r -h -o "%F %K %T"`, mapping each array job to its size
  and offset), then `sacct -j <job>_<task> --format=JobID%22,State,ExitCode,Elapsed,ReqMem,MaxRSS`
  and the task's `.err` log.
- MATLAB R2023a runs in batch jobs with a license, and `mex` is present
  (`module load matlab/2023a`); 2021b and 2018b also exist (design decision 6).

## 7. Interfaces with the rest of the revision

- The main sweep's outputs (`sim_aggregate.py` on the new cells) supply each
  regime's reference condition: the design pairs every regime cell with the
  main-grid cell of the same size, noise and seed.
- Manuscript text is written by the author; another session is drafting the
  main-simulation methods text now. For the regimes, record what the text will
  need (settings, scoring, failure rates, exclusions, deviations) in a new
  `docs/revision/MANUSCRIPT_HARDER_SIMULATIONS.md`, in the style of
  `docs/revision/MANUSCRIPT_SIMULATION_CHANGES.md`, and hard-code no result
  numbers.
- Keep `docs/revision/HARDER_SIMULATIONS_DESIGN.md` current: any change the
  build forces is recorded there, flagged to the author first if it touches a
  decision.
