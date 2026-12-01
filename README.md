# Min-Min with critical-machine local search

This Python project solves the static scheduling problem `R||Cmax`. Each row of the expected time to compute (ETC) matrix represents an independent task and each column represents a machine. `assignment[i]` is the zero-based machine index for task `i`. Since all tasks are available at the start and run without preemption, each machine can execute its assigned tasks consecutively, one at a time. Its load is the sum of their ETC entries. The makespan is the maximum load.

## Project structure

```text
Hybrid_HCSP/
├── data/
├── loader.py
├── evaluation.py
├── min_min.py
├── local_search.py
├── hybrid.py
├── visualization.py
├── main.py
├── results/
├── test_scheduling.py
├── requirements.txt
└── README.md
```

`scheduling.py` and `run_experiment.py` provide compatibility with earlier imports and commands.

## Run the experiment

From this directory, install NumPy and Matplotlib, run the hand-calculated tests, then run the benchmark.

```powershell
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B main.py
```

`--max-iterations` sets the local search limit, which defaults to 1,000 sweeps. A limit of zero reports the Min-Min schedule unchanged. Outputs go into `results/` by default. Use `--output-dir` for a different destination and `--instance` to point to another copy of the original benchmark file.

```powershell
python -B main.py --max-iterations 20 --output-dir results_limit20
```

## Benchmark

`B.u_c_lolo` has 1,024 tasks and 32 machines. It uses Braun generation parameters, a uniform distribution, a consistent ETC matrix, and low task and machine heterogeneity. The consistent matrix has the same machine speed ordering across tasks. [HCSP instance documentation](https://www.fing.edu.uy/inco/grupos/cecal/hpc/HCSP/HCSP_inst.htm)

The bundled [instance file](data/B.u_c_lolo) is a byte-for-byte copy from HCSP. It starts with `1024 32 0`. The first two integers give the dimensions, and the third is an extra header field. The remaining 32,768 lines each contain one ETC value. The first 32 entries are task 0 on machines 0 through 31, the next 32 are task 1, and so on. The loader reads the values in this order and reshapes them to `(1024, 32)`. [Original instance](https://github.com/chgogos/hcsp/blob/master/1024x32/B.u_c_lolo)

The instance SHA-256 is `3eaf21fe2eefcfb1c15759241c1c23207896c587e53d68983ed39473016488df`. The HCSP repository publishes an assignment with reference makespan **2085**. [Published reference assignment](https://github.com/chgogos/hcsp/blob/master/1024x32/B.u_c_lolo_CPR_2085%2C0.sol)

## How the hybrid works

1. **Min-Min** starts with zero loads. For each remaining task, it computes `ECT[i, j] = load[j] + ETC[i, j]` and finds the machine that finishes it earliest. It commits the earliest of those task-machine pairs and updates that machine's load. Ties use the lowest machine index for a task and the lowest task index among equal earliest finishes.
2. **Critical-machine local search** starts from the Min-Min assignment. Each sweep chooses the lowest-index machine with the maximum load. For every other machine, it considers moving each critical-machine task there and swapping each critical-machine task with each task already there. It accepts the candidate with the smallest strictly lower makespan. Repeated sweeps stop when there is no improvement or the sweep limit is reached. Equal candidate scores keep the first candidate in machine order, with Moves checked before Swaps for each destination and task indices considered in ascending order.

For a Move of task `i` from source `s` to destination `d`, the two new loads are `load[s] - ETC[i, s]` and `load[d] + ETC[i, d]`. For a Swap with task `k` on `d`, the new loads are `load[s] - ETC[i, s] + ETC[k, s]` and `load[d] - ETC[k, d] + ETC[i, d]`. Each candidate's makespan is the maximum of those two loads and the largest untouched machine load. The search computes the untouched maximum once per destination and updates only the two affected loads when it commits a candidate. A floating-point margin of machine epsilon times the task count times the current makespan treats small rounding differences as ties when deciding whether a candidate improves the current schedule.

## Functions

| Module | Function | Purpose |
| --- | --- | --- |
| `loader.py` | `load_hcsp_instance` | Reads the header, checks the number of ETC values, and builds the task-by-machine matrix. |
| `loader.py` | `validate_etc` | Converts input to a NumPy floating-point matrix and checks its dimensions and values. |
| `evaluation.py` | `calculate_machine_loads` | Validates the assignment vector and sums the assigned ETC entries per machine. |
| `evaluation.py` | `calculate_ect` | Adds the current machine loads to the matching ETC columns. |
| `evaluation.py` | `calculate_makespan` | Returns the largest load. |
| `min_min.py` | `min_min` | Builds the initial assignment and returns the assignment, loads, makespan, and runtime as a `Schedule`. |
| `local_search.py` | `move_makespans` | Computes the makespan for moving each source task to one destination. |
| `local_search.py` | `swap_makespans` | Computes a makespan for every source-task and destination-task pair. |
| `local_search.py` | `find_best_neighbor` | Scans the destinations and returns the best improving Move or Swap, or `None` if the sweep finds neither. |
| `local_search.py` | `critical_machine_local_search` | Copies the initial assignment, commits improving operations, and returns the final `Schedule`, operation counts, sweep count, stop reason, and convergence history as a `LocalSearchResult`. |
| `hybrid.py` | `run_hybrid` | Runs Min-Min and then local search, returning the initial `Schedule` and `LocalSearchResult`. |
| `visualization.py` | `write_csv` | Writes a header and data rows to a CSV file. |
| `visualization.py` | `export_results` | Computes the reference deviations and the improvement, then exports the metrics and schedules. |
| `visualization.py` | `plot_results` | Saves the makespan comparison, machine load comparison, and convergence chart. |
| `main.py` | `main` | Parses the command-line options, loads the benchmark, and runs the hybrid and output functions. |

## Hand validation

For `[[2, 5], [3, 4], [7, 3], [6, 7]]`, the Min-Min placement order is task 0 on machine 0, task 2 on machine 1, task 1 on machine 0, then task 3 on machine 1. This gives assignment `[0, 0, 1, 1]`, loads `[5, 10]`, and makespan 10. Moving task 2 or task 3 from machine 1 to machine 0 gives makespans 12 and 11. Swapping task 3 and task 1 gives loads `[2 + 6, 3 + 4] = [8, 7]` and the best makespan of 8.

For `[[2, 3], [4, 5], [6, 4]]` and assignment `[0, 0, 0]`, the loads are `[12, 0]`. The three possible Moves have makespans 10, 8, and 6, so best-improvement moves task 2 to machine 1. The tests also check that an untouched machine with the maximum load can block an apparent improvement from changing the other two loads.

## Results files

| File | Contents |
| --- | --- |
| `summary.csv` | Makespan, runtime, RPD, improvement, operation counts, local search sweeps, and stopping condition. |
| `assignments.csv` | The machine assigned to each task in both schedules. |
| `machine_loads.csv` and `machine_loads.png` | Per-machine loads for both schedules. |
| `convergence.csv` and `convergence.png` | Min-Min makespan at step 0 followed by the makespan after each accepted operation. |
| `makespan.png` | Min-Min and Hybrid makespans with the HCSP reference marked. |

`RPD = 100 × (makespan − reference) / reference`. `Improvement = 100 × (Min-Min makespan − Hybrid makespan) / Min-Min makespan`. The Hybrid runtime includes both phases, and `local_search_runtime_seconds` shows the second phase on its own. Timings are wall-clock measurements of the algorithms and exclude benchmark loading, CSV export, and plotting. The iteration count includes the final unsuccessful sweep when the search stops because no improving neighbor exists.
