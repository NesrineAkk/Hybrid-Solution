# Min-Min with critical-machine search

This Python project solves the static scheduling problem `R||Cmax`. Each row of the expected time to compute (ETC) matrix represents an independent task and each column represents a machine. `assignment[i]` is the zero-based machine index for task `i`. Since all tasks are available at the start and run without preemption, each machine can execute its assigned tasks consecutively, one at a time. Its load is the sum of their ETC entries. The makespan is the maximum load.

## Project structure

```text
Hybrid_HCSP/
├── data/
│   └── 1024x32/
├── loader.py
├── evaluation.py
├── min_min.py
├── local_search.py
├── tabu_search.py
├── search_measurement.py
├── hybrid.py
├── visualization.py
├── main.py
├── batch_experiment.py
├── run_hcsp_study.py
├── study_experiments.py
├── study_analysis.py
├── docs/
├── results_comparison/
├── results/
├── results_tabu/
├── results_suite/
├── results_study/
├── test_scheduling.py
├── test_tabu_search.py
├── test_search_measurement.py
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

`python -B main.py` runs all three methods on `B.u_c_lolo`. It runs Min-Min once, then runs critical-machine local search and Tabu Search serially from that same assignment. The command prints the comparison and saves the combined files to `results_comparison/`. `--search all` selects the same mode explicitly.

Use `--search local` to run Min-Min with critical-machine local search and write to `results/`. Use `--search tabu` to run Min-Min with Tabu Search and write to `results_tabu/`. The earlier command `python -B run_experiment.py` defaults to local search. `--tabu-tenure` controls how many sweeps a return assignment stays tabu and defaults to 7.

`--max-iterations` defaults to 1,000 sweeps for either search. A limit of zero reports the Min-Min schedule unchanged. Use `--output-dir` for a different destination and `--instance` to point to another copy of the original benchmark file.

```powershell
python -B main.py --max-iterations 20 --output-dir results_limit20
python -B main.py --search local
python -B main.py --search tabu
python -B main.py --search tabu --tabu-tenure 5 --max-iterations 100 --output-dir results_tabu_100
```

## Benchmark

`B.u_c_lolo` has 1,024 tasks and 32 machines. It uses Braun generation parameters, a uniform distribution, a consistent ETC matrix, and low task and machine heterogeneity. The consistent matrix has the same machine speed ordering across tasks. [HCSP instance documentation](https://www.fing.edu.uy/inco/grupos/cecal/hpc/HCSP/HCSP_inst.htm)

The bundled [instance file](data/B.u_c_lolo) is a byte-for-byte copy from HCSP. It starts with `1024 32 0`. The first two integers give the dimensions, and the third is an extra header field. The remaining 32,768 lines each contain one ETC value. The first 32 entries are task 0 on machines 0 through 31, the next 32 are task 1, and so on. The loader reads the values in this order and reshapes them to `(1024, 32)`. [Original instance](https://github.com/chgogos/hcsp/blob/master/1024x32/B.u_c_lolo)

The instance SHA-256 is `3eaf21fe2eefcfb1c15759241c1c23207896c587e53d68983ed39473016488df`. The HCSP repository publishes an assignment with reference makespan **2085**. [Published reference assignment](https://github.com/chgogos/hcsp/blob/master/1024x32/B.u_c_lolo_CPR_2085%2C0.sol)

## Run the full HCSP suite

The `data/1024x32/` directory includes all 24 original ETC files and their published CPR assignments. Each instance has 1,024 tasks and 32 machines. The batch runner recomputes the reference makespan to the hundredth from the published assignment for each instance and uses it for RPD. The summary records the source solution filename. [Pinned HCSP source](https://github.com/chgogos/hcsp/tree/6bcdd85199b65fbeb591a4a795214ec026c4acc4/1024x32)

```powershell
python -B batch_experiment.py
```

The runner builds Min-Min once per instance and passes that assignment to both search methods. Runs are serial and algorithm runtimes exclude file I/O. The two searches each default to a maximum of 1,000 sweeps and Tabu Search defaults to a tenure of 7. The summary reports the actual sweep count for each run. Repeat `--instance` to select a subset, and use `--max-iterations`, `--tabu-tenure`, and `--output-dir` to configure the run.

```powershell
python -B batch_experiment.py --instance A.u_c_hihi --instance B.u_i_lolo --max-iterations 100 --tabu-tenure 5 --output-dir results_subset
```

The default `results_suite/` output includes `summary.csv` with metrics for each instance and method, `assignments.csv` and `machine_loads.csv` with the resulting schedules, `convergence.csv` with each search trajectory, and `rpd_comparison.png` with the RPD comparison across the suite.

## Project reports

- Compare the tuned methods across all 24 instances, including the held-out time and evaluation-budget results. [Benchmark comparison PDF](docs/HCSP_24_Instance_Report.pdf) · [LaTeX source](docs/HCSP_24_Instance_Report.tex)
- Follow the solvers, measurement and study code, worked examples, and complete source listings. [Code guide PDF](docs/HCSP_Code_Guide.pdf) · [LaTeX source](docs/HCSP_Code_Guide.tex)

## Search behavior and budget study

The tuning split and selection rule were fixed before running the new parameter grid. The six tuning cases are `A.u_c_hihi`, `B.u_c_lolo`, `A.u_i_hilo`, `B.u_i_lohi`, `A.u_s_lohi`, and `B.u_s_hilo`. This gives one Ali and one Braun case for each consistency type, covers all four task/machine heterogeneity combinations, and includes the original `B.u_c_lolo` case. The remaining eighteen cases form the held-out comparison set. The original `results_suite/` outputs describe the earlier 7-tenure, 1,000-sweep experiment.

Tuning tests tenures 3, 5, 7, 10, 15, and 20 with sweep limits 100, 250, 500, 1,000, and 2,000. A configuration is eligible when its mean tuning RPD is within **0.50 percentage points** of the lowest grid mean. Among eligible configurations, selection minimizes median evaluated neighbors, then median search time, then sweep limit, then tenure. The half-point margin is a practical tolerance chosen before tuning; the candidate count is a deterministic measure of search work. Held-out outcomes play no role in the selection.

The grid selected **tenure 20 and 2,000 sweeps**. This setting had mean tuning RPD of **5.941%** and a median of **165,065,210** evaluations. The minimum mean RPD was 5.928% at tenure 10 and 2,000 sweeps. That setting evaluated a median of 170,962,411 candidates. The former tenure 7 and 1,000 sweeps used a median of 87,019,952 evaluations for 7.534% mean tuning RPD. Every 1,000-sweep setting was outside the prescribed quality tolerance, so the trade-off favors the longer search for this study. The ordinary `main.py` experiment retains its original settings.

### Reproduce the study

```powershell
python -B -m unittest -v
python -B run_hcsp_study.py --stage tune
python -B run_hcsp_study.py --stage evaluate --repeats 2
python -B run_hcsp_study.py --stage analyze
```

`--stage all` runs these study stages in order. Use `--output-dir PATH` to keep a separate run, and use `--time-budgets` or `--evaluation-budgets` to change the resource ceilings before evaluation. The tuning stage saves the selected setting in `study_config.json`, which the evaluation stage reads. The 180 sensitivity rows are deterministic prefixes of 36 runs with the maximum sweep limit. Each timing repetition rebuilds one Min-Min start for both searches. Timing varies with machine and system load, while deterministic quality and evaluation counts can be compared across repetitions.

### Comparison protocols

| Protocol | Design |
| --- | --- |
| A · Natural stopping | Both searches start at the same Min-Min assignment. Each uses the selected sweep cap. Local Search can stop at a local optimum, and Tabu Search may stop when its tabu policy leaves no admissible candidate. The study reports all 24 cases descriptively and the 18 held-out cases separately. |
| B · Equal search time | Held-out runs have deadlines of 0.5, 1, 2, 5, and 10 seconds, excluding Min-Min. The shorter deadlines are sampled from each independent trajectory at the longest deadline. A prefix returns the best accepted state available by its deadline. A smaller deadline records work at its last completed sweep, and the actual longest run records any counted work from its interrupted sweep. A natural early stop returns its observed runtime and final state. |
| C · Equal candidate evaluations | Held-out cases share ceilings of 1, 5, 10, and 25 million scored neighbors, plus a case-specific ceiling equal to Local Search's work in protocol A. A sweep starts only if its entire Move and Swap neighborhood fits. The recorded work can be below the ceiling, and an early natural stop is valid. |

B and C use resource-only ceilings instead of the sweep cap from A. The runner reuses a trajectory prefix when it spans the requested deterministic search budget. A timed search checks its deadline between destination batches and again at acceptance. A destination batch or final return can take the observed wall time slightly past the deadline, while the incumbent excludes an edit completed after it. No restarts are used. Runtime samples exclude detailed signature collection and sorting. The detailed passes and their sorting times are reported separately.

### Correctness and behavior checks

Both searches copy the shared Min-Min assignment. The common candidate scorer calculates new makespans from the two changed machine loads and the largest untouched load. For tied maximum loads, the smallest-index critical machine is selected. An untouched equally loaded machine still caps the candidate score. A strictly improving two-machine edit would have to reduce all tied maximum loads, so two tied critical machines must participate in the same edit and three or more ties cannot be resolved in one strict step. Tabu Search can accept a plateau step while keeping its earlier incumbent.

The tests check candidate scores and committed loads against full load recomputation. The study also rebuilds the loads from returned assignments at the ETC file's hundredth-unit precision. The original searches keep their established Move, Swap, aspiration, tie-breaking, and incumbent policies. The new controls provide optional measurement, a timed cutoff that discards a late edit, and a whole-sweep evaluation ceiling.

Each scored Move or Swap counts as an evaluation, including a candidate later rejected by Tabu memory. Signature tracking uses reproducible 64-bit fingerprints updated by XOR of the changed task/machine terms. Candidate fingerprints are counted across all sweeps. A repeated evaluation is a candidate seen in an earlier score, while a repeated acceptance is a state already visited, including the initial assignment. The fingerprint seed affects bookkeeping only. Collisions are possible, and the study treats these counts as fingerprint-based estimates. A tabu rejection is a forbidden candidate that failed aspiration. An aspiration activation is a forbidden candidate admitted by the global-incumbent threshold, whether or not it wins the sweep.

Strictly improving Local Search cannot return to the same accepted state because that state has the same objective each time. It can still score the same rejected candidate in different sweeps. Tabu's short-term memory discourages immediate reversals and can still permit longer cycles. Its incumbent history is distinct from the trajectory of accepted scores. The escape analysis records the first time Tabu beats a naturally terminated Local Search objective and the equal or worsening steps preceding that crossing.

### Study outputs and interpretation

| Output under `results_study/` | What it records |
| --- | --- |
| `final_benchmark.csv`, `runtime_repetitions.csv` | Protocol A results and the underlying timing samples. |
| `parameter_sensitivity.csv`, `parameter_sensitivity_summary.csv` | The 180 tuning observations and 30 configuration summaries. |
| `equal_runtime.csv`, `equal_evaluations.csv` | Protocol B and C results, requested and consumed budgets, and prefix markers. |
| `search_behavior.csv`, `convergence.csv` | Search counters and measured trajectories. Hash timing appears separately from algorithm timing. |
| `statistical_analysis.csv`, `paired_differences.csv`, `local_optimum_escapes.csv` | Normalized statistics, paired outcomes, and trace evidence of crossing local optima. |
| `machine_loads.csv`, `figures/` | Machine workload data and comparative figures. |

The paired inference uses Local-minus-Tabu RPD differences on the held-out natural-stop comparison. The exact conditional Wilcoxon test omits zero differences and gives tied magnitudes average ranks. Positive rank-biserial effects favor Tabu. The result is exploratory because inference assumes independent pairs and sign symmetry around zero under the null, and this benchmark has structured factors. The paired sign test is reported as a sensitivity check. [Wilcoxon test and conditional inference](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/wilcox.test.html)

### Measured results

Natural stopping on the 18 held-out instances gave the following results. The runtime column is the median of the per-instance median total runtimes from two repetitions. SD is the sample standard deviation across the 18 instance RPDs.

| Method | Mean RPD | Median RPD | RPD SD | Mean gain over Min-Min | Median total time | Mean evaluated neighbors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Min-Min | 20.06% | 18.54% | 7.19 pp | 0.00% | 0.072 s | 0 |
| Min-Min + Local Search | 9.71% | 9.01% | 3.36 pp | 8.35% | 0.450 s | 57.33 million |
| Min-Min + Tabu Search | 5.78% | 5.57% | 1.42 pp | 11.58% | 5.546 s | 156.96 million |

Tabu won **16**, tied **two**, and lost **zero** among the held-out natural-stop comparisons. Across all 24 cases it won 22 and tied two. The held-out mean paired gap was 3.92 percentage points in Tabu's favor. The conditional signed-rank result was W = 0, two-sided p = 0.00003052, and rank-biserial effect = +1.00 across the 16 nonzero pairs. This describes the observed paired direction on the benchmark under the assumptions above.

The budget comparison shows how strongly that result depends on the available search effort. Tabu won eight of 18 cases at 0.5 seconds and 17 of 18 at 10 seconds. It won 11 and tied seven at the common 25-million-neighbor ceiling. With the ceiling matched to each case's natural Local Search effort, Tabu tied 17 and lost one. In these runs most natural-stop gains emerged when Tabu could keep searching past the work used by Local Search. [Budget statistics](results_study/statistical_analysis.csv) · [Budget curves](results_study/figures/equal_budget_quality.png)

On the held-out cases, Local Search scored 74,200 repeated candidates (0.0072% of evaluations), and Tabu Search scored 866,732 (0.0307%). Both had zero repeated accepted states on the 24 natural-stop cases. Tabu's filter rejected 23,665,350 scored candidates and admitted 106,095 otherwise tabu candidates through aspiration on the held-out runs. It accepted 29,474 improving, 4,372 equal, and 2,154 worsening steps there. The separate median fingerprint aggregation time was 0.390 s for Local and 6.524 s for Tabu. These counters show that avoiding an immediate return can coexist with repeatedly **scoring** candidates. [Behavior counts](results_study/search_behavior.csv)

On held-out `A.u_i_lolo`, Local Search stopped at 57.30. Tabu accepted an equal step at 57.30 on sweep 5, reached 57.27 on sweep 6, and eventually reached 51.40. On `A.u_i_hihi`, Tabu's current makespan rose from 5,372,212.00 to 5,381,421.73 on sweep 589. The incumbent held at 5,372,212.00 until sweep 591, when it reached 5,372,094.91 and beat the Local Search stopping result. These trajectories show improvements after non-improving steps under this policy. The necessity of individual steps and the isolated effect of tenure remain untested. [Escape records](results_study/local_optimum_escapes.csv) · [Convergence by sweep, time, and evaluation count](results_study/figures/convergence_A.u_i_lolo.png)

The experiments use synthetic ETC matrices and two established optimization strategies. Local Search can stop at a local optimum. Tabu Search can incur extra computational cost and revisit states. Global optimality and transfer to deployed cloud workloads remain unestablished. Conclusions apply to the measured instances, resource ceilings, and configuration.

## How the searches work

- **Min-Min** starts with zero loads. For each remaining task, it computes `ECT[i, j] = load[j] + ETC[i, j]` and finds the machine that finishes it earliest. It commits the earliest of those task-machine pairs and updates that machine's load. Ties use the lowest machine index for a task and the lowest task index among equal earliest finishes.
- **Critical-machine local search** starts from the Min-Min assignment. Each sweep chooses the lowest-index machine with the maximum load. For every other machine, it considers moving each critical-machine task there and swapping each critical-machine task with each task already there. It accepts the candidate with the smallest strictly lower makespan. Repeated sweeps stop when there is no improvement or the sweep limit is reached. Equal candidate scores keep the first candidate in machine order, with Moves checked before Swaps for each destination and task indices considered in ascending order.
- **Tabu Search** uses the same critical-machine Moves, Swaps, and tie order. It chooses the admissible candidate with the smallest makespan, which can equal or exceed the current makespan. After a Move, returning the moved task to its former machine is tabu for the next `tabu_tenure` sweeps. A Swap makes both return assignments tabu. For example, a return assignment made tabu in sweep 1 with tenure 2 is tabu in sweeps 2 and 3 and eligible again in sweep 4. A candidate that uses any tabu assignment is admissible under aspiration if it strictly improves the best makespan seen so far. The search stops at the sweep limit or when it finds no admissible neighbor. It returns the best schedule seen, which is at least as good as the Min-Min start.

For a Move of task `i` from source `s` to destination `d`, the two new loads are `load[s] - ETC[i, s]` and `load[d] + ETC[i, d]`. For a Swap with task `k` on `d`, the new loads are `load[s] - ETC[i, s] + ETC[k, s]` and `load[d] - ETC[k, d] + ETC[i, d]`. Each candidate's makespan is the maximum of those two loads and the largest untouched machine load. Each search computes the untouched maximum once per destination and updates only the two affected loads when it commits a candidate. A floating-point margin of machine epsilon times the task count times the makespan being compared treats small rounding differences as ties. Local search checks improvement against the current makespan. Tabu Search checks aspiration and incumbent updates against the best makespan seen.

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
| `local_search.py` | `critical_neighborhoods` | Supplies the Move and Swap candidates for each destination and their resulting makespans. |
| `local_search.py` | `improvement_threshold` | Computes the strict improvement threshold with a floating-point margin. |
| `local_search.py` | `apply_neighbor` | Applies a Move or Swap to the assignment and updates its two affected loads. |
| `local_search.py` | `find_best_neighbor` | Scans the destinations and returns the best improving Move or Swap, or `None` if the sweep finds neither. |
| `local_search.py` | `critical_machine_local_search` | Copies the initial assignment, commits improving operations, and returns the final `Schedule`, operation counts, sweep count, stop reason, and convergence history as a `LocalSearchResult`. |
| `tabu_search.py` | `find_best_admissible_neighbor` | Applies tabu status and aspiration when choosing the lowest-makespan candidate. |
| `tabu_search.py` | `tabu_search` | Updates tabu status after each accepted operation and returns the best schedule and both histories as a `TabuSearchResult`. |
| `hybrid.py` | `run_hybrid` | Runs Min-Min and then local search, returning the initial `Schedule` and `LocalSearchResult`. |
| `hybrid.py` | `run_tabu_hybrid` | Runs Min-Min and then Tabu Search, returning the initial `Schedule` and `TabuSearchResult`. |
| `hybrid.py` | `run_comparison` | Runs Min-Min once and returns the initial schedule and the two search results from that starting assignment. |
| `visualization.py` | `write_csv` | Writes a header and data rows to a CSV file. |
| `visualization.py` | `export_results` | Computes the reference deviations and the improvement, then exports the metrics and schedules. |
| `visualization.py` | `plot_results` | Saves the makespan comparison, machine load comparison, and convergence chart. |
| `visualization.py` | `plot_comparison` | Plots the makespans, machine loads, and search trajectories for the combined comparison. |
| `visualization.py` | `plot_suite_rpd` | Plots RPD for each of the three methods across the selected benchmarks. |
| `main.py` | `main` | Parses the command-line options, loads the benchmark, and runs the hybrid and output functions. |
| `batch_experiment.py` | `load_case` | Loads one ETC matrix and computes the reference makespan from its published assignment. |
| `batch_experiment.py` | `run_cases` | Runs and exports the three-method comparison for the supplied cases. |
| `batch_experiment.py` | `run_suite` | Runs both searches from the same Min-Min start for each selected instance and exports their results. |
| `batch_experiment.py` | `main` | Parses the batch options and starts the suite run. |

## Hand validation

For `[[2, 5], [3, 4], [7, 3], [6, 7]]`, the Min-Min placement order is task 0 on machine 0, task 2 on machine 1, task 1 on machine 0, then task 3 on machine 1. This gives assignment `[0, 0, 1, 1]`, loads `[5, 10]`, and makespan 10. Moving task 2 or task 3 from machine 1 to machine 0 gives makespans 12 and 11. Swapping task 3 and task 1 gives loads `[2 + 6, 3 + 4] = [8, 7]` and the best makespan of 8.

For `[[2, 3], [4, 5], [6, 4]]` and assignment `[0, 0, 0]`, the loads are `[12, 0]`. The three possible Moves have makespans 10, 8, and 6, so best-improvement moves task 2 to machine 1. The tests also check that an untouched machine with the maximum load can block an apparent improvement from changing the other two loads.

For `[[5, 11, 5], [12, 12, 3], [4, 7, 12]]`, Min-Min gives assignment `[2, 2, 0]`, loads `[4, 0, 8]`, and makespan 8. Tabu Search first moves task 0 from machine 2 to machine 0, raising the makespan to 9. It then moves task 2 from machine 0 to machine 1, giving loads `[5, 7, 3]` and makespan 7. The current makespan history is `[8, 9, 7]` and the best-so-far history is `[8, 8, 7]`. A one-sweep limit returns the original Min-Min assignment in this example.

## Results files

| File | Contents |
| --- | --- |
| `summary.csv` | Makespan, runtime, RPD, improvement, operation counts, sweeps, and stopping condition. The combined comparison gives one row for each of the three methods and records `tabu_tenure` for Tabu Search. |
| `assignments.csv` | The machine assigned to each task in each reported schedule. |
| `machine_loads.csv` and `machine_loads.png` | Per-machine loads for the reported schedules. |
| `convergence.csv` and `convergence.png` | Min-Min makespan at step 0 followed by the makespan after each accepted operation. The combined comparison identifies each search, and Tabu Search reports the current and best-so-far makespans. |
| `makespan.png` | Makespans for the reported schedules with the HCSP reference marked. |
| `rpd_comparison.png` | RPD of the three methods in the combined comparison. |

`RPD = 100 × (makespan − reference) / reference`. `Improvement = 100 × (Min-Min makespan − Hybrid makespan) / Min-Min makespan`. The total runtime for each hybrid includes Min-Min and its search phase. `search_runtime_seconds` in combined results and `local_search_runtime_seconds` in single-hybrid results show the second phase on its own. Timings are wall-clock measurements of the algorithms and exclude benchmark loading, CSV export, and plotting. The iteration count includes the final unsuccessful sweep when local search reports `no_improving_neighbor` or Tabu Search reports `no_admissible_neighbor`. Tabu operation counts cover every accepted step, and its exported assignment, loads, and makespan describe the best schedule found.
