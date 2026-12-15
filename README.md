# CycleLab

**How many chiplet transfers does a periodic assignment need to meet a strain limit?**
CyclePareto searches the transfer–strain frontier. Reusable peak-to-valley inequalities
certify lower bounds for the reduced elastic model. CycleOpt handles longer calendars
under a fixed cap. A separate finite-volume and elastic-solid replay evaluates specific
assignments. The work calculations use the temperature history at each solder joint.

This repository contains the scientific kernels, projected benchmarks, protocol inputs,
evaluation data and tools for two reproducibility tasks.

* **Recalculate the article results.** No installation, network, cluster or optimizer run is needed.
* **Run the methods again.** Each command takes an explicit calendar, arm and seed. Raw traces
  are optional because the exact input calendars are supplied.

## Recalculate the paper results

Use CPython 3.11 or later with the standard library including `lzma`. Run from the repository root.
The v6.3 verifier checks 400 peak-temperature searches, 538 matched solid replays
and 18 mesh refinements using stored observations. Fresh runs are described below.

```sh
python -I -S -B verify.py --out results
python -I -S -B aggregate.py development > development.json
python -I -S -B aggregate.py held > held.json
```

The verifier checks the file inventory, rejoins the paired observations, recalculates
frontier metrics, exact sign-flip probabilities and Holm adjustments, and regenerates
the bilingual tables and plots. A failed check exits with a nonzero status.

| Output | Interpretation |
|---|---|
| `results/numbers.json` | Numerical fields in the article, keyed by quantity |
| `results/tests.csv` | 224 tests in 26 families plus 8 paired peak-temperature contrasts in 2 families. Positive effects favor the named strain method for peak comparisons and the proposed method otherwise |
| `results/fronts.csv` | Endpoints at 4,000 and 16,000 evaluations for seven methods and 2,800 case–seed–method trajectories |
| `results/en/` and `results/zh/` | Vector figure and table fragments (20 per language) |
| `results/decision-profiles.pdf` | Per-workload transfer brackets and time-to-target bands for the seven methods |
| `development.json` and `held.json` | Per-case effects, two independent 36-test families and descriptive cross-budget HV comparisons |

The development panel has 12 cases and 20 paired seeds per method. The held-out search panel
has 16 additional executions and 10 seeds per method. Each case gets one vote after seed averaging.
At matched budgets each panel passes all 36 one-sided comparisons against the six controls.
In the separate comparison of 4K versus 16K mean hypervolume, the signs against ε-HiGHS are
8/4/0 and 10/5/1 (wins/ties/losses), respectively.

For the 14 held-out executions with useful strain reduction, the target is 90% of the
observed drop from the best zero-transfer assignment to the best seven-method endpoint.
At 4K, 140/140 trajectories reach that target and 130/140 use the certified minimum count.
The minimum is relative to the specified reduced model and limit. The archived proofs include
additional work after search. For a deployment decision use a matched 3-D replay and
evaluate cyclic work under the relevant constitutive law. The ranking changes when the
stress exponent increases.

## Install the solvers for a fresh run

Use an isolated environment and one CPU thread per run. The pinned environment was tested
with CPython 3.14.8, including SCIP, CP-SAT, pymoo and the
[authors' COMO-CatCMAwM revision](https://github.com/CyberAgentAILab/cmaes/tree/7094e5e533d9d554eb8ba06d794eb3e91900c52d).
SciPy supplies the HiGHS interface. The requirements specify a reproducible local installation.
Original clock and cost observations remain in the evaluation data.

```sh
python -m pip install -r requirements.txt
python run.py list
python run.py coupon
python run.py search wf-star-fresh-16-48 --seed 7101 --arm full > star.json
python run.py search hpc-intrepid-2009-56 --seed 7101 --prefix-only > intrepid-4k.json
```

A full fixed-count run produces both endpoints from a single 16K policy. The optional
development prefix run stops at evaluation 4,000 with that same policy. Each result reports
the order checksum, strain at each nondominated count, HV, HV-AUC, IGD+, time and direct
waveform replay error. `vs_archive` reports the sets of differing counts, the largest
strain discrepancy over common counts and signed fresh-minus-archived metric differences
in that order. `same_candidate_order` compares the entire ordered list of assignments
at each endpoint. A null value indicates that the original comparison kept no order
digest at that endpoint. Floating-point ties, FFTs and integer solver choices can affect
ordering, prefix area and measured time. Compare these fields separately.

For example, a Windows check of the STAR command above reproduced both endpoint
hypervolumes and all transfer counts. The greatest strain discrepancy was below
3 × 10⁻¹⁴ µε. The candidate order differed, changing HV-AUC by +2.87 × 10⁻⁶ at 4K
and +7.17 × 10⁻⁷ at 16K. The archived observations are the inputs for the published
tests. Keep outputs from a fresh panel in a separate directory.

### Rebuild a complete paired panel

`python run.py matrix` prints one JSON argument vector per reproducible numerical job.
It performs no solves. The following example creates a held-out run list and executes
it sequentially in a **new directory**. Each vector can also be executed independently
on a separate core. A complete panel is expensive. Begin with the single-run example above.

```python
import json
from pathlib import Path
import subprocess
import sys

panel = "held"
cases = json.loads(Path("benchmarks/calendars.json").read_bytes())
jobs = subprocess.check_output([sys.executable, "run.py", "matrix"]).splitlines()
arms = {"full", "epsilon-highs", "anytime-pareto-local-search", "nsga-ii",
        "sms-emoa", "moea-d", "como-catcmawm"}
out = Path(panel + "-runs")
out.mkdir()
for i, job in enumerate(jobs):
    args = json.loads(job)
    if args[0] != "search" or "--nodes" in args or cases[args[1]]["panel"] != panel:
        continue
    if args[args.index("--arm") + 1] in arms:
        record = subprocess.check_output([sys.executable, "run.py", *args])
        (out / f"{i}.json").write_bytes(record)
```

```sh
python aggregate.py held --runs held-runs > held-fresh.json
```

Use `development` for the other panel. The aggregator requires exactly 1,120 or
1,680 distinct full trajectories. It checks seeds, starting assignments, counts,
endpoints and budgets. Development uses the independent reference in the protocol.
Held-out aggregation rebuilds each pooled reference from all 70 fresh terminal fronts.
The single-run output uses the published pool for a direct numerical comparison.
Two ε-HiGHS trajectories retain the original stopping point before completing the
last transfer layer. Their identities are in `extensions` in the protocol. If a fresh
run also reaches the 96-miss stopping condition on either of these keys, `original_stop`
records the front, elapsed method CPU and HV-AUC carried forward from that point.

The ε-HiGHS report separates outer evaluations from native solver calls and errors
in `subproblems`. With a 500- or 5,000-node cap, `node_counts` gives the explored
tree sizes. Each of these two archived sensitivity settings had four inner solver
errors on STAR 11, 14 and 16. Both reached 10/14 targets, or 8/11 when excluding
the affected executions. Keep these diagnostics when comparing a fresh solver build.

### Replicate a specific comparison

| Command or option | Experiment |
|---|---|
| `search --arm proof`, `initial`, `witness`, `cache` or `projected` | Independent removal of the named feature on the development panel, seeds 7101–7110 |
| `search --arm epsilon-highs --nodes 500` or `5000` | Node-limit check on the held-out 4K prefix, seed 7101. The main limit is 48 per subproblem |
| `timed --arm pair` | 10/30 s CPU cutoffs, per-seed arm order and separate initializations. The six controls use common projected scoring |
| `scale` | CycleOpt, branch-only, SCIP, CP-SAT and independent feature removals at 15/30 s |
| `proof` and `exclude` | Bound construction and lower-count exclusions. Combine all registered partitions of a case |
| `screen` and `joint` | Coarse thermal selection, six-grid replay and the disjoint joint-search partitions |
| `peak` | Independent temperature-only search with mechanical replay of the nominated designs |
| `resolution` | One of 18 paired spatial or temporal refinements on nine fixed assignments |
| `pool`, `material`, `nonlinear` | Same-pool nominations and the frozen reference/nominee schedules under linear and power-law response |
| `sample`, `single-rate`, `constants`, `perturb` | Ranking, rate, material-parameter and model sensitivities |
| `patch` and `solid` | Local response factors and independent volume replays, including paired reduced histories on the fine time grid |
| `coupon` | Stress predictions on the held-out 1.5% calibration loop from both fitted parameter vectors |

Use the exact command arguments in `matrix` for each partition, load, grid and schedule.
For instance, these checks use the same held-out execution as the example above.

```sh
python run.py proof wf-star-fresh-16-48
python run.py exclude wf-star-fresh-16-48 --partition i6
python run.py exclude wf-star-fresh-16-48 --partition e6
python run.py pool wf-star-fresh-16-48
python run.py peak wf-star-fresh-16-48 --seed 7101
python run.py resolution wf-star-fresh-16-48 --partition hs08
```

The peak-temperature search saves the 4K and 16K frontiers before evaluating strain.
The reverse check uses the stored strain nominees for CyclePareto and Anytime PLS.
The development data identify nominees at 16K only. The held-out data identify both budgets.

The time-fine `solid` replay returns all eight combinations of temperature, slip and
opening inputs. The matched comparison uses 242 designs and 27 additional interior
assignments under two loads. The `resolution` command keeps the original high-swing
assignment fixed. Prefix `h` refines space (0.34 mm). Prefix `t` refines time (0.125 ms).
The `hs08` run also checks uniform expansion and 192 directed interval edits.

The high-swing work comparison on 16 executions uses the interior AABB assignment
as reference and 4-to-8 integration substeps. The front-based decision study has
a different reference, the zero-transfer assignment. The solid-work check uses
28 distinct physical inputs tied to their respective controls. The stored joint
selection uses its original adaptive substep settings. The two fitted material
models and the digitized holdout support relative response comparisons.

## Inputs and attribution

`benchmarks/calendars.json` contains 50 service calendars. The two search panels
have 12 and 16 cases, followed by 12 extension and 10 stress cases for scaling.
`benchmarks/protocol.json` supplies the geometry, power inputs, grids, response maps,
constitutive fits, reference fronts, cut inputs, proof partitions and thermal plans.
`benchmarks/sources.json` identifies the upstream file and revision of each calendar.

* [WfCommons WfInstances](https://github.com/wfcommons/WfInstances) provides the workflow
  execution data. See the per-file links to the GNU LGPL v3 source and license.
* [SC20 HPC Workload Analysis Dataset v3](https://zenodo.org/records/3959499) supplies
  the Intrepid and Mira job traces under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* Service calendars are derived by ordering eligible starts, selecting the registered
  slice and projecting runtime and gaps onto a 0.25 ms grid. The stress panel uses
  a phase-shifted companion load. The optional source check takes the corresponding
  workflow JSON, extracted job CSV or job trace ZIP and verifies the original file digest.

```sh
python -I -S -B derive.py hpc-intrepid-2010-64 sc20_hpc_workload_dataset.zip
```

The coupon data are numerical readings of the cycle-20 curves of
[Haq et al.](https://doi.org/10.1109/ECTC51906.2022.00235) from
[Renzi, Fig. 2.3](https://www.politesi.polimi.it/handle/10589/231572).
[Hsu et al.](https://doi.org/10.1155/2013/838075) supply separate shear data.

The evaluation files are XZ-compressed UTF-8 JSON. `observations` contains paired
fronts, material responses, timing and decision evidence. `trajectories` supplies
the per-seed development scores, method CPU times and 4,160 available candidate-order
checksums. `targets.json` holds the expected digests of regenerated outputs.
`SHA256SUMS` covers the distribution. All numerical checks run offline.
