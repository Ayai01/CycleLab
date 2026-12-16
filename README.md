# CycleLab

**How many handoffs should a chiplet controller reserve for one assignment across power modes?**
On STAR 12, each mode needs eight handoffs. The joint requirement is ten. The offline
verifier reconstructs the response kernels and proves why the extra round trip is necessary.

The three-dimensional model transfers normal opening and integrated shear from the package
to each joint. A pair of samples supplies both a test of a proposed assignment and a cut
for ruling out cheaper ones. CyclePareto explores the strain–handoff frontier. CycleOpt
handles longer calendars at a fixed cap. Inference examples price the tensors carried
by each handoff. Work estimates pair strain with the temperature at each joint.

This repository contains the scientific kernels, projected benchmarks, protocol inputs,
evaluation data and tools for two reproducibility tasks.

* **Recalculate the article results.** No installation, network, cluster or optimizer run is needed.
* **Run the methods again.** Each command takes an explicit calendar, arm and seed. Raw traces
  are optional because the exact input calendars are supplied.

## Recalculate the paper results

Use CPython 3.11 or later with the standard library including `lzma`. Run from the repository root.
The first command checks the revised v6.6 transfer model, independent exclusion proofs,
four-arm workflow searches and eight-arm inference comparisons. It also reconstructs
the retained two-window panel (2,380 runs across 17 sources), 400 peak-temperature
searches, 538 matched solid replays and 18 mesh refinements from observations.
The other commands report the development and held-out panels separately.

```sh
python -I -S -B verify.py --out results
python -I -S -B aggregate.py development > development.json
python -I -S -B aggregate.py held > held.json
```

The verifier checks the file inventory, rejoins the paired observations, recalculates
frontier metrics, exact sign-flip probabilities and Holm adjustments, and regenerates
the bilingual tables and plots. The retained design tables use 274 comparisons in 13 families.
Their 36 first-window quality comparisons already appear under `sites-frontier` in
`tests.csv`. The remaining 238 rows are in `followup-tests.csv`. The verifier matches
each contrast by method, budget and metric. A failed check exits with a nonzero status.

The revised v6.6 manuscript uses **356 inline results from 327 distinct fields in each
language**. The verifier joins the section order in `evaluation/targets.json` to
recomputed values and checks each language against its own manuscript digest of
ordered field–value pairs. Repeated results count at every occurrence. Tables and
figures have separate checks for all 19 panels per language.

The 12 kernel configurations cost **3.63 core-hours** in total (`pulseHours`, 24 pulse
calculations). The individual and joint proofs through ten constraints, including
partitions, average **36.6 core-minutes per execution** (`proofMinutes`, 16 executions).
Both figures use the recorded CPU charges before rounding.

| Output | Interpretation |
|---|---|
| `results/article.csv` | Inline results in reading order, with language, section, one-based position within that section, field and printed value |
| `results/numbers.json` | Full numerical dictionary used by the analysis, keyed by quantity |
| `results/constraints.json` | Minimum handoffs for each execution under eight high-swing, ten shared, sixteen spatial and twenty boundary checks. A null means the entire permitted range was excluded |
| `results/star12.json`, `results/star14.json`, `results/star14-spatial.json` | Independent budget certificates from pulse responses, time differences and cyclic prefix bounds |
| `results/revision.json`, `results/revision-tests.csv` | Corrected response, search, traffic and work comparisons, including 32 tests in four families |
| `results/tests.csv` | 270 tests in 30 families, including 8 paired peak-temperature contrasts and 38 cross-source comparisons. Positive effects favor the named strain method for peak comparisons and the proposed method otherwise |
| `results/sites.json` | Preserved first-window estimates, including the four original joint minimum-count states |
| `results/followup.json` | Window scores, independently priced decision tables, 3-D certificates, four-arm comparisons, FBNet, cyclic work and CPU charges |
| `results/followup-tests.csv` | 238 additional contrasts in 12 separate families, including both raw and adjusted probabilities |
| `results/fronts.csv` | Endpoints at 4,000 and 16,000 evaluations for the original development and held-out panels (2,800 case–seed–method trajectories) |
| `results/en/` and `results/zh/` | Bilingual figures and tables. Counts, names and expected digests are in `evaluation/targets.json` |
| `results/decision-profiles.pdf` | Per-workload transfer brackets and time-to-target bands for the seven methods |
| `development.json` and `held.json` | Per-case effects, two independent 36-test families and descriptive cross-budget HV comparisons |

The development panel has 12 cases and 20 paired seeds per method. The held-out search panel
has 16 additional executions and 10 seeds per method. Each case gets one vote after seed averaging.
At matched budgets each panel passes all 36 one-sided comparisons against the six controls.
In the separate comparison of 4K versus 16K mean hypervolume, the signs against ε-HiGHS are
8/4/0 and 10/5/1 (wins/ties/losses), respectively.

All 48-task service calendars have 640 ticks. Computation occupies 320 ticks.
Each job reserves one transfer tick and three guard ticks. A further 128 ticks
separate the windows, so the total is 320 + 48 × (1 + 3) + 128. One tick lasts
0.25 ms at nominal load and 1 ms in the high-swing experiment. A transfer costs
0.03 mJ in either case and is charged only when the incoming chip changes.

### Revised decision and motion experiments

`results/revision.json` reconstructs the revised comparisons. The corresponding
`revision-tests.csv` contains 32 additional two-sided tests in four Holm families.
Replicate seeds stay together in every sign flip.

* **Fixed limit.** The four 4K arms run on 16 executions with ten seeds each.
  Fourteen executions admit a design. Direct search meets the limit in 140 pairs
  and finds the minimum transfer count in 137. Two nominations from the stored
  front give 131 and 50. The tests include all 16 executions, with adjusted
  probabilities 0.25 and 0.0078125. The stored frontiers already contain
  10 more minimum hits. Of the 87 improvements, 77 require new candidates.
* **FBNet.** Eight arms run on three networks under six profiles. At 40 ms
  and 95% of the attainable drop, the joint method hits the minimum count,
  the least bytes at that count, and the overall byte minimum 30, 30 and 29
  times in 30 trials. The affine comparator hits 30, 29 and 10. These queries
  can select different assignments. The tests use three network means.
* **Physical checks.** The verifier pairs both element orders on 564 histories,
  counts changes of governing corner and rebuilds the common budget brackets.
  It propagates numerical work intervals across four combinations of strain
  and temperature, with the original seven conditions and three pure Norton
  comparisons at stress exponents 1, 2 and 3.53. Local opening and temperature are paired
  with the corresponding selected and reference assignments.

`evaluation/revision.json.xz` contains the article projection and the measurements.
In each arm, `sky` holds Base64-encoded little-endian mask / binary64 range pairs
(`<Qd` for 48 tasks and `<Id` for networks). Bit i selects chip B for job i.
Both the incoming edge and the cyclic seam enter the transfer count. FBNet fixes
both endpoints to A and charges the preceding operator's output at each change.
The reference costs come from the complete per-count tables. Independent threshold
queries use only the stored non-dominated points.

To rerun one 4,000-evaluation search after installing the scientific dependencies:

```sh
python -B run.py guide wf-star-fresh-14-48 --arm direct --seed 7101
python -B run.py guide fbnet-a-backbone --scenario base --arm joint --seed 7101
```

Workflow arms are `direct`, `unpriced`, `one-parent` and `nsga-direct`. FBNet arms
are `joint`, `count`, `unpriced`, `affine`, `local`, `nsga2`, `nsga3d` and `sample`.
Network profiles are `base`, `fast`, `link`, `wide`, `energy` and `dynamic`.
Use seeds 7101–7110. The methods receive the calibrated response model and
common 80-point start. After the run the command compares the new skyline
with the archived one and reports the fresh method CPU time separately.

### Independent STAR 14 certificate in v6.6

The full command above writes `results/star14.json` and `results/star14-spatial.json`.
Both verify STAR 14 independently of the search. To run these checks alone, use

```sh
python -I -S -B verify.py --star14 --out results
python -I -S -B verify.py --star14 --derive-cuts --out independent
```

The `revision66.star14` section of `evaluation/followup.json.xz` provides two
signed unit impulses per grid and element order. Q1 and Q2 each use the nominal
grid and four high-swing grids (base, spatial, temporal, joint). The verifier
decodes Chebyshev coefficients with integer arithmetic, integrates the periodic
power slots and recomputes each corner's range at native resolution. A reported
assignment must satisfy all ten limits, including the wraparound transfer.
For grid g, the absolute limit is the original zero-transfer response minus
90% of the original observed reduction, plus 10⁻⁶ µε. The scale factor is the
smallest limit divided by that grid's limit. A 10⁻⁷ µε guard in scaled units
covers pulse fitting and rounding. The JSON gives the unscaled margins.

Every supporting inequality uses one corner and two phases. The release stores
only their indices. The program builds the four possible edge costs per task
and rounds each outer bound upward. For each prefix, a dynamic program gives
the cheapest legal completion of each inequality independently, with the
last-to-first transition counted. A violated lower bound excludes the entire
subtree. Its size contributes to the coverage check against the exact count of
binary words at all lower even budgets. For an infeasible case this covers the
whole domain through 24 changes. An open bracket preserves its unresolved levels.
With `--derive-cuts`, the ten-constraint proof starts with the assignment's
own extrema and derives additional supports from surviving lower-budget words.

The second check adds both nominal spatial refinements and the finest high-swing
grid at each order. It reconstructs all sixteen responses from the original
impulses and the six additional pairs in `revision66.spatial`. Both commands
use the supplied indices for this proof and derive the coefficients anew.
The ten-constraint check excludes 24,934,442 words below eight transfers.
With the added grids, the minimum rises to ten. The exclusion then covers
779,632,430 words, including the entire eight-transfer level.

The full command also recreates the opening example in `results/star12.json`.
The three integer exclusions derive from the same pulses, the STAR 12 calendar
and its own fixed limits. The nominal and high-swing budgets are eight each.
Each proof covers 24,934,442 cheaper words. One schedule for both loads costs
ten, with all 779,632,430 words through eight excluded. The phase indices in
`revision66.star12` only accelerate separation. Every coefficient is rebuilt.

The earlier three-dimensional tables and direct replay commands below refer to
the original transfer model. The corrected joint result uses the revised impulses.
To repeat the revised representative solve, first install the scientific
dependencies in the method section, then run:

```sh
python -B run.py solid wf-star-fresh-14-48 --revised
```

This optional calculation uses the joint witness on the 640 ms high-swing grid.
It recomputes the thermal and elastic histories with the corrected displacement
transfer, compares both orders with all 2,560 pulse samples per corner, and checks
the 16 recorded ranges. The grid and assignment are fixed by the sample. The
8,477 original matrix entries continue to use their original settings.

### Two windows and design checks in v6.5

The same 17 sources contribute a second window of 48 tasks. Each window contributes
ten matched seeds per method. A source receives one vote after averaging across seeds
and windows. The seven 16K runs for a seed share their starts and each retains its own
4K prefix. In `followup.json`, `sources` gives the window scores, decisions and activation
counts, `totals` aggregates them, and `influence` changes the source weights or drops
one source or domain. The original first-window intervals remain in `sites.json`.

* **Search and proofs.** The two open first-window minima resolve to 22 (Wien2k) and
  14 (Pegasus). One later-window witness from the factorial panel tightens an upper
  bound without adding any original search hits. At 4K, CyclePareto and ε-HiGHS reach
  the target in 284 and 185 of 340 trials and attain its minimum in 250 and 173.
  The two-sided decision family, the one-sided 36 quality tests, and the retrospective
  24 decision comparisons use separate Holm corrections.
* **Factorial controls.** `observe` repeats the full path, `separated` uses contiguous
  windows, `parents` removes recombination and its dependent overflow check, and
  `both` disables both. Each of the 500 positions has all four arms. The matched full
  checkpoints reuse the original scores after comparing their fronts and trial identities
  during export. `ablation-quality` and `ablation-decision` compare the full path with
  each single removal using two-sided tests. Four of twelve quality contrasts favor
  recombination. The four decision contrasts include the adverse and tied outcomes.
* **3-D certification.** `physical` joins per-grid exclusion bounds with feasible
  assignments, verifies threshold margins, checks the 564 waveform comparisons and
  reprices the two-query policy over the retained designs. A common assignment must
  meet every specified grid, load and element-order constraint. Upper bounds are
  checked against recorded independent responses. The solver exclusions and waveform
  extrema are retained observations. Offline replay evaluates their implications.
* **FBNet.** `fbnet` covers the 40 ms primary setting, all six conditions, the nonflat
  subset and paired per-chain metrics. The verifier derives charged bytes at each
  boundary from the preceding operator, checks layer sizes, and matches individual
  lower bounds with common direct witnesses. The original 104 direct checks cover
  the fixed-target comparison. Two additional replays complete the traffic comparison.
  For FBNet-B at 40 ms and 95%, allowing ten transfers instead of eight lowers
  the minimum traffic from 613,920 B to 387,344 B.
* **Cyclic work.** `material` compares 14 changed schedules under each load, keeps
  the two unchanged controls separate, and screens 234 additional candidates.
  Interval endpoints bound the work ratios. Crossed strain and temperature histories
  for the observed increases support the post hoc decomposition in `averages`.

The `evaluation/followup.json.xz` file contains the paired observations. In each search
pair the first and second entries are the 4K and 16K checkpoints, in seed order
7101–7110. The first window reuses `sites`. The held-out panel joins stored areas
to the existing frontiers. The second window includes both fields at each checkpoint.
The script recalculates endpoint HV and IGD+, groups by source, and applies exact
sign flips. The archived prefix area is an input to this calculation. The 3,979
accepted records and 58 rejected charges are accounted for separately in `receipts`.
The independent run matrix below retains its original 8,477 entries.

The v6.5 study packets from the article generator are decoded into
portable JSON. `targeted` and `sites` belong to `evaluation/observations.json.xz`.
`design65` belongs to `evaluation/followup.json.xz`. The latter also holds separate
trial-level observations for checking the article tables. To read either file
directly, use `json.loads(lzma.decompress(path.read_bytes()))` with a Python `Path`.

### First-window analysis preserved from v6.4

The third panel uses one 48-task window from each of 17 sources spanning HPC, grid,
cloud and workflow records. Seven methods share ten seeds per window. Each 16K run
retains its 4K prefix. The 36 one-sided frontier comparisons use source means.
The two 4K decision comparisons against ε-HiGHS use a separate two-sided Holm family
and retain all 170 pairs. The verifier recomputes both families from stored observations.

CyclePareto reaches the strain target in 155 pairs and ε-HiGHS in 98. The minimum
transfer count is certified for 15 sources. The remaining possible counts are even,
from 12 to 22 for Wien2k and from 12 to 16 for Pegasus. For each open interval, the
observed upper bound is either minimal or a lower count is feasible. In the latter
case neither method has a recorded minimum-count hit. The verifier checks all four
combinations. It reports 137–139 hits versus 96 and the least favorable adjusted
probability for each decision.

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

`python run.py matrix` prints the original 8,477 argument vectors for fresh runs
on the 50 supplied calendars. The 17-source replication uses offline replay through
`verify.py`. The following example creates a held-out run list and executes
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

For the 17-source replication, `evaluation/observations.json.xz` includes a separate
`sites` section with public titles and references, window summaries, time units,
projected ticks, paired observations and layer certificates. Original event logs
remain with the source archives.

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

### FBNet measurement and graph credits

* [HW-NAS-Bench](https://github.com/GATECH-EIC/HW-NAS-Bench/tree/393bb8a02554dcd28e091fbbdb4d7aefe590018a)
  provides the Jetson TX2 EdgeGPU measurements. Each operator row gives the name,
  output element count, time (ms) and energy (mJ). The six settings give the frame
  (ms), link rate (GB/s), bytes per element, energy per bit (pJ) and the dynamic-power flag.
* [MobileVision FBNet definitions](https://github.com/facebookresearch/mobile-vision/blob/293eed6d30ef0b17e8fa5f369de89d06407efdf3/mobile_cv/arch/fbnet_v2/fbnet_modeldef_cls_fbnet.py)
  by Facebook, Inc. and its affiliates are the source of the operator order, adapted here as index
  sequences with identity operations removed. A ends at the measured backbone.
  B and C include classification. The graph-derived sequences retain the source
  [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/).

HW-NAS-Bench notice

```
MIT License

Copyright (c) 2022 GaTech-EIC

All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
