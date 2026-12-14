"""Paired fixed-NFE inference from frozen observations or a complete fresh panel."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import METHODS, METRICS, TOL, audit_family, check, get_test, near, signs
from cyclelab.benchmark import _matrix_start, _matrix_seed
from cyclelab.validation import _sign_flip_probability

BUDGETS = (4000, 16000)
PANELS = {"development": ("main", "two-budget", 12, 20), "held": ("external", "execution", 16, 10)}


def paired(panel, calendars, protocol, archived=None, trials=None, directory=None):
    label, family, nc, ns = PANELS[panel]
    cases = sorted(c for c, r in calendars.items() if r["panel"] == panel)
    check(len(cases) == nc, "Wrong number of cases")
    fresh = directory is not None
    samples = {}
    if fresh:
        for path in sorted(directory.glob("*.json")):
            doc = json.loads(path.read_bytes())
            req, run = doc["request"], doc["result"]
            c, a, seed = (req[k] for k in ("case", "arm", "seed"))
            check(req["op"] == "search" and req["nodes"] == 48 and c in cases and a in METHODS and
                  7101 <= seed < 7101+ns and (c,a,seed) not in samples, "Unexpected or duplicate run: " + path.name)
            check(run["order"] == [a] and list(run["arms"]) == [a], "Changed arm")
            trial = run["arms"][a]
            expected = _matrix_seed(calendars[c]["calendar_seed_key"], seed)
            check(expected == run["solver_seed"] and run["start"] == _matrix_start(2*calendars[c]["cap"], expected),
                  "Different starting assignment")
            check(trial["completed"] and trial["nfe"] == 16000 and trial["termination"] == "replay-budget"
                  and [pt["nfe"] for pt in trial["points"]] == list(BUDGETS), "Incomplete trial: " + path.name)
            samples[c,a,seed] = trial["points"]
        check(len(samples) == nc*ns*len(METHODS), f"Need {nc*ns*len(METHODS)} distinct runs, got {len(samples)}")
    rows = {}
    for c in cases:
        cap = calendars[c]["cap"]
        if not fresh:
            check(set(trials[c]) == set(METHODS), "Wrong comparator set")
        for a in METHODS:
            if not fresh:
                old = archived["extra"]["observations"]["fronts"][label][c][a]
                check(len(old) == len(trials[c][a]) == ns, "Unpaired seed count")
            for i in range(ns):
                key = c,a,7101+i
                if not fresh:
                    meta = trials[c][a][i]
                    check(len(meta["cpu_ns"]) == len(meta["order"]) == 2 and min(meta["cpu_ns"]) > 0,
                          "Lost timing metadata")
                    check(all((v is None and panel=="development" and j==1 and a!="full") or
                          (isinstance(v,str) and len(bytes.fromhex(v))==32)
                          for j,v in enumerate(meta["order"])), "Lost order checksums")
                    values = (meta["scores"] if panel=="development" else
                              archived["extra"]["held"]["records"][c]["scores"][a][i])
                    samples[key] = [dict(front=p, hv=vv[0], hv_auc=vv[1], igd_plus=vv[2])
                                    for p,vv in zip(old[i],values,strict=True)]
                for pt in samples[key]:
                    front = pt["front"]
                    check(front and front[0][0] == 0 and all(isinstance(k,int) and 0<=k<=cap and k%2==0
                          and math.isfinite(v) and v>0 for k,v,*_ in front) and
                          all(x[0]<y[0] and x[1]>y[1] for x,y in zip(front,front[1:])), "Invalid frontier")
                    if fresh:
                        for k, _, tag in front:
                            layout, bits = tag.split(":")
                            check(layout in ("edge","interior") and set(bits)<=set("AB") and len(bits)==cap*2
                                  and sum(x != bits[j-1] for j,x in enumerate(bits)) == k, "Invalid schedule")
        scale = samples[c,"full",7101][1]["front"][0][1]
        if panel == "development":
            ref = [r["normalized"] for r in protocol["reference"][c]["front"]]
            check(abs(scale-protocol["reference"][c]["normalized_zero_switch_ue"]) <= 1e-7, "Scale drift")
        else:
            # The pooled reference is rebuilt from the 70 terminal fronts, including the fresh controls.
            ref = []
            for k, v in sorted((p[0], p[1]) for a in METHODS for seed in range(7101,7101+ns)
                               for p in samples[c,a,seed][1]["front"]):
                if not ref or v/scale < ref[-1][0]:
                    ref.append([v/scale,k/cap])
        for a in METHODS:
            for seed in range(7101,7101+ns):
                for n, pt in zip(BUDGETS,samples[c,a,seed],strict=True):
                    check(abs(pt["front"][0][1]-scale) < 1e-7, "Unmatched zero-transfer scale")
                    normalized = [(p[1]/scale,p[0]/cap) for p in pt["front"]]
                    hv = math.fsum((right-k)*(1.1-y) for (y,k), right in
                                   zip(normalized,[p[1] for p in normalized[1:]]+[1.1],strict=True))
                    igd = mean(min(math.hypot(max(y-u,0),max(k-v,0)) for y,k in normalized) for u,v in ref)
                    near(hv,pt["hv"], "Front HV")
                    if not fresh or panel=="development":
                        near(igd,pt["igd_plus"], "Front IGD+")
                    check(0 < pt["hv_auc"] <= hv+TOL, "Invalid prefix average")
                    rows[c,a,seed,n] = pt["hv"],pt["hv_auc"],igd
    tests = []
    for n in BUDGETS:
        for j, metric in enumerate(METRICS):
            for arm in METHODS[1:]:
                direction = -1 if j==2 else 1
                effects = {c:mean(direction*(rows[c,"full",seed,n][j]-rows[c,arm,seed,n][j])
                                  for seed in range(7101,7101+ns)) for c in cases}
                vals = list(effects.values())
                wins,ties,losses = signs(vals)
                tests.append(dict(nfe=n,baseline=arm,metric=metric,case_effects=effects,mean=mean(vals),
                                  wins=wins,ties=ties,losses=losses,available_pairs=ns*nc,missing_pairs=0,
                                  p=_sign_flip_probability(vals)))
    high = 0.
    for rank,row in enumerate(sorted(tests,key=lambda t:t["p"])):
        high = max(high,min(1.,(len(tests)-rank)*row["p"]))
        row.update(holm_p=high, superior=high<.05 and row["mean"]>0)
        if not fresh:
            gold = get_test(archived["families"][family],row["baseline"],row["metric"],row["nfe"])
            for field in ("p","holm_p","superior","wins","ties","losses","available_pairs"):
                check(gold[field] == row[field], "Inference mismatch: " + str((family,field,row["baseline"])))
            for c in cases:
                near(row["case_effects"][c],gold["case_effects"][c],"Seed pairing")
    audit_family(tests,36,nc)
    cross = {}
    for a in METHODS[1:]:
        x = {c:mean(rows[c,"full",seed,4000][0]-rows[c,a,seed,16000][0]
                    for seed in range(7101,7101+ns)) for c in cases}
        cross[a] = dict(case_effects=x, mean=mean(x.values()), signs=signs(x.values()))
    return dict(panel=panel, source="fresh" if fresh else "archived",tests=tests,cross_budget_hv=cross)


def main():
    from verify import load, verify_files
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=tuple(PANELS))
    parser.add_argument("--runs",type=Path,help="Directory of individual JSON outputs from run.py search")
    args = parser.parse_args()
    verify_files()
    opts = (dict(directory=args.runs) if args.runs is not None else
            dict(archived=load("evaluation/observations.json.xz"),trials=load("evaluation/trajectories.json.xz")))
    report = paired(args.panel,load("benchmarks/calendars.json"),load("benchmarks/protocol.json"),**opts)
    print(json.dumps(report, ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
