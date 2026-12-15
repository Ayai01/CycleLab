"""Recompute one registered scientific comparison without any external scheduler."""
import argparse
from bisect import bisect_right
from functools import lru_cache
import json
from math import fsum
import os
from pathlib import Path
import sys

# The timing unit is one process CPU second. Set these before importing NumPy.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import load, verify_files
from analysis import METHODS, SWITCHES, _ordered_solids, check
from cyclelab.benchmark import _matrix_start, _matrix_seed, _tvlsi_thermal_profile, _work_grid_trial

CASES = load("benchmarks/calendars.json")
PLAN = load("benchmarks/protocol.json")
MODEL = PLAN["model"]
PORTS = MODEL["ports"]
PHYSICS = MODEL["physics"]
SCALAR = ("full", "branch", "scip-waveform-cuts", "cp-sat-lns", "blocks", "rank_cache", "projected")
CLOCK = (*METHODS, "waveform", "eager", "split", "grid-off")
PAIRED = {"pair":"waveform", "pair-eager":"eager", "pair-split":"split", "pair-grid-off":"grid-off"}
MATRIX = ("development", "held")
LIMIT = 16_000
CLOCK_LIMIT = 100_000


@lru_cache(maxsize=1)
def observations():
    return load("evaluation/observations.json.xz")


@lru_cache(maxsize=1)
def trajectories():
    return load("evaluation/trajectories.json.xz")


def peak_postcheck(case, seed):
    """Original strain nominees available for the reverse temperature check."""
    controls = ("full", "anytime-pareto-local-search")
    trials = trajectories()[case]
    return [tag for key in controls for tag in trials[key][seed-7101]["reverse"]]


def pulse(case, seed):
    row = CASES[case]
    lo, hi = row["seeds"]
    check(lo <= seed <= hi, "Seed outside this panel")
    rng_seed = _matrix_seed(row["calendar_seed_key"], seed)
    n = len(row["trace"]["compute_ms"])
    return dict(case=case, cap=row["cap"], task_count=n, solver_seed=rng_seed,
                start=_matrix_start(n, rng_seed), trace=row["trace"], mesh=MODEL["mesh"],
                nominal_ports=PORTS, physics_definition=PHYSICS, material_replay=MODEL["material"])


def kernels(p):
    from cyclelab.opt.search import prepare_kernel
    return [prepare_kernel(PHYSICS["wluf-corner"], PHYSICS["wluf-two-layouts"],
                           p["trace"], p["mesh"], lab) for lab in ("interior", "edge")]


def progress(phase, count, total, **kwargs):
    if os.environ.get("CYCLE_PROGRESS") == "1":
        print(phase, count, "/", total, file=sys.stderr)


def pareto(oracle, p, seed, arm, *, nodes=48, seconds=None):
    from cyclelab.opt import ring_search as ring
    from cyclelab.opt.threshold import solve_waveform_fixed_nfe
    timed = seconds is not None
    args = oracle, p["start"], p["solver_seed"], CLOCK_LIMIT if timed else LIMIT
    if timed and (arm == "full" or arm not in METHODS):
        mode = {"full": "ordered-dense", "waveform": None, "eager": "ordered-eager",
                "split": "grid-split", "grid-off": "ordered-grid-off"}[arm]
        return ring.solve_cyclepareto_v3(*args, seconds=seconds,
            without="projected" if arm == "waveform" else None, cpu_probe=mode,
            compact=True, sprint=True, tip=True, cluster=True, allocate=True, seam_route="adjacent-window",
            descent="spent-one", reuse_waves="lazy", split_policy="overflow", first_pass=64, extra_returns=False)
    if arm == "full" or arm in SWITCHES:
        return ring.solve_placement_tail(*args, seam_route="adjacent-window", split_policy="overflow",
            descent="plain" if arm == "initial" else "spent-one",
            without=None if arm in ("full", "initial") else arm)
    common = dict(seconds=seconds, cpu_probe="projected-dense" if timed else None)
    if arm == "anytime-pareto-local-search":
        return ring.solve_anytime_pls(*args, **common)
    if arm == "epsilon-highs":
        trial = (dict(limit=nodes, calls=0, nodes=0, unreported=0, over48=0, peak=0, at_limit=0)
                 if nodes != 48 else None)
        extension = seed in PLAN["extensions"].get(p["case"], ())
        r = solve_waveform_fixed_nfe(*args, arm, **common, node_trial=trial,
                baseline_repair="record-final-cap" if extension else "repair")
        if trial is not None:
            r["node_counts"] = trial
        return r
    return ring.solve_external_pareto(*args, arm, **common,
                                      baseline_repair="repair" if arm == "como-catcmawm" else None)


def cycleopt(oracle, p, arm):
    from cyclelab.opt.ring_search import solve_cycleopt_v3
    args = oracle, p["start"], p["solver_seed"], CLOCK_LIMIT
    if arm in SCALAR[2:4]:
        from cyclelab.opt.threshold import solve_integer_baseline
        return solve_integer_baseline(*args, arm, seconds=30)
    if arm == "branch":
        from cyclelab.opt.branch import solve
        return solve(*args, 30)
    return solve_cycleopt_v3(*args, 30, without=None if arm == "full" else arm, jump=True,
        stratify=True, anchor_grid=True, rank_first=True, fast_rank=True,
        allocation=None if arm == "blocks" else "scatter", score_all=True,
        fused=arm != "projected", compact=True, certified=True, adapt=True, leading="pair-close")


def frontier(hist):
    by_count = {}
    for row in hist:
        k = row["switches"]
        by_count[k] = min(by_count.get(k, (float("inf"), "")), (row["strain_ue"], row["candidate"]))
    result = []
    for k, (y, tag) in sorted(by_count.items()):
        if not result or y < result[-1][1]:
            result.append([k, y, tag])
    return result


def measures(case, hist, deadline=None):
    from cyclelab.validation import inverted_generational_distance_plus
    cap = CASES[case]["cap"]
    panel = CASES[case]["panel"]
    front = frontier(hist)
    scale = min(row["strain_ue"] for row in hist[:4])
    if panel == "development":
        ref = [r["normalized"] for r in PLAN["reference"][case]["front"]]
    else:
        ref = [[v / scale, k / cap] for k,v,_ in observations()["extra"]["held"]["records"][case]["reference"]]
    pts = [[v / scale, k / cap] for k,v,_ in front]
    if deadline is None:
        area = fsum(r["hv"] for r in hist)/len(hist)
    else:
        t = deadline * 10**9
        area = fsum(a["hv"] * (b["cpu_ns"]-a["cpu_ns"]) for a,b in zip(hist,hist[1:]))
        area = (area + hist[-1]["hv"] * (t-hist[-1]["cpu_ns"])) / t
    from hashlib import sha256
    digest = sha256(json.dumps([x["candidate"] for x in hist],separators=(",",":")).encode()).hexdigest()
    return dict(nfe=len(hist), order_sha256=digest, hv=hist[-1]["hv"], hv_auc=area, front=front,
                igd_plus=inverted_generational_distance_plus(pts, ref),
                last_score_cpu_s=hist[-1]["cpu_ns"]/1e9)


def compare_front(result, case, arm, seed, index):
    """Report numeric deltas, including differences caused by a different solver or BLAS."""
    panel = "main" if CASES[case]["panel"] == "development" else "external"
    extra = observations()["extra"]
    ref = extra["observations"]["fronts"][panel][case][arm][seed-7101][index]
    left = {k:v for k,v,_ in result["front"]}
    right = dict(ref)
    delta = max(abs(left[k]-right[k]) for k in left.keys() & right.keys())
    info = dict(extra_counts=sorted(left.keys()-right.keys()), missing_counts=sorted(right.keys()-left.keys()),
                max_common_abs_ue=delta)
    reference = trajectories()[case][arm][seed-7101]
    expected = reference["order"][index]
    info["same_candidate_order"] = expected == result["order_sha256"] if expected else None
    info["archived_method_cpu_s"] = reference["cpu_ns"][index]/1e9
    ref_scores = (extra["held"]["records"][case]["scores"][arm][seed-7101][index]
                  if panel == "external" else reference["scores"][index])
    info["signed_metric_differences"] = [result[k]-r for k,r in
                     zip(("hv","hv_auc","igd_plus"),ref_scores,strict=True)]
    return info


def search_report(run, case, arm, seed, timed, nodes, oracle):
    hist = run["history"]
    check(len(hist) == len({h["candidate"] for h in hist}), "Repeated score")
    check(len(hist) >= 5 and hist[4]["candidate"] == pulse(case,seed)["start"], "Missing common initial point")
    tasks = len(CASES[case]["trace"]["compute_ms"])
    check({r["candidate"] for r in hist[:4]}=={loc+":"+x*tasks for loc in ("interior","edge") for x in "AB"},
          "Missing common anchors")
    report = dict(termination=run["termination"], nfe=len(hist), points=[], method_cpu_s=run["cpu_ns"]/1e9)
    if run.get("counts",{}).get("v3"):
        details = run["counts"]["v3"]
        report["opening"] = {k:details.get(k,0) for k in ("split_scored","split_updates","split_unseen",
                                                            "tail_replays","tail_updates")}
    if run.get("low_switch_closure"):
        report["early_certificate"] = run["low_switch_closure"]
    if "native_mip_calls" in run["counts"]:
        report["subproblems"] = {key:run["counts"].get(key) for key in
            ("native_mip_calls","native_mip_errors","first_mip_error","callback_recoveries",
             "native_reserve_failures","waveform_rows","native_mip_replays")}
    if run.get("node_counts") is not None:
        report["node_counts"] = run["node_counts"]
    if run["counts"].get("pre_extension"):
        boundary = run["counts"]["pre_extension"]
        stop = boundary["nfe"]
        check(arm=="epsilon-highs" and seed in PLAN["extensions"].get(case,()) and nodes==48
              and not timed and boundary["stalled"]==96 and boundary["cap"]==CASES[case]["cap"]
              and 4000<stop<len(hist) and hist[stop-1]["cpu_ns"]<=boundary["cpu_ns"]<run["cpu_ns"],
              "Invalid final-layer stopping record")
        original = measures(case,hist[:stop])
        carried = (stop*original["hv_auc"] + (LIMIT-stop)*original["hv"])/LIMIT
        report["original_stop"] = dict(boundary,point=original,carried_auc=carried)
    if timed:
        cpu = [h["cpu_ns"] for h in hist]
        for t in (10,30):
            n = bisect_right(cpu, t*10**9)
            check(n >= 5, "CPU deadline before common start")
            report["points"].append(dict(seconds=t, **measures(case, hist[:n], t)))
    else:
        for index, n in enumerate((4000, LIMIT)):
            if n <= len(hist):
                point = measures(case, hist[:n])
                if arm in METHODS and nodes == 48:
                    point["vs_archive"] = compare_front(point, case, arm, seed, index)
                report["points"].append(point)
        report["expected_nfe"] = 4000 if nodes != 48 or run["termination"]=="prefix" else LIMIT
        report["completed"] = len(hist) == report["expected_nfe"]
    from time import process_time_ns
    start = process_time_ns()
    error, replay = 0., {}
    checkpoints = list(report["points"])
    if "original_stop" in report:
        checkpoints.append(report["original_stop"]["point"])
    for point in checkpoints:
        for k,value,tag in point["front"]:
            layout,bits = tag.split(":")
            check(layout in ("interior","edge") and set(bits)<=set("AB") and len(bits)==tasks
                  and k==sum(ch!=bits[j-1] for j,ch in enumerate(bits)), "Invalid frontier assignment or transfer count")
            if tag not in replay:
                replay[tag] = oracle((layout,*map("AB".index,bits)))
            error = max(error,abs(replay[tag]-value))
    check(error<=1e-6, "Full-waveform verification changed a frontier score")
    report["replay"] = dict(cpu_s=(process_time_ns()-start)/1e9, schedules=len(replay), max_abs_ue=error)
    return report


def swing_scale(case):
    return PLAN["thermal"][case]["swing"]["scale"] if case in PLAN["thermal"] else 6.


def profiles(p, load_name):
    """The transfer pulse keeps its energy. Scale the service power and frame independently."""
    nominal = load_name == "nominal"
    return _tvlsi_thermal_profile(p | {"arm": "nominal-cap" if nominal else "scaled-cap"},
                                  power_scale=1. if nominal else swing_scale(p["case"]))


def revised_solid(p):
    """Direct high-swing solve for the exact word whose minimum is checked by verify.py."""
    import numpy as np
    from cyclelab.benchmark import _direct66, _recover_solid, _solid_transfer_convolution
    from cyclelab.opt.contract import schedule
    from verify import _service_ticks
    event = load("evaluation/followup.json.xz")["revision66"]["star14"]
    ref = event.get("sample")
    check(ref and ref["case"] == p["case"] and ref["candidate"] == "interior:" + event["claim"]["word"],
          "A joint witness with a matched direct sample is required")
    _service_ticks(p["trace"])
    q = profiles(p, "swing")
    check(q["power_scale"] == ref["scale"] == 6 and ref["grid"] == [640,.425,.25],
          "Representative load or grid changed")
    assignment = tuple("AB".index(bit) for bit in event["claim"]["word"])
    power, service = schedule(q["trace"], assignment, ref["grid"][2])
    energy = float(power.sum() * ref["grid"][2] * .001)
    check(service["migrations_per_period"] == ref["switches"] and abs(energy-ref["energy_J"]) <= 1e-8,
          "Transfer count or input energy changed")
    local, stats, _ = _direct66(q | {"work_plan": {"grid":ref["grid"]}}, power)
    check(stats["steps"] == 2560 and stats["closure_K"] <= 1e-8 and stats["cycle_gap_ue"] <= 1e-6 and
          stats["energy_error"] <= 1e-8 and stats["elastic_error"] <= 1e-7, "Direct residuals")
    tensor = np.asarray(ref["tensor"])
    quad = (local["probe_K"][1:] @ tensor[:3] + local["motion_um"][1:] @ tensor[3:]) * 1e6
    result = dict(candidate=ref["candidate"], grid=ref["grid"], k=ref["switches"], energy_J=energy,
                  physics=stats, peak_delta_K=stats["peak_K"]-ref["peak_K"])
    for order, wave, field in (("Q1",local["strain_ue"][1:],"per_corner_range"),("Q2",quad,"quadratic_range")):
        chips = event["pulses"][order+"/swing"]["chips"]
        impulses = np.stack([_recover_solid(chip,len(power)) for chip in chips],axis=-1)
        predicted = _solid_transfer_convolution(power[None,:,:],impulses)[0]
        error = float(np.max(abs(wave-predicted)))
        span = np.ptp(wave,axis=0)
        delta = float(np.max(abs(span-ref[field])))
        check(error <= 1e-6 and delta <= 1e-6, order+" direct history or corner range changed")
        result[order] = dict(by_corner_ue=span.tolist(), strain_ue=float(span.max()),
                             history_error_ue=error, archived_range_error_ue=delta)
    return result


def solid(p, candidate, grid, nominal):
    """Independent three-dimensional finite-volume heat solve and elastic solid replay."""
    import numpy as np
    from cyclelab.core.mechanics import build_patch, independent_solder_waveforms
    from cyclelab.core.thermal import solve_periodic_fvm
    from cyclelab.core.dissipation import replay_solid_work
    from cyclelab.opt.contract import schedule
    macro = PHYSICS["wluf-two-layouts"]
    properties = PHYSICS["wluf-corner"]["material_MPa_poisson_ppm_K"]
    patch = PORTS["patches"][0]
    dx, depth, dt = MODEL["solid_grids"][grid]
    if nominal:
        dt /= 4
    component = build_patch(macro["section"], properties, patch["cells_per_axis"],
                            patch["refinement"], thermal_endpoint_pair=True)
    layout, bits = candidate.split(":")
    power, service = schedule(p["trace"], tuple("AB".index(c) for c in bits), dt)
    thermal = solve_periodic_fvm(macro, layout, power, dt, dx_mm=dx, z_subdivisions=tuple(depth))
    local = independent_solder_waveforms(thermal, macro, properties, component["endpoints"][1])
    eps = local["strain_ue"]
    report = dict(candidate=candidate, k=service["migrations_per_period"], grid=grid,
                  energy_J=power.sum()*dt*1e-3, peak_K=thermal.peak_K.max(),
                  by_corner_ue=np.ptp(eps,axis=0).tolist(), residual=local["elastic_residual"])
    report["strain_ue"] = max(report["by_corner_ue"])
    if grid == "time-fine":
        from cyclelab.core.mechanics import drives_and_ports
        from cyclelab.core.thermal import Package, periodic_trbdf2
        from cyclelab.core.dissipation import replay_sample_work
        reduced = Package(macro,layout,dx)
        nodes, ports, labels, drives = drives_and_ports(
            reduced,macro["pilot_assumptions"]["layouts_chip_origins_mm"][layout],properties)
        peak, fields, _ = periodic_trbdf2(reduced,drives,nodes,ports,power[:,:,None],dt*1e-3)
        check(labels == local["corners"], "Corner order differs")
        last = fields[1::2,:,0].reshape(len(power),8,5)
        maps = np.asarray(PORTS["strain_map_per_port"])
        free = next(j for j,t in enumerate(PORTS["boundaries"]) if list(t)==[0.,0.])
        from cyclelab.benchmark import _attribute_volume
        theta = np.concatenate((last[-1:],last))
        report["attribution"] = _attribute_volume(thermal,ports,theta,maps,free,component["endpoints"][1],local,dx)
        trace = theta @ maps[free] * 1e6
        delta = eps[:-1] - trace[:-1]
        robust = fields[:,:,0].reshape(-1,8,5) @ maps.T
        report["reduced"] = dict(peak_K=thermal.sink_K+float(peak[0]),
            free_by_corner_ue=np.ptp(trace,axis=0).tolist(),robust_ue=float(np.ptp(robust,axis=0).max()*1e6),
            centered_errors_ue=np.abs(delta-delta.mean(axis=0)).max(axis=0).tolist())
        model = MODEL["material"]
        if CASES[p["case"]]["panel"]=="held" and not nominal:
            report["reduced_work"] = replay_sample_work(last,maps,model["control"],model["fits"],.64,
                                                         include_proxy=True)
        if (p["case"],nominal,candidate) in volume_cases():
            report["solid_work"] = replay_solid_work(eps,local["joint_rise_K"],thermal.sink_K,
                model["control"],model["fits"],p["trace"]["period_ms"]*.001)
    return report


def coupon():
    """Reintegrate both fits on the digitized 1.5% test loop at the archived resolution."""
    from cyclelab.core.material import prediction
    import numpy as np
    reference = observations()["inputs"]["coupon"]["observation"]
    observed = np.array(reference["observed_samples"])
    result = {}
    for name, record in reference["models"].items():
        fit, = [level for level in MODEL["material"]["fits"][name]["levels"]
                if level["steps"]==record["fit_steps"]]
        raw, metrics = prediction({"points_strain_loading_unloading":observed},fit["parameters"],
                                  name=="steady-plus-primary",record["holdout_steps"])
        delta = float(np.max(np.abs(raw-np.array(record["samples"]))))
        rmse = float(np.sqrt(np.mean((raw-observed[:,1:])**2)))
        check(delta<1e-7 and abs(rmse-record["trace_RMSE_MPa"])<1e-7,"Different coupon integration")
        result[name] = dict(metrics=metrics,rmse_MPa=rmse,max_difference_MPa=delta)
    return result


def volume_cases():
    """Keep detailed native-field work integration on the fixed same-schedule subset."""
    source = observations()["targeted"]["solid"]
    result = set()
    for key, pair in source["pairs"].items():
        _, c, mode = key.split("/")
        for role in ("candidate","control"):
            result.add((c,mode=="nominal",source["records"][pair[role]]["candidate"]))
    check(len(result)==len(source["records"])==28, "Ambiguous volume pairing")
    return result


def resolution_plan(case, partition):
    """Use the original schedule and high-swing load on exactly one refined grid."""
    row = observations()["checks"]["review"]["mesh"]["rows"].get(partition)
    check(row and row["case"] == case, "Choose a registered refinement for this case")
    return dict(source=partition[1:], grid=row["grid"], candidate=row["candidate"], scale=swing_scale(case))


def material(p, candidate, phase):
    grids = next(iter(PLAN["thermal"].values()))["swing"]["grid"]
    if phase=="joint":
        # Earlier joint-selection pass used its original adaptive integration settings.
        from copy import deepcopy
        model = deepcopy(p["material_replay"])
        for row in model["control"]["conditions"]:
            row["coarse_substeps"], row["maximum_substeps"] = MODEL["screen_steps"][row["id"]]
        p = p | {"material_replay":model}
        phase = "fine"
    return _work_grid_trial(p,dict(phase=phase,grids=grids,candidate=candidate),progress)


def screen(p, load_name, band, candidate):
    from hashlib import sha256
    from cyclelab.opt.search import screen_thermal_affine, replay_zero_cap_candidates
    setup = PLAN["thermal"][p["case"]][load_name]
    record = setup["screens"][band]
    spec = {k:v for k,v in setup.items() if k not in ("joint","nominees","screens")} | record["inputs"]
    if candidate is None:
        return screen_thermal_affine(p | {"thermal_plan":spec},progress)
    point = [record["shortlist"][candidate],candidate]
    spec.update(shortlist=[point], ceiling_K=spec["ceiling_K"]+(.5 if band=="margin" else 1.),
                scan_sha256=sha256(json.dumps(point,separators=(",",":")).encode()).hexdigest())
    raw = replay_zero_cap_candidates(p | {"zero_cap_calibration":spec},progress=progress,
                                      coarse_only=False,identity="affine_peak_K")
    return dict(ceiling_K=raw["ceiling_K"],candidates=raw["candidates"])


def perturb(p):
    from cyclelab.benchmark import _sensitivity_archive
    points = observations()["extra"]["transport"]["records"][p["case"]]["points"]
    pairs = sorted((x["tag"],x["search"]) for x in points)
    setup = dict(tags=[r[0] for r in pairs],score=[r[1] for r in pairs])
    return dict(tags=setup["tags"],**_sensitivity_archive(p | {"work_plan":setup},progress))


def campaigns():
    """Stream the main frozen matrix, one independent sample per row."""
    for case, cfg in CASES.items():
        panel = cfg["panel"]
        for seed in range(cfg["seeds"][0], cfg["seeds"][1]+1):
            if panel in MATRIX:
                yield ["peak", case, "--seed", str(seed)]
                for arm in METHODS:
                    yield ["search", case, "--seed", str(seed), "--arm", arm]
                if panel == "development" and seed <= 7110:
                    for arm in SWITCHES:
                        yield ["search", case, "--seed", str(seed), "--arm", arm]
                    for arm in (*PAIRED, *METHODS[1:]):
                        yield ["timed", case, "--seed", str(seed), "--arm", arm]
            else:
                for arm in SCALAR:
                    yield ["scale", case, "--seed", str(seed), "--arm", arm]
        if panel in MATRIX:
            yield ["proof",case]
        for key in PLAN["brackets"].get(case, {}):
            yield ["exclude",case,"--partition",key]
        if panel == "held":
            for budget in (500, 5000):
                yield ["search",case,"--arm","epsilon-highs","--nodes",str(budget)]
            yield ["pool",case]
            row = observations()["work"]["records"][case]
            tags = {t["candidate"] for t in row["methods"].values()}
            tags.add("interior:"+"AABB"*12)
            for candidate in sorted(tags):
                for op in ("material","nonlinear"):
                    yield [op,case,"--candidate",candidate]
            yield ["perturb",case]
            rank = observations()["extra"]["rank"]["records"][case]
            singles = {rank["methods"][m]["candidate"] for m in ("Q50","Q90")}
            for candidate in sorted((set(rank["samples"]) | singles) - tags):
                yield ["single-rate" if candidate in singles else "sample",case,"--candidate",candidate]
            for candidate in (rank["control"],rank["methods"]["weighted"]["candidate"]):
                yield ["constants",case,"--candidate",candidate]
        if case in PLAN["thermal"]:
            for load_name, setup in PLAN["thermal"][case].items():
                for band, record in setup["screens"].items():
                    f = ["screen",case,"--load",load_name,"--band",band]
                    yield f
                    for candidate in record["shortlist"]:
                        yield [*f,"--candidate",candidate]
                if "joint" in setup:
                    for part in range(4):
                        yield ["joint",case,"--part",str(part)]
                    for candidate in setup["nominees"]:
                        yield ["joint",case,"--candidate",candidate]
    evidence = observations()
    seen = {(case, state, "time-fine", tag) for case, tag, _, _ in _ordered_solids(evidence["extra"])
            for state in ("nominal","swing")}
    for key, record in evidence["inputs"]["physical_pairs"].items():
        case = key.partition("/")[0]
        load_name = "swing" if record["period_ms"] == 640 else "nominal"
        tags = {record["control"],record["candidate"]}
        if key in evidence["inputs"]["joint"]:
            tags.add(evidence["inputs"]["joint"][key]["schedule"])
        for name in tags:
            for grid in MODEL["solid_grids"]:
                seen.add((case,load_name,grid,name))
    for case, row in PLAN["cuts"].items():
        for tag in row["draw"]:
            seen.add((case,"swing","time-fine",tag))
    for case,load_name,grid,tag in sorted(seen):
        yield ["solid",case,"--load",load_name,"--candidate",tag,"--grid",grid]
    for key, row in sorted(evidence["checks"]["review"]["mesh"]["rows"].items()):
        yield ["resolution", row["case"], "--partition", key]


def guide(a):
    """Rebuild one 4K skyline, then compare it with the archived arm."""
    import numpy as np
    from cyclelab import benchmark as b
    from cyclelab.opt.affine import power_basis
    from verify import _measure_front
    study = load("evaluation/revision.json.xz")
    packet = load("evaluation/followup.json.xz")
    chain = a.case in study["networks"]
    if chain:
        profile = a.scenario or "base"
        check(profile in packet["specs"] and packet["specs"] == b.FRAME_SPECS, "Unknown FBNet profile")
        trial = study["networks"][a.case]["runs"][profile][a.seed-7101]
    else:
        check(a.case in study["solids"] and a.scenario is None, "Select a held-out 48-task case")
        trial = study["solids"][a.case]["runs"][a.seed-7101]
    check(a.arm in trial["arms"] and trial["seed"]==a.seed, "Available arms: "+", ".join(trial["arms"]))

    # Build only the physical model before optimization. No decision threshold,
    # archived candidate or enumerated optimum is passed into the methods.
    if chain:
        ops = [packet["operators"][i] for i in packet["chains"][a.case]]
        n = len(ops)
        plan = dict(scenario=profile,grid=[40.,.425,.015625])
        power,volume,_ = b._frame_basis(dict(trace=dict(operations=ops),work_plan=plan))
        impulses = study["fine"]
    else:
        q = profiles(pulse(a.case,a.seed),"swing")
        check(q["power_scale"]==6 and q["task_count"]==48, "High-swing plate changed")
        n,volume = 48,None
        power = power_basis(q["trace"],.25)
        impulses = packet["revision66"]["star14"]["pulses"]["Q1/swing"]["chips"]
    kernel = np.stack([b._recover_solid(v,2560) for v in impulses],axis=-1)
    kernel = kernel.reshape(-1,power.shape[1],8,2).sum(axis=0)
    rows = b._cyclic_boolean_rows(b._solid_transfer_convolution(power,kernel))
    seed = trial["solver_seed"]
    initial = b._guide_start66(n,seed,chain)
    if a.arm in ("nsga3d","nsga-direct"):
        meta,seen = b._neighbor_nsga66(rows,seed,initial,volume)
    elif chain and a.arm in ("affine","local","nsga2","sample"):
        meta,seen = b._frame_trajectory(rows,volume,seed,a.arm,initial,stop=4000)
    else:
        meta,seen = b._guide_search66(rows,seed,initial,a.arm,volume=volume)
    check(len(seen)==4000 and set(list(seen)[:80])==set(initial), "Unexpected count or first batch")
    front = b._compact_sky66(seen)
    z,k = b._code_rows66([p[3] for p in front],n,chain)
    gap = max(abs(float(np.ptp(rows@v,axis=1).max())-p[2]) for v,p in zip(z,front,strict=True))
    check(gap<=1e-7 and max(k)<=((n-1)//2*2 if chain else 24), "Skyline replay mismatch")
    result = sorted((k,b,y,"".join("AB"[(u>>j)&1] for j in range(n))) for k,b,y,u in front)
    archived = _measure_front(trial["arms"][a.arm],volume)
    matches = len(result)==len(archived) and all(
        (k,v,w)==(i,j,u) and abs(y-z)<=1e-7 for (k,v,y,w),(i,j,z,u) in zip(result,archived))
    return dict(nfe=len(seen),cpu_ns=meta["cpu_ns"],replay_error=gap,agrees_with_archived_front=matches,
                skyline=[dict(k=k,moved_bytes=v,strain_ue=y,word=w) for k,v,y,w in result])


def evaluate(a):
    import gc
    from time import process_time_ns
    from cyclelab.opt.search import PhysicalOracle, rank_work_neighbors
    p = pulse(a.case,a.seed) | {"seed": a.seed}
    row = CASES[a.case]
    if a.revised:
        return revised_solid(p)
    if a.op == "peak":
        from cyclelab.benchmark import _independent_peak_search
        check(row["panel"] in MATRIX,"Peak comparison needs a development or held-out calendar")
        post=peak_postcheck(a.case,a.seed)
        return _independent_peak_search(p|dict(work_plan=dict(postcheck=post)),progress)
    if a.op == "resolution":
        from cyclelab.benchmark import _check_volume_grid
        check(a.seed == 7101 and a.load == "swing" and a.candidate is None and a.grid is None,
              "The refinement partition fixes the assignment, seed, load and grid")
        plan = resolution_plan(a.case, a.partition)
        return _check_volume_grid(p | {"work_plan":plan}, progress)
    if a.op == "perturb":
        check(row["panel"] == "held","Sensitivity needs the fixed held-out front union")
        return perturb(p)
    if a.op in ("pool","material","nonlinear","screen","solid","sample","single-rate","joint","constants"):
        nominal = a.load == "nominal"
        check(a.op in ("screen","solid") or not nominal,"Work replay uses the stretched frame")
        check(row["panel"]=="held" if a.op in ("pool","material","nonlinear","sample","single-rate","constants")
              else a.case in PLAN["thermal"] if a.op in ("screen","joint")
              else row["panel"]=="held" or a.case in PLAN["thermal"], "Unregistered thermal case")
        q = profiles(p,a.load)
        if a.op == "screen":
            return screen(q,a.load,a.band,a.candidate)
        if a.op == "joint":
            setup = PLAN["thermal"][a.case]["swing"]
            if not a.candidate:
                check(a.part is not None, "Choose one of the four joint-search partitions")
                return rank_work_neighbors(q,setup["joint"] | dict(part=a.part),progress)
            check(a.candidate in setup["nominees"], "Select a registered joint nominee")
        if a.op == "pool":
            reference = "interior:" + "AABB"*12
            return rank_work_neighbors(q,dict(control=reference,exclude=[reference],matched=None,
                                      phase="pool",sample_prefix="work-rank/1/"+row["calendar_seed_key"]+"/"),progress)
        layout, _, bits = (a.candidate or "").partition(":")
        check(layout in ("interior","edge") and len(bits)==p["task_count"] and set(bits)<=set("AB") and
              sum(x != bits[i-1] for i,x in enumerate(bits))<=p["cap"], "Invalid layout, assignment or count")
        if a.op == "solid":
            return solid(q,a.candidate,a.grid,nominal)
        return material(q,a.candidate,{"nonlinear":"power","material":"fine"}.get(a.op,a.op))
    if a.op=="patch":
        from cyclelab.core.mechanics import reference_patch_family
        result = reference_patch_family(PHYSICS,PORTS)
        return {k:result[k] for k in ("nominal_map_error","patch_residuals")}
    if a.op == "scale":
        check(row["panel"] not in MATRIX and a.arm in SCALAR, "Invalid longer-task comparison")
    else:
        check(row["panel"] in MATRIX, "Expected a two-objective instance")
    if a.op == "search":
        check(not a.prefix_only or (a.arm in METHODS and row["panel"]=="development" and a.nodes==48),
              "The separate prefix study uses the development methods and original node budget")
        check(a.arm in METHODS or (a.arm in SWITCHES and row["panel"]=="development" and a.seed<=7110),
              "Invalid fixed-count method or ablation")
        check(a.nodes == 48 or (a.arm=="epsilon-highs" and a.seed==7101 and row["panel"]=="held"),
              "Node experiment requires epsilon-highs, held-out cases and seed 7101")
    if a.op=="timed":
        check(a.arm in (*CLOCK,*PAIRED) and row["panel"]=="development" and a.seed<=7110, "Invalid timing comparison")
    start = process_time_ns()
    model = kernels(p)
    prepare = (process_time_ns()-start)/1e9

    def fresh():
        return PhysicalOracle(model, PORTS, p["cap"])

    if a.op == "proof":
        from cyclelab.opt.affine import diagnose_witnesses
        return diagnose_witnesses(fresh(),PORTS,PLAN["cuts"][a.case],progress)
    if a.op == "exclude":
        from cyclelab.opt.affine import certify_budget_threshold
        partitions=PLAN["brackets"].get(a.case,{})
        check(a.partition in partitions,"Select one of the registered partitions: "+", ".join(partitions))
        return certify_budget_threshold(fresh(),PORTS,partitions[a.partition],progress)
    if a.op=="scale":
        raw = cycleopt(fresh(),p,a.arm)
        hist = raw["history"]
        cpu = [r["cpu_ns"] for r in hist]
        runs = []
        for t in (15,30):
            n = bisect_right(cpu,t*10**9)
            check(n>0, "No score before the cutoff")
            winner = min(hist[:n],key=lambda r:r["strain_ue"])
            runs.append(dict(seconds=t,nfe=n,strain_ue=winner["strain_ue"],candidate=winner["candidate"]))
        return dict(prepare_cpu_s=prepare,points=runs,termination=raw["termination"])
    arms = [a.arm]
    if a.arm in PAIRED:
        arms = ["full",PAIRED[a.arm]]
        if a.seed not in (7101,7103,7106,7108,7110):
            arms.reverse()
    result = {}
    for arm in arms:
        gc.collect()
        oracle = fresh()
        class PrefixReady(Exception):
            pass
        def capture(rows):
            raise PrefixReady(rows)
        if a.prefix_only:
            oracle.prefix_snapshot = capture
        try:
            raw = pareto(oracle,p,a.seed,arm,nodes=a.nodes,seconds=30 if a.op=="timed" else None)
            check(not a.prefix_only,"No 4K callback from this solver")
        except PrefixReady as stop:
            hist, = stop.args
            check(len(hist)==4000 and a.prefix_only,"Mismatched prefix")
            raw = dict(termination="prefix",history=hist,cpu_ns=hist[-1]["cpu_ns"],counts={})
        result[arm] = search_report(raw,a.case,arm,a.seed,a.op=="timed",a.nodes,oracle)
        del raw,oracle
    return dict(prepare_cpu_s=prepare,start=p["start"],solver_seed=p["solver_seed"],order=arms,arms=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("list","matrix","coupon","patch","search","peak","timed","scale","proof","guide",
                                      "exclude","screen","solid","pool","material","nonlinear","sample",
                                      "single-rate","joint","constants","perturb","resolution"))
    parser.add_argument("case",nargs="?")
    parser.add_argument("--scenario",help="FBNet guide profile (base, fast, link, wide, energy or dynamic)")
    parser.add_argument("--seed",type=int,default=7101)
    parser.add_argument("--arm",default="full")
    parser.add_argument("--nodes",type=int,choices=(48,500,5000),default=48)
    parser.add_argument("--prefix-only",action="store_true",help="Rebuild the separate 4K development prefix")
    parser.add_argument("--partition")
    parser.add_argument("--band",choices=("formal","zero","residual","gain","joint","margin"),default="formal")
    parser.add_argument("--part",type=int,choices=range(4))
    parser.add_argument("--candidate")
    parser.add_argument("--load",choices=("nominal","swing"),default="swing")
    parser.add_argument("--grid",choices=tuple(MODEL["solid_grids"]))
    parser.add_argument("--revised",action="store_true",help="Rebuild the STAR 14 joint witness under high swing")
    a = parser.parse_args()
    if a.op=="guide":
        if (not a.case or not 7101<=a.seed<=7110 or a.revised or a.grid is not None or a.candidate is not None
                or a.load!="swing" or a.prefix_only or a.nodes!=48 or a.partition is not None):
            parser.error("guide uses the registered 4K protocol. Choose a case, arm, seed and optional FBNet scenario")
    elif a.scenario is not None or a.case is not None and a.case not in CASES:
        parser.error("Choose a calendar in run.py list. --scenario belongs to guide")
    if a.revised and (a.op!="solid" or a.case!="wf-star-fresh-14-48" or a.seed!=7101 or
                      a.load!="swing" or a.candidate is not None or a.grid is not None):
        parser.error("--revised fixes the STAR 14 solid sample, swing profile, assignment and grid")
    if not a.revised and a.op not in ("resolution","guide") and a.grid is None:
        a.grid = "time-fine"
    verify_files()
    if a.op=="list":
        for name,row in CASES.items():
            print(row["panel"],name,len(row["trace"]["compute_ms"]),row["cap"])
        return
    if a.op=="matrix":
        for fields in campaigns():
            print(json.dumps(fields))
        return
    if a.op=="coupon":
        print(json.dumps(coupon(),allow_nan=False))
        return
    if not a.case:
        parser.error("Choose a case from 'python run.py list'.")
    if a.op!="search" and (a.nodes!=48 or a.prefix_only):
        parser.error("The node and prefix studies require search.")
    result = guide(a) if a.op=="guide" else evaluate(a)
    def convert(x):
        if hasattr(x,"tolist"):
            return x.tolist()
        raise TypeError(type(x).__name__)
    request = {k:v for k,v in vars(a).items() if k not in ("revised","scenario") or v}
    print(json.dumps(dict(request=request,result=result),allow_nan=False,default=convert))
    if any(not r.get("completed",True) for r in result.get("arms",{}).values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
