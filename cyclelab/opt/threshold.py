from hashlib import sha256
from itertools import islice
from math import inf, isfinite
from random import Random
from time import monotonic_ns, process_time_ns
import numpy as np
from scipy.fft import rfft
from scipy.sparse import csc_matrix
from cyclelab.opt.affine import movement_constraints, power_basis, schedule_vector
from cyclelab.opt.contract import candidate_id
from cyclelab.opt.implicit import _initial_node, _switch_count
from cyclelab.opt.streamed import _design
from cyclelab.opt.witness import _WitnessRows
_CUT_PADDING_UE = 2e-6
_MIP_FEASIBILITY_TOLERANCE = 1e-7
_SMALL_COEFFICIENT = 1e-8


def _signed_cut(row, sign):
    signed = np.nextafter(sign*row, -inf)
    small = np.abs(signed[1:]) < _SMALL_COEFFICIENT
    # When small negative terms are omitted, subtract their maximum possible
    # effect as a constant. All policy and transition features are in [0, 1].
    offset = float(np.nextafter(signed[0]+np.minimum(signed[1:][small], 0.).sum(), -inf))
    coefficients = signed[1:].copy()
    coefficients[small] = 0.
    right = float(np.nextafter(_CUT_PADDING_UE-offset, inf))
    return np.r_[coefficients, -1.], right


def _restricted_waveform_rows(movement, lower, upper, cuts, center, free, forbidden, cap):
    """Substitute fixed feature values before passing the same regional model to either solver."""
    n = len(center)
    edges = sorted(set(free) | {(i+1) % n for i in free})
    features = np.array([*free, *(n+i for i in edges), *(2*n+i for i in edges), 3*n])
    fixed = np.r_[schedule_vector(center), 0.]
    fixed[features] = 0.
    motion_high = upper.copy()
    motion_high[-1] = cap
    relevant = movement[:, features].any(axis=1)
    offset = movement @ fixed
    if np.any((offset < lower) & ~relevant) or np.any((offset > motion_high) & ~relevant):
        return None
    rows = [movement[relevant][:, features]]
    lo, hi = [lower[relevant]-offset[relevant]], [motion_high[relevant]-offset[relevant]]
    if cuts:
        coefficients = np.array([row for row, _ in cuts])
        rows.append(coefficients[:, features])
        lo.append(np.full(len(cuts), -inf))
        hi.append(np.array([right for _, right in cuts])-coefficients @ fixed)
    if forbidden:
        x = np.array([[bits[i] for i in free] for bits in forbidden])
        rows.append(np.c_[2*x-1, np.zeros((len(x), len(features)-len(free)))])
        lo.append(np.full(len(x), -inf))
        hi.append(x.sum(axis=1)-1)
    return csc_matrix(np.vstack(rows)).tocsr(), np.concatenate(lo), np.concatenate(hi)


def _highs_repair(movement, lower, upper, cuts, center, free, forbidden, cap, target, seed, *,
                  recover=False, callbacks=True, fixture=False, seconds=None, node_trial=None):
    from scipy.optimize._highspy import _core

    system = _restricted_waveform_rows(movement, lower, upper, cuts, center, free, forbidden, cap)
    if system is None:
        if node_trial is not None:
            node_trial["skipped"]=node_trial.get("skipped",0)+1
        return [], None, False
    matrix, lo, hi = system
    width = matrix.shape[1]
    solver = _core._Highs()
    started = monotonic_ns() if seconds is not None else None

    def require(status, action):
        if status == _core.HighsStatus.kError:
            raise ArithmeticError(f"HiGHS rejected reduced waveform MIP {action}")

    for option, value in (("output_flag", False), ("threads", 1), ("random_seed", seed),
                          ("mip_max_nodes", 48 if node_trial is None else node_trial["limit"]), ("mip_feasibility_tolerance", _MIP_FEASIBILITY_TOLERANCE)):
        require(solver.setOptionValue(option, value), option)
    if seconds is not None:
        require(solver.setOptionValue("time_limit", seconds), "time_limit")
    probe_run=node_trial is not None and node_trial.get("mode")=="probe"
    if probe_run:
        if not node_trial["presolve"]:
            require(solver.setOptionValue("presolve","off"), "presolve")
        require(solver.setOptionValue("log_to_console",False),"quiet diagnostics")
        require(solver.setOptionValue("output_flag",True),"diagnostic flags")
    objective = np.r_[np.zeros(width-1), 1.]
    if target is not None:
        # Optimize diverse feasible assignments under the same explicit target.
        objective[:len(free)] = np.random.default_rng(seed).uniform(-1., 1., len(free))
        objective[-1] = 0.
    require(solver.addCols(width, objective, np.zeros(width), np.r_[np.ones(width-1), inf if target is None else target],
                           0, [], [], []), "columns")
    require(solver.changeColsIntegrality(len(free), np.arange(len(free), dtype=np.int32), np.ones(len(free), dtype=np.uint8)),
            "integrality")
    require(solver.addRows(matrix.shape[0], lo, hi, matrix.nnz, matrix.indptr, matrix.indices, matrix.data), "rows")
    proposals = {}

    def assignment(values):
        bits = list(center)
        for i, value in zip(free, values[:len(free)], strict=True):
            bits[i] = int(value >= .5)
        return tuple(bits)

    def callback(_kind, _message, out, _in, _data):
        if probe_run and int(_kind)==int(_core.cb.HighsCallbackType.kCallbackLogging):
            line=_message.lower()
            if any(s in line for s in ("error","failed","warning","inconsistent","violat","numerical")):
                hit=[t for t in ("presolve","postsolve","basis","bound","matrix","singular","error","warning",
                    "failed","infeasib","inconsistent","violat","integral","numerical","residual","tolerance",
                    "coefficient","unbounded","solution","domain","objective","mip","simplex","relax","scal") if t in line]
                flags=node_trial.setdefault("flags",[])
                if hit not in flags and len(flags)<8:
                    flags.append(hit)
            return
        if len(proposals) < 15:
            proposals.setdefault(assignment(out.mip_solution), None)

    if callbacks or probe_run:
        require(solver.setCallback(callback, None), "callback registration")
    if probe_run:
        require(solver.startCallback(_core.cb.HighsCallbackType.kCallbackLogging), "diagnostic callback")
    if callbacks:
        require(solver.startCallback(_core.cb.HighsCallbackType.kCallbackMipSolution), "solution callback")
    try:
        if fixture:
            raise ValueError("vector::reserve")
        status = solver.run()
    except ValueError as error:
        if not (recover and str(error) == "vector::reserve"):
            raise
        if not callbacks:
            return [], "vector::reserve without solution callback", False
        del solver
        remaining = None if started is None else seconds-(monotonic_ns()-started)/1e9
        if remaining is not None and remaining <= 0:
            return list(proposals), None, True
        fallback, failure, _ = _highs_repair(movement, lower, upper, cuts, center, free, forbidden, cap, target, seed,
                                            callbacks=False, recover=True, seconds=remaining, node_trial=node_trial)
        return list(dict.fromkeys([*proposals, *fallback])), failure, True
    if node_trial is not None:
        count=int(solver.getInfo().mip_node_count)
        node_trial["calls"]+=1
        node_trial["unreported"]+=int(count<0)
        node_trial["nodes"]+=max(0,count)
        node_trial["peak"]=max(count,node_trial["peak"])
        node_trial["over48"]+=int(count>48)
        node_trial["at_limit"]+=int(count>=node_trial["limit"])
    if probe_run:
        node_trial["outcome"]=str(solver.getModelStatus())
    failure = str(solver.getModelStatus()) if status == _core.HighsStatus.kError else None
    if failure is None:
        solution = solver.getSolution()
        if solution.value_valid and solver.getInfo().primal_solution_status == int(_core.kSolutionStatusFeasible):
            proposals.setdefault(assignment(solution.col_value), None)
    if failure is not None and node_trial is not None and node_trial.get("mode") in ("inspect","fallback"):
        from hashlib import sha256
        if len(node_trial["faults"])>=16:
            raise ArithmeticError("Unexpected frequency of MIP solve errors")
        fingerprint=sha256()
        for field in (matrix.indptr,matrix.indices,matrix.data,lo,hi,objective,np.asarray([seed,cap,target or 0.])):
            fingerprint.update(np.ascontiguousarray(field).tobytes())
        detail=dict(call=node_trial["calls"],matrix_sha256=fingerprint.hexdigest(),seed=seed,cap=cap,
             target=target,failed=failure,dimension=[int(x) for x in matrix.shape],original_found=len(proposals),
             tests={})
        for label,use_cb,presolve,limit in (("repeat",True,True,500),("more_nodes",True,True,5000),
                                            ("silent",False,True,500),("unpresolved",True,False,500)):
            probe=dict(mode="probe",limit=limit,presolve=presolve,calls=0,nodes=0,peak=0,unreported=0,
                       over48=0,at_limit=0)
            fresh,why,retry=_highs_repair(movement,lower,upper,cuts,center,free,forbidden,cap,target,seed,
                                        recover=True,callbacks=use_cb,node_trial=probe)
            detail["tests"][label]=dict(failure=why,retry=retry,found=len(fresh),status=probe.get("outcome"),
                       nodes=probe["nodes"],unreported=probe["unreported"],flags=probe.get("flags",[]))
            if label=="unpresolved" and node_trial["mode"]=="fallback" and not why:
                for x in fresh:
                    proposals.setdefault(x,None)
        detail["returned"]=len(proposals)
        node_trial["faults"].append(detail)
    if callbacks or probe_run:
        require(solver.setCallback(None, None), "callback cleanup")
    return list(proposals), failure, False


def _scip_repair(movement, lower, upper, cuts, center, free, forbidden, cap, _target, seed, *, seconds=None):
    from pyscipopt import Model, quicksum

    system = _restricted_waveform_rows(movement, lower, upper, cuts, center, free, forbidden, cap)
    if system is None:
        return [], None, False
    matrix, lo, hi = system
    model = Model()
    try:
        model.hideOutput()
        model.setIntParam("parallel/maxnthreads", 1)
        model.setIntParam("randomization/randomseedshift", seed)
        model.setLongintParam("limits/nodes", 48)
        if seconds is not None:
            model.setRealParam("limits/time", seconds)
        binary = [model.addVar(vtype="B") for _ in free]
        transitions = [model.addVar(lb=0., ub=1.) for _ in range(matrix.shape[1]-len(free)-1)]
        worst = model.addVar(lb=0.)
        variables = [*binary, *transitions, worst]
        for i, (low, high) in enumerate(zip(lo, hi, strict=True)):
            start, stop = matrix.indptr[i:i+2]
            expression = quicksum(float(weight)*variables[j] for j, weight in
                                  zip(matrix.indices[start:stop], matrix.data[start:stop], strict=True))
            if low == high:
                model.addCons(expression == float(low))
            else:
                if isfinite(low):
                    model.addCons(expression >= float(low))
                if isfinite(high):
                    model.addCons(expression <= float(high))
        model.setObjective(worst)
        model.optimize()
        proposals = []
        for solution in islice(model.getSols(), 16):
            bits = list(center)
            for i, variable in zip(free, binary, strict=True):
                bits[i] = int(model.getSolVal(solution, variable) > .5)
            proposals.append(tuple(bits))
        return proposals, None, False
    finally:
        model.freeProb()


def solve_waveform_fixed_nfe(oracle, start, seed, budget, method, *, seconds=None, baseline_repair=None, cpu_probe=None,
                             node_trial=None, terminal_ledger=False):
    """Search bounded integer neighborhoods using recent valid waveform cuts."""
    from collections import deque

    from cyclelab.opt.ring_search import _Ledger, _costs, _finish_pareto, _pareto_start
    from cyclelab.opt.streamed import peak_replay

    if method not in ("highs", "highs-target", "epsilon-highs", "scip-waveform-cuts") or budget < 5:
        raise ValueError("Expected a fixed-budget waveform MIP method and shared initialization")
    if node_trial is not None and (method!="epsilon-highs" or budget!=16000 or seconds is not None
            or node_trial["limit"] not in (500,5000) or baseline_repair!="repair"):
        raise ValueError("Node sensitivity requires the original 16K prefix policy")
    multi, targeted = method == "epsilon-highs", method == "highs-target"
    if terminal_ledger and (method!="epsilon-highs" or budget!=16000 or seconds is not None
                              or node_trial is not None or baseline_repair!="record-final-cap"):
        raise ValueError("Terminal ledger requires the original fixed-budget control")
    scip = method == "scip-waveform-cuts"
    repair = _scip_repair if scip else _highs_repair
    initial = []
    if multi:
        ledger = _pareto_start(oracle, start, budget, seconds=seconds, cpu_probe=cpu_probe)
        for elites in ledger.elites.values():
            for place, (_, mask, scores, extrema) in elites.items():
                initial.append((place, mask, _design(place, mask, ledger.n), scores, extrema))
    else:
        ledger = _Ledger(oracle, process_time_ns(), monotonic_ns(), budget, seconds)
        ledger.peak_replay = peak_replay(oracle)
        layout, mask = _initial_node(start, ledger.layouts, ledger.n)
        initial.append((layout, mask, *ledger.measure(layout, mask, "common-start")))
        for place in ledger.layouts:
            for anchor in (0, (1 << ledger.n)-1):
                if anchor not in ledger.observed[place]:
                    initial.append((place, anchor, *ledger.measure(place, anchor, "common-anchor")))
    n, rng = ledger.n, Random(seed)
    movement, lower, upper = movement_constraints(n, oracle.cap)
    spectrum = rfft(power_basis(oracle.trace, oracle.dt), axis=1)
    witnesses = {place: _WitnessRows(oracle, place, spectrum) for place in ledger.layouts}
    banks = {place: deque(maxlen=20) for place in ledger.layouts}
    elites = {place: {} for place in ledger.layouts}
    counts = dict(native_mip_calls=0, native_mip_errors=0, native_mip_replays=0, waveform_rows=0, target_calls=0,
                  target_relaxations=0, max_local_integer_vars=0)
    if baseline_repair is not None:
        counts["callback_recoveries"] = 0
        counts["native_reserve_failures"] = 0
    if scip:
        counts.update(max_retained_waveform_rows=0, max_local_exclusions=0)

    def measure(place, mask, design, scores, extrema):
        k = _switch_count(mask, n)
        elites[place][k] = min(elites[place].get(k, (inf, 0)), (float(scores[-1]), mask))
        vector = np.r_[1., schedule_vector(design[1:])]
        for _, row in islice(witnesses[place].rows(scores, extrema, vector), 3):
            for sign in (1, -1):
                banks[place].append(_signed_cut(row, sign))
                counts["waveform_rows"] += 1

    for place in ledger.layouts:
        for mask, value in ledger.observed[place].items():
            k = _switch_count(mask, n)
            elites[place][k] = min(elites[place].get(k, (inf, 0)), (value, mask))
    for row in initial:
        measure(*row)

    caps = tuple(range(2, oracle.cap+1, 2)) if multi else (oracle.cap,)
    for index, cap in enumerate(caps):
        stop = len(ledger.history)+(budget-len(ledger.history))//(len(caps)-index)
        if node_trial is not None:
            # Observe a prefix without reallocating the 16k policy to a 4k budget.
            if len(ledger.history)>=4000:
                break
            stop=min(stop,4000)
        slice_deadline = ledger.deadline
        if multi and slice_deadline is not None:
            slice_deadline = ledger.begin+(slice_deadline-ledger.begin)*(index+1)//len(caps)
        stalled, epoch = 0, 0
        complete_last = multi and baseline_repair=="record-final-cap" and index==len(caps)-1 and seconds is None
        while len(ledger.history) < stop and (stalled < 96 or complete_last) and ledger.has_cpu():
            if terminal_ledger and complete_last and monotonic_ns()-ledger.wall_start>=2050_000_000_000:
                counts["wall_guard"]=dict(nfe=len(ledger.history),calls=counts["native_mip_calls"],epoch=epoch)
                break
            if stalled == 96 and complete_last:
                if "pre_extension" not in counts:
                    counts["pre_extension"] = dict(nfe=len(ledger.history),cap=cap,stalled=stalled,
                                        calls=counts["native_mip_calls"],epoch=epoch,
                                        cpu_ns=process_time_ns()-ledger.begin)
                if counts["native_mip_calls"]-counts["pre_extension"]["calls"]>50000:
                    if not terminal_ledger:
                        raise ArithmeticError("Terminal cap did not complete after 50000 additional MIP calls")
                    if "guard" not in counts:
                        counts["guard"]=dict(nfe=len(ledger.history),cap=cap,stalled=stalled,
                               calls=counts["native_mip_calls"],epoch=epoch,cpu_ns=process_time_ns()-ledger.begin)
                    # Retain cuts, RNG, elites, exclusions and the global NFE counter.
                # Same final cap, ledger, RNG, cuts, elites and epoch. Only the 96-miss counter restarts.
                stalled = 0
            if slice_deadline is not None and process_time_ns() >= slice_deadline:
                break
            place = ledger.layouts[counts["native_mip_calls"] % len(ledger.layouts)]
            choices = [(value, mask) for k, (value, mask) in elites[place].items() if k <= cap]
            center_value, center_mask = min(choices)
            if epoch % 6 == 5 and len(choices) > 1:
                center_value, center_mask = rng.choice(choices)
            center = _design(place, center_mask, n)[1:]
            length = min(n, 10+(epoch % 9)+min(stalled//4, 8))
            first = rng.randrange(n)
            free = (sorted((first+i) % n for i in range(length)) if epoch % 2 == 0
                    else sorted(rng.sample(range(n), length)))
            outside = ((1 << n)-1) ^ sum(1 << (n-1-i) for i in free)
            same_outside = (_design(place, mask, n)[1:] for mask in reversed(ledger.observed[place])
                            if (mask ^ center_mask) & outside == 0)
            forbidden = list(islice(same_outside, 64))
            if scip:
                counts["max_local_exclusions"] = max(counts["max_local_exclusions"], len(forbidden))
                counts["max_retained_waveform_rows"] = max(counts["max_retained_waveform_rows"], len(banks[place]))
            target = max(0., center_value*(1.-.002)) if targeted and stalled < 2 else None
            counts["target_calls"] += target is not None
            counts["target_relaxations"] += targeted and target is None
            round_seed = rng.randrange(1, 2**31)
            recovery = ({"recover": True, "fixture": baseline_repair == "fixture" and counts["native_mip_calls"] == 0}
                        if baseline_repair is not None else {})
            if node_trial is not None:
                recovery["node_trial"]=node_trial
            if (scip or multi) and slice_deadline is not None:
                recovery["seconds"] = max(0.001, (slice_deadline-process_time_ns())/1e9)
            found, failure, recovered = repair(movement, lower, upper, banks[place], center, free, forbidden, cap, target,
                                               round_seed, **recovery)
            counts["native_mip_calls"] += 1
            if recovered:
                counts["callback_recoveries"] += 1
            if failure is not None:
                counts["native_mip_errors"] += 1
                if failure == "vector::reserve without solution callback":
                    counts["native_reserve_failures"] += 1
                counts.setdefault("first_mip_error", failure)
            counts["max_local_integer_vars"] = max(counts["max_local_integer_vars"], len(free))
            before = len(ledger.history)
            for bits in found:
                if len(ledger.history) >= stop:
                    break
                if multi and slice_deadline is not None and process_time_ns() >= slice_deadline:
                    break
                mask = sum(int(bit) << (n-1-i) for i, bit in enumerate(bits))
                if _switch_count(mask, n) > cap:
                    raise ArithmeticError("The waveform MIP returned an assignment outside its cyclic switch budget")
                if mask not in ledger.observed[place]:
                    measure(place, mask, *ledger.measure(place, mask, method))
                    counts["native_mip_replays"] += 1
            stalled = stalled+1 if before == len(ledger.history) else 0
            epoch += 1

    if multi:
        return _finish_pareto(ledger, method, counts | {"epsilon_caps": list(caps)})
    if scip:
        counts.update(solve_calls=counts["native_mip_calls"], waveform_cuts=counts["waveform_rows"],
                      retained_waveform_limit=banks[ledger.layouts[0]].maxlen, local_exclusion_limit=64)
    return {**_costs(ledger), "method": method, "candidate": candidate_id(_design(*ledger.best, n)),
            "best_ue": ledger.best_ue, "history": ledger.history, "counts": counts,
            "termination": "replay-budget" if len(ledger.history) == budget else "solver-stalled"}


def _cp_sat_model(cp_model, n, cap, frozen, free, rows, repeats, weighted_sum):
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x_{i}") for i in range(n)]
    ab = [model.new_bool_var(f"ab_{i}") for i in range(n)]
    ba = [model.new_bool_var(f"ba_{i}") for i in range(n)]
    z = model.new_int_var(0, 10_000_000_000, "strain")
    for t in range(n):
        model.add_allowed_assignments((x[t-1], x[t], ab[t], ba[t]),
                                      ((0, 0, 0, 0), (0, 1, 1, 0), (1, 0, 0, 1), (1, 1, 0, 0)))
        if t not in free:
            model.add(x[t] == frozen[t])
        else:
            model.add_hint(x[t], frozen[t])
    model.add(sum(ab+ba) <= cap)
    variables = x+ab+ba
    for offset, coeffs in rows:
        model.add(z >= offset + weighted_sum(variables, coeffs))
    free_vars = [x[i] for i in free]
    for bits in repeats:
        model.add_forbidden_assignments(free_vars, [[bits[i] for i in free]])
    model.minimize(z)
    return model, x, z


def _cp_sat_repair(n, cap, frozen, free, rows, repeats, seed, *, seconds=None, verify_model=False):
    from ortools.sat.python import cp_model

    model, x, z = _cp_sat_model(cp_model, n, cap, frozen, free, rows, repeats, cp_model.LinearExpr.weighted_sum)
    if verify_model:
        def scalar_sum(variables, coefficients):
            return sum(value*var for var, value in zip(variables, coefficients, strict=True) if value)

        original, _, _ = _cp_sat_model(cp_model, n, cap, frozen, free, rows, repeats, scalar_sum)
        if str(model.proto) != str(original.proto):
            raise ArithmeticError("Faster CP-SAT assembly changed the original repair model")

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_deterministic_time = 0.02
    if seconds is not None:
        solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return tuple(int(solver.value(v)) for v in x), solver.value(z)/100_000
    return None


def solve_integer_baseline(oracle, start, seed, budget, method, *, seconds=None):
    """Evaluate distinct feasible SCIP or CP-SAT proposals on the common physical oracle."""
    from collections import deque

    from cyclelab.opt.ring_search import _Ledger, _costs, _validate
    from cyclelab.opt.streamed import peak_replay

    _validate(oracle, seconds, max_tasks=192)
    if method not in ("scip-waveform-cuts", "cp-sat-lns") or type(budget) is not int or budget < 1:
        raise ValueError("Expected a known integer baseline and a positive replay budget")
    if method == "scip-waveform-cuts":
        return solve_waveform_fixed_nfe(oracle, start, seed, budget, method, seconds=seconds)
    begin, wall = process_time_ns(), monotonic_ns()
    ledger = _Ledger(oracle, begin, wall, budget, seconds)
    ledger.peak_replay = peak_replay(oracle)
    spectrum = rfft(power_basis(oracle.trace, oracle.dt), axis=1)
    witnesses = {layout: _WitnessRows(oracle, layout, spectrum) for layout in ledger.layouts}
    layout, mask = _initial_node(start, ledger.layouts, ledger.n)
    candidates = {layout: {} for layout in ledger.layouts}
    recent = {layout: deque(maxlen=64) for layout in ledger.layouts}
    solve_calls = 0

    def observe(place, bits):
        if bits in candidates[place]:
            return
        mask_value = _initial_node(candidate_id((place, *bits)), ledger.layouts, ledger.n)[1]
        if _switch_count(mask_value, ledger.n) > oracle.cap:
            raise ArithmeticError("An integer repair violated the cyclic switch cap")
        _, scores, extrema = ledger.measure(place, mask_value, method)
        candidates[place][bits] = float(scores[-1])
        vector = np.r_[1., schedule_vector(bits)]
        for _, row in islice(witnesses[place].rows(scores, extrema, vector), 4):
            for sign in (-1, 1):
                weights = np.floor(sign*row*100_000).astype(np.int64).tolist()
                recent[place].append((weights[0], weights[1:]))

    observe(layout, _design(layout, mask, ledger.n)[1:])
    for chip in (0, 1):
        for place in ledger.layouts:
            if ledger.can_replay():
                observe(place, (chip,)*ledger.n)

    def remaining_time():
        return None if ledger.deadline is None else max(0.001, (ledger.deadline-process_time_ns())/1e9)

    rng = Random(seed)
    stalled = 0
    while ledger.can_replay() and stalled < 64:
        place = ledger.layouts[solve_calls % len(ledger.layouts)]
        frozen = min(candidates[place], key=candidates[place].get)
        free = sorted(rng.sample(range(ledger.n), min(ledger.n, 10+solve_calls % 9)))
        outside = ((1 << ledger.n)-1) ^ sum(1 << (ledger.n-1-i) for i in free)
        center = _initial_node(candidate_id((place, *frozen)), ledger.layouts, ledger.n)[1]
        repeats = [_design(place, mask, ledger.n)[1:] for mask in ledger.observed[place] if not (mask ^ center) & outside]
        answer = _cp_sat_repair(ledger.n, oracle.cap, frozen, free, recent[place], repeats,
                                rng.randrange(1, 2**31), seconds=remaining_time(), verify_model=solve_calls < 2)
        solve_calls += 1
        if answer is None:
            stalled += 1
        elif ledger.can_replay():
            observe(place, answer[0])
            stalled = 0
    count = len(ledger.history)
    return {**_costs(ledger), "method": method, "candidate": candidate_id(_design(*ledger.best, ledger.n)),
            "best_ue": ledger.best_ue, "history": ledger.history,
            "termination": "replay-budget" if count == budget else "cpu-budget" if not ledger.has_cpu() else "solver-stalled",
            "counts": {"solve_calls": solve_calls, "waveform_cuts": 0, "model_proto_checks": min(2, solve_calls)}}
