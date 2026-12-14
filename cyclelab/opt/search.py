from base64 import b64decode, b64encode
import math
from random import Random
from time import process_time_ns
from zlib import compress, decompress
import numpy as np
from scipy.fft import irfft, rfft
from cyclelab.core.thermal import Package, periodic_impulses
from cyclelab.core.mechanics import drives_and_ports
from cyclelab.opt.contract import candidate_id, schedule


def prepare_kernel(local, macro, trace, grid, layout, *, capacity_scale=1.0, column_capacity_scale=None):
    package = Package(macro, layout, grid["dx_mm"])
    if capacity_scale != 1.0:
        if not math.isfinite(capacity_scale) or capacity_scale <= 0:
            raise ValueError("Thermal capacity scale must be positive")
        package.capacity *= capacity_scale
    offsets = macro["pilot_assumptions"]["layouts_chip_origins_mm"][layout]
    _, ports, names, drives = drives_and_ports(package, offsets, local["material_MPa_poisson_ppm_K"])
    if column_capacity_scale is not None:
        if (len(column_capacity_scale) != drives.shape[1]
                or any(not math.isfinite(value) or value <= 0 for value in column_capacity_scale)):
            raise ValueError("Expected a positive thermal mass factor for each die footprint")
        original = math.fsum(package.capacity)
        columns = package.capacity.reshape(-1, package.nxy)
        for index, factor in enumerate(column_capacity_scale):
            columns[:, drives[-package.nxy:, index] > 0] *= factor
        if not math.isclose(math.fsum(package.capacity), original, rel_tol=1e-12, abs_tol=0.):
            raise ValueError("Asymmetric column mass must preserve total package heat capacity")
    dt = grid["dt_ms"]
    bins = round(trace["period_ms"]/dt)
    spectrum, diagnostics = periodic_impulses(package, drives, np.empty(0, dtype=int), ports, bins, dt*1e-3,
                                             check_phase=True)
    data = b64encode(compress(spectrum.astype("<c16", copy=False).tobytes())).decode("ascii")
    return {"layout": layout, "trace": trace, "mesh": grid, "shape": list(spectrum.shape),
            "ports": names, "diagnostics": diagnostics, "spectrum": data}


class PhysicalOracle:
    def __init__(self, kernels, mechanics, cap, *, deadline_slack_ms=.75):
        self.kernels = {k["layout"]: np.frombuffer(decompress(b64decode(k["spectrum"])), dtype="<c16").reshape(k["shape"])
                        for k in kernels}
        self.trace, self.dt = kernels[0]["trace"], kernels[0]["mesh"]["dt_ms"]
        self.mappings = np.asarray(mechanics["strain_map_per_port"])
        self.cap = cap
        self.deadline_slack_ms = deadline_slack_ms
        self.bins = round(self.trace["period_ms"]/self.dt)
        if any(k["trace"] != self.trace or k["mesh"]["dt_ms"] != self.dt for k in kernels):
            raise ValueError("The thermal kernels disagree on the service or sampling")

    def __call__(self, design):
        layout, *policy = design
        power, service = schedule(self.trace, policy, self.dt)
        if (service["migrations_per_period"] > self.cap
                or service["minimum_deadline_slack_ms"] != self.deadline_slack_ms):
            raise ValueError("An evaluator received an infeasible design")
        samples = irfft(np.einsum("foc,fc->fo", self.kernels[layout], rfft(power, axis=0)), n=self.bins, axis=0)
        histories = np.einsum("tpc,sc->spt", samples.reshape(self.bins, 8, 5), self.mappings)
        return float(np.ptp(histories, axis=2).max()*1e6)


def _thermal_bound_search(n, cap, layout, measured, heat, stress, evaluate, pad, setup, progress, ordinal,
                          strain_pad=0.):
    """Bound the minimum peak on the full cyclic domain, then refine feasible neighborhoods."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from cyclelab.opt.affine import movement_constraints

    ceiling = setup["ceiling_K"]
    move, lo, hi = movement_constraints(n, cap)
    objective = np.eye(1, 3*n+1, 3*n)[0]
    integer = np.r_[np.ones(n), np.zeros(2*n+1)]
    bounds = Bounds(np.zeros(3*n+1), np.r_[np.ones(3*n), np.inf])
    lower, rounds, status = 0., 0, None
    prefix = layout+":"

    def order():
        return sorted((max(row["peak_K"].values()), name)
                      for name, row in measured.items() if name.startswith(prefix))

    if "gain_weight" in setup:
        # The two grids have different control amplitudes. Separate each
        # signed difference against its own control. A negative epigraph
        # needs both thermal headroom and an improvement on both grids.
        refs = setup["control_grid_strain_ue"]
        weight = setup["gain_weight"]
        joint = Bounds(np.r_[np.zeros(3*n), -max(refs.values())], bounds.ub)
        for name in setup["excluded"]:
            if name.startswith(prefix):
                evaluate(np.array([int(c == "B") for c in name[len(prefix):]]))

        def rows():
            temp = np.array(list(heat.values()))
            if "joint_limit_K" not in setup:
                temp[:, 0] -= ceiling
            strain = np.array(list(stress.values()))
            limit = np.array([refs[key[0]] for key in stress])
            signed = np.vstack((strain, -strain))
            signed[:, 0] -= np.tile(limit, 2)
            return temp, signed

        def score(item, penalty):
            h = max(item["peak_K"].values())-ceiling
            s = max(value-refs[g] for g, value in item["strain_ue"].items())
            return max(penalty*h, s), s, h

        if "joint_limit_K" in setup:
            from cyclelab.opt.affine import schedule_vector
            # Every admissible schedule satisfies every active row. Leave
            # all assignments in the domain, including previously tested
            # ones. The extra 1 mK lets an infeasible relaxation separate
            # the physical cap even with finite precision.
            estimate = setup["joint_limit_K"]
            thermal_guard = pad+2e-6
            strain_guard = strain_pad+2e-6
            evaluate(np.array([int(c == "B") for c in setup["joint_start"][len(prefix):]]))
            limited = Bounds(bounds.lb, np.r_[np.ones(3*n), estimate+thermal_guard])
            start = setup["joint_start"]
            witness = np.r_[schedule_vector([int(c == "B") for c in start[len(prefix):]]), 0.]
            row_error = 0.
            for turn in range(8):
                progress("joint-limit", turn, 8, unit="rounds")
                temp, signed = rows()
                a = np.column_stack((temp[:, 1:], -np.ones(len(temp))))
                b = np.column_stack((signed[:, 1:], np.zeros(len(signed))))
                # Test the actual solver inequalities, including the RHS,
                # against the independent convolution at the frozen start.
                thermal = LinearConstraint(a, -np.inf, -temp[:, 0])
                mechanical = LinearConstraint(b, -np.inf, strain_guard-signed[:, 0])
                actual = measured[start]
                row_error = max(row_error,
                    abs(float(max(a @ witness-thermal.ub))-max(actual["peak_K"].values())),
                    abs(float(max(b @ witness-mechanical.ub))+strain_guard-score(actual, weight)[1]))
                if row_error > 1e-6:
                    raise ArithmeticError("Joint constraint offsets disagree with the frozen waveform")
                result = milp(objective, integrality=integer, bounds=limited,
                    constraints=(LinearConstraint(move, lo, hi), thermal, mechanical),
                    options={"node_limit": 131072, "time_limit": 80., "mip_rel_gap": 1e-8})
                rounds += 1
                status = int(result.status)
                if status == 2:
                    lower = estimate
                    break
                if status not in (0, 1):
                    raise ArithmeticError("No usable thermal and strain relaxation")
                dual = getattr(result, "mip_dual_bound", None)
                if dual is not None and math.isfinite(dual):
                    lower = max(lower, float(dual)-thermal_guard)
                if lower > ceiling or result.x is None:
                    break
                old = len(measured)
                name = evaluate(np.rint(result.x[:n]).astype(int))
                _, delta, excess = score(measured[name], weight)
                if len(measured) == old or (delta < 0. and excess <= 0. and name not in setup["excluded"]):
                    break
            best = min(max(row["peak_K"].values()) for row in measured.values() if score(row, weight)[1] <= 1e-6)
            if lower > best+thermal_guard:
                raise ArithmeticError("Combined lower bound exceeds a directly evaluated schedule")
            return {"thermal_rows": len(heat), "strain_rows": len(stress), "rounds": rounds, "status": status,
                    "temperature_guard_K": thermal_guard, "strain_guard_ue": strain_guard,
                    "lower_K": lower, "measured_K": best, "row_error": row_error, "excluded": lower > ceiling}

        # The weighted objective orders candidates only. Fine replay
        # always applies the original, unweighted physical thresholds.
        for turn in range(12):
            progress("joint-grid", turn, 52, unit="rounds")
            temp, signed = rows()
            cuts = np.vstack((weight*temp, signed))
            matrix = np.column_stack((cuts[:, 1:], -np.ones(len(cuts))))
            result = milp(objective, integrality=integer, bounds=joint,
                          constraints=(LinearConstraint(move, lo, hi), LinearConstraint(matrix, -np.inf, -cuts[:, 0])),
                          options={"node_limit": 16384, "time_limit": 10., "mip_rel_gap": 1e-8})
            rounds += 1
            status = int(result.status)
            if status not in (0, 1):
                raise ArithmeticError("Joint thermal search lost its control policy")
            if result.x is None:
                break
            old = len(measured)
            evaluate(np.rint(result.x[:n]).astype(int))
            if len(measured) == old:
                break

        i, j = np.triu_indices(n)
        x = np.arange(n)
        edits = np.vstack(((x >= i[:, None]) & (x <= j[:, None]),
                           (x == i[:, None]) | (x == j[:, None])))
        edits = np.unique(np.vstack((edits, ~edits)), axis=0)
        visits = 0
        for turn in range(40):
            progress("joint-grid", 12+turn, 52, unit="rounds")
            penalty = weight*(1., .25, 4., 1.)[turn % 4]
            pool = sorted(measured.values(), key=lambda row: score(row, penalty))
            name = pool[(turn % 7) % len(pool)]["candidate"]
            bits = np.array([c == "B" for c in name[len(prefix):]])
            trial = np.logical_xor(bits, edits).astype(np.int8)
            changes = trial-np.roll(trial, 1, axis=1)
            keep = np.count_nonzero(changes, axis=1) <= cap
            trial, changes = trial[keep], changes[keep]
            designs = np.column_stack((np.ones(len(trial)), trial, changes > 0, changes < 0))
            temp, signed = rows()
            def predict(cuts):
                return np.concatenate([(part @ cuts.T).max(axis=1) for part in np.array_split(designs, 32)])
            h, s = predict(temp), predict(signed)
            rank = np.lexsort((h, s, np.maximum(penalty*h, s)))
            fresh = 0
            for idx in rank:
                if candidate_id((layout, *trial[idx])) in measured:
                    continue
                evaluate(trial[idx])
                fresh += 1
                if fresh == 2:
                    break
            visits += fresh
            if not fresh:
                break
        best = min((score(row, weight), key) for key,row in measured.items() if key not in setup["excluded"])
        return {"thermal_rows": len(heat), "strain_rows": len(stress), "rounds": rounds, "status": status,
                "local": visits, "closest": measured[best[1]], "joint_ue": best[0][0]}

    if "remaining" in setup:
        # The other layout was excluded by its original all-policy lower
        # bound. Here each no-good removes exactly one binary vector with
        # an independent replay, or one new survivor awaiting a replay.
        removed = {key for key in setup["excluded"] if key.startswith(prefix)}
        initial = len(removed)
        survivors = []
        guard = pad+2e-6
        for turn in range(24):
            progress("zero-residual", turn, 24, unit="rounds")
            cuts = np.array(list(heat.values()))
            constraints = [LinearConstraint(move, lo, hi),
                           LinearConstraint(np.column_stack((cuts[:,1:], -np.ones(len(cuts)))),
                                            -np.inf, -cuts[:,0])]
            if removed:
                bits = np.array([[int(c == "B") for c in key[len(prefix):]] for key in sorted(removed)])
                # sum_{ones}(1-x_i) + sum_{zeros}x_i >= 1
                constraints.append(LinearConstraint(np.pad(1-2*bits, ((0,0),(0,2*n+1))),
                                                    1-bits.sum(axis=1), np.inf))
            result = milp(objective, integrality=integer, bounds=bounds, constraints=constraints,
                          options={"node_limit": 16384, "time_limit": 12., "mip_rel_gap": 1e-8})
            rounds += 1
            status = int(result.status)
            dual = getattr(result, "mip_dual_bound", None)
            if dual is not None and math.isfinite(dual):
                lower = max(lower, float(dual)-guard)
            if lower > ceiling or result.x is None:
                break
            name = evaluate(np.rint(result.x[:n]).astype(int))
            if name in removed:
                raise ArithmeticError("A previously removed thermal policy was selected again")
            peak = max(measured[name]["peak_K"].values())
            if peak <= ceiling+guard:
                survivors.append(name)
                removed.add(name)
                if len(survivors) == setup["remaining"]:
                    break
            elif len(heat) == len(cuts):
                break
        others = [v for v, name in order() if name not in removed]
        if status not in (0, 1) or others and lower > min(others)+1e-7:
            raise ArithmeticError("Residual thermal bound contradicts an unexcluded measurement")
        return {"thermal_rows": len(heat), "strain_rows": len(stress), "rounds": rounds, "status": status,
                "previous": initial, "survivors": survivors, "remaining_lower_K": lower, "residual_K": pad,
                "closed": lower > ceiling}

    # Each maximum is also a lower bound on U = Tf + max|Tg-Tf| + closure.
    # Use only temperature cuts for the bound, with no strain, seed,
    # neighborhood or exclusion restrictions on the feasible set.
    for turn in range(12):
        progress("zero-global", ordinal*40+turn, 80, unit="rounds")
        cuts = np.array(list(heat.values()))
        matrix = np.column_stack((cuts[:,1:], -np.ones(len(cuts))))
        result = milp(objective, integrality=integer, bounds=bounds,
            constraints=(LinearConstraint(move, lo, hi), LinearConstraint(matrix, -np.inf, -cuts[:,0])),
            options={"node_limit": 16384, "time_limit": 12., "mip_rel_gap": 1e-8})
        rounds += 1
        status = int(result.status)
        dual = getattr(result, "mip_dual_bound", None)
        if dual is not None and math.isfinite(dual):
            lower = max(lower, float(dual)-pad-1e-6)
        if lower > ceiling or result.x is None:
            break
        old = len(measured)
        evaluate(np.rint(result.x[:n]).astype(int))
        if len(measured) == old:
            break
    # Re-rank contiguous ring edits and arbitrary pairs against the active
    # samples. Every selected policy contributes new full-grid peaks.
    visits = 0
    if lower <= ceiling:
        i, j = np.triu_indices(n)
        indices = np.arange(n)
        flips = np.vstack(((indices >= i[:,None]) & (indices <= j[:,None]),
                           (indices == i[:,None]) | (indices == j[:,None])))
        edits = np.unique(np.vstack((flips, ~flips)), axis=0)
        for turn in range(28):
            progress("zero-local", ordinal*40+12+turn, 80, unit="rounds")
            pool = order()
            name = pool[(turn % 5) % len(pool)][1]
            parent = np.array([c == "B" for c in name[len(prefix):]])
            policies = np.logical_xor(parent, edits).astype(np.int8)
            changes = policies-np.roll(policies, 1, axis=1)
            keep = np.count_nonzero(changes, axis=1) <= cap
            policies, changes = policies[keep], changes[keep]
            x = np.column_stack((np.ones(len(policies)), policies, changes > 0, changes < 0))
            def active_peak(rows):
                cuts = np.array(list(rows.values()))
                return np.concatenate([(a @ cuts.T).max(axis=1) for a in np.array_split(x, 16)])
            peak = active_peak(heat)
            if turn % 3 == 2 and np.any(peak <= ceiling):
                value = active_peak(stress)
                rank = np.lexsort((value, np.maximum(0., peak-ceiling)))
            else:
                rank = np.argsort(peak, kind="stable")
            fresh = 0
            for idx in rank:
                bits = policies[idx]
                if candidate_id((layout, *bits)) in measured:
                    continue
                evaluate(bits)
                fresh += 1
                if fresh == 3:
                    break
            visits += fresh
            if not fresh:
                break
    minimum = order()[0][0]
    if lower > minimum+1e-7 or not status in (0, 1):
        raise ArithmeticError("Thermal bound inconsistent with a measured feasible policy")
    return {"thermal_rows": len(heat), "strain_rows": len(stress), "rounds": rounds, "status": status,
            "lower_K": lower, "measured_K": minimum, "residual_K": pad, "local": visits,
            "excluded_by_bound": lower > ceiling}


def rank_work_neighbors(profile, plan, progress):
    """Screen service-equivalent edits using reusable matched-grid temperature and strain histories."""
    from hashlib import sha256
    from cyclelab.core.dissipation import _materials, _periodic
    from cyclelab.core.material import R
    from cyclelab.core.thermal import periodic_trbdf2_witnesses
    from cyclelab.opt.affine import power_basis

    n, cap = profile["task_count"], profile["cap"]
    trace, mesh = profile["trace"], profile["mesh"]
    step = mesh["dt_ms"]
    geometry = profile["physics_definition"]
    macro = geometry["wluf-two-layouts"]
    layout, bits = plan["control"].split(":")
    mappings = np.asarray(profile["nominal_ports"]["strain_map_per_port"])
    offsets = macro["pilot_assumptions"]["layouts_chip_origins_mm"][layout]
    model = profile["material_replay"]
    control = model["control"]
    materials = _materials(**model)
    conditions = [c for c in control["conditions"] if c["period_kind"]=="service" and c["temperature_delay_cycles"]==0]
    ref_K, ref_MPa = control["calibration_reference_K"], control["Norton_reference_stress_MPa"]
    progress("work-basis", 0, 1, unit="panels")
    package = Package(macro, layout, mesh["dx_mm"])
    nodes, ports, _, drives = drives_and_ports(package, offsets, geometry["wluf-corner"]["material_MPa_poisson_ppm_K"])
    basis = power_basis(trace, step)
    bins = basis.shape[1]
    spectrum, _ = periodic_trbdf2_witnesses(package, drives, nodes, bins, step*1e-3, ports=ports)
    top = len(nodes)
    port_response = spectrum[:, :, top:, :]
    kernel = irfft(spectrum[:, :, :top, :], n=bins, axis=0)
    guards = {}
    def source(digits):
        policy = tuple(int(c=="B") for c in digits)
        watts, service = schedule(trace, policy, step)
        if service["minimum_deadline_slack_ms"] < .75 or service["migrations_per_period"] > cap:
            raise ArithmeticError("Service changed in the work screen")
        return rfft(watts, axis=0)
    def peak(power):
        field = irfft(np.einsum("fsoc,fc->fso", spectrum[:,:,:top,:], power), n=bins, axis=0)
        for a in (0,top//2):
            side = field[:,:,a:a+top//2]
            peaks = side.max(axis=(1,2))
            for segment in np.array_split(np.arange(bins), 8 if not guards else 3):
                tick = int(segment[peaks[segment].argmax()])
                phase,node = np.unravel_index(side[tick].argmax(),side[tick].shape)
                key = tick,phase,node+a
                if key not in guards:
                    impulse = kernel[(tick-np.arange(bins))%bins,phase,node+a]
                    guards[key] = np.einsum("itc,tc->i",basis,impulse)
        return float(field.max())
    def history(power):
        return irfft(np.einsum("fsoc,fc->fso",port_response,power), n=bins,axis=0).reshape(-1,8,5)
    def metrics(hist):
        strain = hist @ mappings.T
        amplitude = float(np.ptp(strain,axis=0).max()*1e6)
        # Periodic scalar Norton midpoint recurrence on the end-of-step samples.
        # Integrate the five ports before linear projection onto the restraint maps.
        end = hist[1::2]
        mid = (end + np.roll(end,-1,axis=0))*.5
        delta = np.roll(end,-1,axis=0)-end
        inv = (1/ref_K-1/(mid[:,:,1]+control["sink_K"]))/R
        steady = materials["steady"]
        rate = steady["modulus_MPa"]*steady["Norton_rate_ref_per_s"]/ref_MPa
        scores = []
        for q in (0,50000,90000):
            weight = np.exp(q*inv)
            factor = (.5*rate*step*1e-3)*weight
            products = np.cumprod((1-factor)/(1+factor), axis=0)
            sums = np.cumsum(delta/((1+factor)*products)[:,:,None],axis=0)
            initial = sums[-1]*(products[-1]/(1-products[-1]))[:,None]
            state = products[:,:,None]*(initial+sums)
            stress = .5*(state+np.roll(state,1,axis=0))
            gram = np.einsum("tpi,tpj->pij",stress*weight[:,:,None],stress)
            scores.append(float(np.max(((mappings@gram)*mappings).sum(axis=2))))
        return amplitude,np.array(scores)
    def coarse_work(hist):
        fields = hist[1::2]
        strain = np.einsum("tpc,bc->tbp",fields,mappings)
        values = []
        for c in conditions:
            out = _periodic(strain,fields[:,:,1]+control["sink_K"],materials[c["model"]],c,
                            ref_K,ref_MPa,trace["period_ms"]*.001,1)
            values.append(float(out["power"].max()))
        return np.array(values)
    initial = source(bits)
    base_peak = peak(initial)
    baseline = history(initial)
    base_amp,base_cost = metrics(baseline)
    if plan["matched"] is not None and max(abs(base_peak-plan["matched"][0]), abs(base_amp-plan["matched"][1])) > 1e-6:
        raise ArithmeticError("The impulse basis changed the matched control")
    if plan["phase"] == "pool":
        # Fair ranking test: every rule observes precisely the same full matched-grid evaluations.
        from time import process_time_ns
        started = process_time_ns()
        def flip(word, keys):
            chars = list(word)
            for pos in keys:
                chars[pos % n] = "A" if chars[pos % n] == "B" else "B"
            return "".join(chars)
        words = {flip(bits, range(i,i+length)) for i in range(n) for length in range(1,n)}
        words.update(flip(bits,(i,j)) for i in range(n) for j in range(i+1,n))
        exclude = set(plan["exclude"])
        pool = sorted(w for w in words if layout+":"+w not in exclude
                      and sum(w[i]!=w[i-1] for i in range(n)) <= cap)
        best = {}
        draws = []
        qualified = 0
        for i,word in enumerate(pool):
            if i%64==0:
                progress("work-pool",i,len(pool),unit="schedules")
            power = source(word)
            temperature = float(irfft(np.einsum("fsoc,fc->fso",spectrum[:,:,:top,:],power),
                                      n=bins, axis=0).max())
            amplitude, costs = metrics(history(power))
            if temperature-base_peak > .32 or amplitude >= base_amp:
                continue
            qualified += 1
            ratios = (costs/base_cost).tolist()
            candidate = dict(candidate=layout+":"+word,peak_K=temperature,strain_ue=amplitude,
                             proxy=ratios[0],weighted=max(ratios),by_activation=ratios)
            if plan.get("sample_prefix"):
                draws.append(candidate)
            for key in ("peak_K","strain_ue","proxy","weighted"):
                if key not in best or candidate[key] < best[key][key]:
                    best[key] = candidate
        progress("work-pool",len(pool),len(pool),unit="schedules")
        output = dict(matched=[base_peak,base_amp],proposed=len(pool),qualified=qualified,
                      pool_sha256=sha256("".join(pool).encode()).hexdigest(),choices=best,
                      pool_cpu_ns=process_time_ns()-started)
        if draws:
            # Uniform sample without replacement. Keyed on the source and policy, never the scores.
            priorities = sorted(draws,key=lambda r:sha256((plan["sample_prefix"]+r["candidate"]).encode()).digest())
            output["sample"] = priorities[:50]
            output["single_rates"] = {name:min(draws,key=lambda r:(r["by_activation"][j],r["candidate"]))
                                      for j,name in ((1,"Q50"),(2,"Q90"))}
            output["accepted_sha256"] = sha256("".join(t["candidate"] for t in draws).encode()).hexdigest()
        return output
    progress("work-basis", 1, 1, unit="panels")
    lane = plan["part"]
    rng = Random(profile["seed"]+lane)
    excluded = set(plan["exclude"])
    starts = [x.split(":")[1] for x in plan["starts"]]
    seen = set(starts)
    measured, exact = {}, {}
    target = (.18, .28, .32, .21)[lane]
    gain_target = (5., 10., 3., 18.)[lane]
    def rank(delta,gain,ratio):
        return ratio + .004*max(0.,gain_target-gain)+.00025*max(0.,-gain)+.17*max(0.,delta-target)
    def propose(parents):
        pool = set()
        for parent in parents:
            # Move a boundary, flip a short block, or move two jobs together.
            for i in range(n):
                for length in range(1, min(n,9)):
                    end = (i+length)%n
                    changes = set(range(i,i+length)) if i+length<=n else set(range(i,n))|set(range(end))
                    pool.add("".join(("A" if c=="B" else "B") if j in changes else c for j,c in enumerate(parent)))
                for j in range(i+1,n):
                    s = list(parent)
                    for pos in (i,j):
                        s[pos] = "A" if s[pos]=="B" else "B"
                    pool.add("".join(s))
            for _ in range(600):
                s = list(parent)
                for _ in range(rng.randrange(2,5)):
                    start = rng.randrange(n)
                    for offset in range(rng.randrange(1, 6)):
                        j = (start+offset)%n
                        s[j] = "A" if s[j]=="B" else "B"
                pool.add("".join(s))
        names = sorted(word for word in pool-seen if sha256(word.encode()).digest()[0]%4==lane
                       and sum(bit!=word[j-1] for j,bit in enumerate(word))<=cap)
        seen.update(names)
        return names
    parents = starts
    for gen in range(plan["rounds"]):
        progress("work-screen",gen,plan["rounds"],unit="rounds")
        names = propose(parents)
        if not names:
            break
        heat = np.stack(list(guards.values()))
        digits = np.frombuffer("".join(names).encode(),dtype=np.uint8).reshape(-1,n).astype(float)-65.
        change = digits-np.roll(digits,1,axis=1)
        x = np.column_stack((digits,np.maximum(change,0),np.maximum(-change,0)))
        lower = np.concatenate([(b@heat[:,1:].T + heat[:,0]).max(axis=1)-base_peak
                                for b in np.array_split(x,1+len(x)//256)])
        order = sorted(range(len(names)), key=lambda i:(max(0.,lower[i]-target),rng.random()))
        for i in order[:192]:
            word = names[i]
            if lower[i]>.65 and len(measured)>30:
                break
            value, cost = metrics(history(source(word)))
            gain = base_amp-value
            ratio = float(np.max(cost/base_cost))
            measured[word] = (rank(lower[i],gain,ratio),gain,ratio)
        for word in sorted((k for k in measured if k not in exact),key=lambda k:measured[k])[:16]:
            delta = peak(source(word))-base_peak
            _,gain,ratio = measured[word]
            exact[word] = (rank(delta,gain,ratio),delta,gain,ratio)
        order = sorted(exact,key=exact.get)
        parents = order[:5]+rng.sample(order[5:40],min(3,len(order[5:40])))+[bits]
    finalists = sorted((k for k in exact if layout+":"+k not in excluded and exact[k][1]<.48
                        and exact[k][2]>0),key=exact.get)[:10]
    reference = coarse_work(baseline)
    ranked = []
    for i,word in enumerate(finalists):
        progress("work-shortlist",i,len(finalists),unit="candidates")
        _,delta,gain,proxy = exact[word]
        ratio = float(np.max(coarse_work(history(source(word)))/reference))
        ranked.append(dict(candidate=layout+":"+word, gain_ue=gain, delta_K=delta, proxy=proxy,
                           ratio=ratio, score=rank(delta,gain,ratio)))
    ranked.sort(key=lambda x:(x["score"],x["candidate"]))
    return dict(proposed=len(seen)-len(set(starts)), screened=len(measured), peaks=len(exact),
                constraints=len(guards), shortlist=ranked[:4], matched=[base_peak,base_amp])


def screen_thermal_affine(payload, progress):
    """Separate active temperature and strain samples on both coarse TR-BDF2 grids."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from cyclelab.opt.affine import movement_constraints, power_basis, schedule_vector
    from cyclelab.core.thermal import periodic_trbdf2_witnesses

    setup = payload["thermal_plan"]
    started = process_time_ns()
    n, cap = payload["task_count"], payload["cap"]
    grids, trace = setup["grid"], payload["trace"]
    macro = payload["physics_definition"]["wluf-two-layouts"]
    material = payload["physics_definition"]["wluf-corner"]["material_MPa_poisson_ppm_K"]
    maps = np.asarray(payload["nominal_ports"]["strain_map_per_port"])
    source, digits = setup["control"].split(":")
    base = np.asarray(["AB".index(c) for c in digits], dtype=int)
    move, lo, hi = movement_constraints(n, cap)
    objective = np.eye(1, 3*n+1, 3*n)[0]
    bounds = Bounds(np.zeros(3*n+1), np.r_[np.ones(3*n), np.inf])
    integer = np.r_[np.ones(n), np.zeros(2*n+1)]
    measured = {}
    evidence = {}
    error = 0.
    zero = setup.get("zero_only", False)
    margins = (setup.get("target_margin_K", 0.),) if zero else (0., .5, 1.)
    for ordinal, (layout, offsets) in enumerate(macro["pilot_assumptions"]["layouts_chip_origins_mm"].items()):
        if ("remaining" in setup or "gain_weight" in setup) and layout != "interior":
            continue
        plans = []
        pad = strain_pad = 0.
        for label in ("matched", "space-coarse"):
            dx, dt = grids[label]
            package = Package(macro, layout, dx)
            nodes, ports, _, drives = drives_and_ports(package, offsets, material)
            basis = power_basis(trace, dt)
            bins = basis.shape[1]
            impulse, diag = periodic_trbdf2_witnesses(package, drives, nodes, bins, dt*1e-3, ports=ports,
                                                      certified_history=zero)
            if zero:
                # Every power coefficient is multiplied by a bit in [0,1].
                l1 = abs(basis).sum(axis=(0,1))
                rounding = (8*basis.size+64)*np.finfo(float).eps
                allowance = diag["node_error_K_per_sample_W"] @ l1
                pad = max(pad, float(allowance.max()+rounding*abs(impulse).max()*l1.sum()))
                if "joint_limit_K" in setup:
                    # Recover the state error in the capacity-weighted norm
                    # from the node bound, then apply its dual norm to the
                    # mechanical projection. Both extrema may move.
                    energy_error = float(np.max(allowance*np.sqrt(package.capacity[nodes])))
                    norms = np.linalg.norm(ports/np.sqrt(package.capacity)[:, None], axis=0).reshape(8, 5)
                    projection = (norms @ abs(maps).T).max()
                    numerical = rounding*abs(impulse).max()*l1.sum()*abs(maps).sum(axis=1).max()
                    strain_pad = max(strain_pad, float(2.e6*(projection*energy_error+numerical)))
                plans.append((label, dt, basis, len(nodes), rfft(impulse, axis=0), impulse))
            else:
                plans.append((label, dt, basis, len(nodes), impulse, irfft(impulse, n=bins, axis=0)))
        heat, stress = {}, {}

        def evaluate(bits):
            nonlocal error
            name = candidate_id((layout, *bits))
            if name in measured:
                return name
            peaks, values = {}, {}
            x = np.r_[1., schedule_vector(bits)]
            for label, dt, basis, observed, spectrum, kernel in plans:
                bins = len(kernel)
                watts, service = schedule(trace, bits, dt)
                if service["migrations_per_period"] > cap or service["minimum_deadline_slack_ms"] < .75:
                    raise ArithmeticError("Affine candidate violates the frozen migration or service budget")
                response = irfft(np.einsum("fsoc,fc->fso", spectrum, rfft(watts, axis=0)), n=bins, axis=0)
                rise = response[:, :, :observed].reshape(-1, observed)
                peaks[label] = float(rise.max())
                fields = response[:, :, observed:].reshape(-1, 8, 5)
                histories = (fields @ maps.T)*1e6
                amplitude = np.ptp(histories, axis=0)
                values[label] = float(amplitude.max())

                def affine(tick, node, mapping=None):
                    frame, phase = divmod(int(tick), 2)
                    if mapping is None:
                        impulse = kernel[:,phase,node]
                    else:
                        start = observed+5*node
                        impulse = np.einsum("fpc,p->fc", kernel[:,phase,start:start+5], maps[mapping])*1e6
                    return np.einsum("abc,bc->a", basis, impulse[(frame-np.arange(bins))%bins])

                # Add separate time witnesses for each die, not just the current hot die.
                for start in (0, observed//2):
                    section = rise[:,start:start+observed//2]
                    ticks = np.argsort(section.max(axis=1))[-8:]
                    if zero and np.array_equal(bits, base):
                        maxima = section.max(axis=1)
                        ticks = np.unique(np.r_[ticks, [a[maxima[a].argmax()] for a in
                                                     np.array_split(np.arange(len(maxima)), n)]])
                    for tick in ticks:
                        node = start+int(section[tick].argmax())
                        key = label, int(tick), node
                        if key not in heat:
                            heat[key] = affine(tick, node)
                        error = max(error, abs(float(heat[key]@x)-rise[tick,node]))
                for corner in range(8):
                    face = int(amplitude[corner].argmax())
                    history = histories[:,corner,face]
                    peak, trough = int(history.argmax()), int(history.argmin())
                    key = label, corner, face, peak, trough
                    if key not in stress:
                        stress[key] = affine(peak, corner, face)-affine(trough, corner, face)
                    error = max(error, abs(float(stress[key]@x)-amplitude[corner,face]))
            if error > 1e-6:
                raise ArithmeticError("Active affine row disagrees with the full TR-BDF2 convolution")
            measured[name] = {"candidate": name, "peak_K": peaks, "strain_ue": values}
            return name

        for plan in (base, 1-base, np.zeros(n, int), np.ones(n, int)):
            evaluate(plan)
        if layout == source:
            for g, peak in measured[setup["control"]]["peak_K"].items():
                if abs(peak-setup["control_peaks_K"][g]) > 1e-6:
                    raise ArithmeticError("Affine coarse grid differs from the frozen peak control")
        if zero:
            bound_setup = setup | {"ceiling_K": setup["ceiling_K"]+margins[0]}
            evidence[layout] = _thermal_bound_search(n, cap, layout, measured, heat, stress, evaluate,
                                                     pad, bound_setup, progress, ordinal, strain_pad)
            del plans, impulse
            continue
        logs = []
        for lane, margin in enumerate((None, *margins)):
            best_dual, status, tested = None, None, 0
            for turn in range(10):
                progress("thermal-affine", ordinal*40+lane*10+turn, 80, unit="rounds")
                costs = np.array(list((heat if margin is None else stress).values()))
                matrix = np.column_stack((costs[:,1:], -np.ones(len(costs))))
                ceiling = -costs[:,0]
                if margin is not None:
                    rows = np.array(list(heat.values()))
                    matrix = np.vstack((matrix, np.column_stack((rows[:,1:], np.zeros(len(rows))))))
                    ceiling = np.r_[ceiling, setup["ceiling_K"]+margin-rows[:,0]]
                result = milp(objective, integrality=integer, bounds=bounds,
                    constraints=(LinearConstraint(move, lo, hi), LinearConstraint(matrix, -np.inf, ceiling)),
                    options={"time_limit": 4., "node_limit": 4096, "mip_rel_gap": 1e-6})
                status = int(result.status)
                dual = getattr(result, "mip_dual_bound", None)
                if dual is not None and math.isfinite(dual):
                    best_dual = max(float(dual), best_dual if best_dual is not None else -math.inf)
                if result.x is None:
                    break
                prior = len(measured)
                evaluate(np.rint(result.x[:n]).astype(int))
                if len(measured) == prior:
                    break
                tested += 1
            logs.append({"margin_K": margin, "status": status, "dual": best_dual, "new": tested})
        evidence[layout] = {"thermal_rows": len(heat), "strain_rows": len(stress), "solves": logs}
        del plans, impulse
    tiers = []
    for margin in margins:
        limit = setup["ceiling_K"]+margin
        if "remaining" in setup:
            choices = [measured[key] for key in evidence["interior"]["survivors"]]
            tiers.append({"margin_K": margin, "eligible": len(choices), "choices": choices})
            continue
        candidates = [r for name,r in measured.items() if name not in setup["excluded"]
                      and max(r["peak_K"].values()) <= limit+1e-7]
        if "gain_weight" in setup:
            def worst(row):
                return max(value-setup["control_grid_strain_ue"][g] for g,value in row["strain_ue"].items())
            candidates = [r for r in candidates if worst(r) < 0 and max(r["peak_K"].values()) <= limit]
            candidates.sort(key=lambda r: (worst(r), max(r["peak_K"].values()), r["candidate"]))
        else:
            candidates.sort(key=lambda r: (max(r["strain_ue"].values()), max(r["peak_K"].values()), r["candidate"]))
        choices = candidates[:1]
        if candidates:
            options = candidates
            if "target_margin_K" in setup:
                # Keep independent alternatives rather than mirrored copies.
                first = choices[0]["candidate"].split(":")[1]
                mirror = "interior:"+first.translate(str.maketrans("AB", "BA"))
                options = [r for r in candidates[1:] if r["candidate"] != mirror]
            if options:
                coolest = min(options, key=lambda r: (max(r["peak_K"].values()), r["candidate"]))
                if coolest not in choices:
                    choices.append(coolest)
        tiers.append({"margin_K": margin, "eligible": len(candidates), "choices": choices})
    return ({"ceiling_K": setup["ceiling_K"]} if zero else {}) | {
            "tiers": tiers, "evidence": evidence, "tested": len(measured), "max_error": float(error),
            "method_cpu_ns": process_time_ns()-started}


def replay_zero_cap_candidates(payload, *, progress, coarse_only=None, identity="witness_lower_K"):
    """Independently replay the frozen shortlist and record each candidate's thermal decision."""
    from cyclelab.core.thermal import periodic_trbdf2

    begin = process_time_ns()
    calibration = payload["zero_cap_calibration"]
    ceiling = calibration["ceiling_K"]
    trace, mesh = payload["trace"], payload["mesh"]
    dx, dt = mesh["dx_mm"], mesh["dt_ms"]
    macro = payload["physics_definition"]["wluf-two-layouts"]
    material = payload["physics_definition"]["wluf-corner"]["material_MPa_poisson_ppm_K"]
    mapping = np.asarray(payload["nominal_ports"]["strain_map_per_port"])
    levels = {"matched": (dx, dt), "space-coarse": (2*dx, dt/2), "space-middle": (dx, dt/2),
              "time-coarse": (dx/2, dt), "space-fine": (dx/2, dt/2), "time-fine": (dx/2, dt/4)}
    if coarse_only is None:
        coarse_only = payload["arm"].startswith("zero-cap-close-")
    cached = calibration.get("cached_grid_values", {})
    grid_values = {name: dict(cached.get(name, {})) for _, name in calibration["shortlist"]}
    stop_grid = {}
    active_grids = [(grid, value) for index, (grid, value) in enumerate(levels.items())
                    if (index < 2 if coarse_only else not cached or index >= 2)]
    for index, (grid, (spacing, step)) in enumerate(active_grids):
        progress(f"trbdf2-{grid}", index, len(active_grids), unit="grids")
        for layout, offsets in macro["pilot_assumptions"]["layouts_chip_origins_mm"].items():
            group = [name for name in grid_values if name.partition(":")[0] == layout and name not in stop_grid]
            if not group:
                continue
            package = Package(macro, layout, spacing)
            nodes, ports, _, drives = drives_and_ports(package, offsets, material)
            powers = []
            for name in group:
                policy = tuple("AB".index(chip) for chip in name.partition(":")[2])
                power, service = schedule(trace, policy, step)
                if service["minimum_deadline_slack_ms"] < .75 or service["migrations_per_period"] > payload["cap"]:
                    raise ArithmeticError("The replay shortlist left its frozen service domain")
                powers.append(power)
            peak, history, diagnostics = periodic_trbdf2(package, drives, nodes, ports, np.stack(powers, axis=2), step*1e-3)
            strain = np.ptp(np.einsum("tpcm,bc->tbpm", history.reshape(len(history), 8, 5, len(group)), mapping), axis=0)
            for i, (name, rise) in enumerate(zip(group, peak, strict=True)):
                closure = diagnostics["closure_K"]
                grid_values[name][grid] = [float(rise), float(strain[..., i].max()*1e6), closure]
                if rise > ceiling+1e-7:
                    stop_grid[name] = grid
        if len(stop_grid) == len(grid_values):
            break
    progress("trbdf2-grids-complete", len(active_grids), len(active_grids), unit="grids")

    candidates = []
    for lower, name in calibration["shortlist"]:
        grids = grid_values[name]
        if name in stop_grid:
            candidates.append({"schedule": name, identity: lower, "grid_values": grids,
                               "status": "measured-grid-over-cap", "stop_grid": stop_grid[name]})
            continue
        if coarse_only:
            candidates.append({"schedule": name, identity: lower, "grid_values": grids, "status": "needs-fine-grid"})
            continue
        fine = grids["time-fine"][0]
        upper = fine+max(abs(row[0]-fine) for row in grids.values())+max(row[2] for row in grids.values())
        strain_gain = min(calibration["control_grid_strain_ue"][grid]-row[1] for grid, row in grids.items())
        candidates.append({"schedule": name, identity: lower, "grid_values": grids, "registered_upper_K": upper,
                           "status": "certified" if upper <= ceiling else "registered-upper-over-cap",
                           "strain_gain_lower_ue": strain_gain})
    return {"ceiling_K": ceiling, "candidates": candidates, "scan_sha256": calibration["scan_sha256"],
            "method_cpu_ns": process_time_ns()-begin}
