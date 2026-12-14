from itertools import product
from time import process_time_ns
import numpy as np
from cyclelab.core.material import R
MODELS = ("steady", "steady-plus-primary")


def _materials(control, fits):
    models = {}
    for model, fit in fits.items():
        final = fit["levels"][-1]
        E, rate, exponent, compliance, tau = final["physical_parameters"]
        if (fit["model"] != model or not fit["converged"] or abs(exponent - 1) > control["linear_exponent_tolerance"]
                or min(E, rate, tau) <= 0 or (compliance > 0) != (model == MODELS[1])):
            raise ValueError(f"The material fit is outside the periodic linear-branch contract: {model}")
        models[model] = {"modulus_MPa": E, "Norton_rate_ref_per_s": rate, "fitted_exponent": exponent,
                         "replay_exponent": 1, "Kelvin_compliance_per_MPa": compliance, "Kelvin_tau_s": tau,
                         "fit_steps_per_half_cycle": final["steps"]}
    if set(models) != set(MODELS):
        raise ValueError("The two verified material fits are required")
    return models


def _step_coefficients(temperature, material, condition, reference_K, stress_ref_MPa, length_s, substeps):
    # Midpoint temperatures on the piecewise-linear interpolation of the frozen thermal replay.
    frac = (np.arange(substeps) + 0.5) / substeps
    rise = np.roll(temperature, -1, axis=0) - temperature
    kelvin = (temperature[:, None, :] + rise[:, None, :] * frac[None, :, None]).reshape(-1, temperature.shape[-1])
    activation = (1 / reference_K - 1 / kelvin) / R
    E = material["modulus_MPa"]
    h = length_s / (2 * len(kelvin))
    a = E * material["Norton_rate_ref_per_s"] / stress_ref_MPa
    a = a * np.exp(condition["Norton_activation_J_mol"] * activation)
    J = material["Kelvin_compliance_per_MPa"]
    q = np.exp(condition["Kelvin_activation_J_mol"] * activation) / material["Kelvin_tau_s"]
    b = E * J * q
    # State is [stress / E, Kelvin strain]. Factor the two-state implicit midpoint update.
    den = 1 + h * (a + b + q) + h * h * a * q
    c = h / den
    p00 = 1 - 2 * c * (a + b + h * a * q)
    p01 = 2 * c * q
    p10 = 2 * c * b
    p11 = 1 - 2 * c * q * (1 + h * a)
    return p00, p01, p10, p11, a, q


def _periodic(strain, temperature, material, condition, reference_K, stress_ref_MPa, period_s, substeps):
    p00, p01, p10, p11, a, q = _step_coefficients(
        temperature, material, condition, reference_K, stress_ref_MPa, period_s, substeps)
    increments = (np.roll(strain, -1, axis=0) - strain) / substeps
    E, J = material["modulus_MPa"], material["Kelvin_compliance_per_MPa"]
    dt = period_s / len(a)
    zeros = np.zeros(increments.shape[1:])
    one, zero = np.ones(strain.shape[-1]), np.zeros(strain.shape[-1])

    # Compose the full-cycle affine map before solving its fixed point. The offset depends on
    # the boundary strain. The linear part is common to all boundary models at a corner.
    u, v, w, z = one, zero, zero, one
    x, y = zeros, zeros
    for i, (s, t, f, g) in enumerate(zip(p00, p01, p10, p11, strict=True)):
        de = increments[i // substeps] / 2
        x, y = s * x + t * y + (1 + s) * de, f * x + g * y + f * de
        u, v, w, z = s * u + t * w, s * v + t * z, f * u + g * w, f * v + g * z
    determinant = (1 - u) * (1 - z) - v * w
    if np.any(determinant <= 0):
        raise ArithmeticError("The periodic internal-state fixed point is singular")
    init_x = ((1 - z) * x + v * y) / determinant
    init_y = (w * x + (1 - u) * y) / determinant

    x, y = init_x, init_y
    norton, kelvin, external = zeros.copy(), zeros.copy(), zeros.copy()
    peak = abs(x)
    for i, (s, t, f, g) in enumerate(zip(p00, p01, p10, p11, strict=True)):
        de = increments[i // substeps]
        nx = s * x + t * y + (1 + s) * de / 2
        ny = f * x + g * y + f * de / 2
        mx, my = (x + nx) / 2, (y + ny) / 2
        norton += E * a[i] * mx**2 * dt
        if J:
            kelvin += J * q[i] * (E * mx - my / J)**2 * dt
        external += E * mx * de
        peak = np.maximum(peak, abs(nx))
        x, y = nx, ny
    work = norton + kelvin
    closure = np.maximum(abs(x - init_x), abs(y - init_y))
    closure /= np.maximum(np.ptp(strain, axis=0), 1e-16)
    return {"power": work * 1e6 / period_s, "norton_power": norton * 1e6 / period_s,
            "kelvin_power": kelvin * 1e6 / period_s, "peak_MPa": peak * E,
            "state_closure": float(np.max(closure)),
            "work_closure": float(np.max(abs(external - work) / np.maximum(work, 1e-26)))}


def _temperature_phase(temperature, shift_cycles):
    offset = shift_cycles * len(temperature)
    i = int(np.floor(offset))
    frac = offset - i
    return (1 - frac) * np.roll(temperature, i, axis=0) + frac * np.roll(temperature, i + 1, axis=0)


def _refine(strain, temperature, material, condition, control, period_s):
    limits = control["tolerances"]
    start, stop = condition["coarse_substeps"], condition["maximum_substeps"]
    temperature = _temperature_phase(temperature, condition["temperature_delay_cycles"])

    def evaluate(substeps):
        return _periodic(strain, temperature, material, condition, control["calibration_reference_K"],
                         control["Norton_reference_stress_MPa"], period_s, substeps)

    substeps = start
    prior = evaluate(substeps)
    while substeps < stop:
        substeps *= 2
        final = evaluate(substeps)
        movement = abs(final["power"] - prior["power"])
        scale = np.maximum(final["power"], limits["absolute_power_W_m3"] / limits["relative_refinement"])
        relative = float(np.max(movement / scale))
        if relative <= limits["relative_refinement"]:
            break
        prior = final
    closure = final["state_closure"]
    balance = final["work_closure"]
    if closure > limits["state_closure_relative"] or balance > limits["work_balance_relative"]:
        raise ArithmeticError(f"Periodic state or work balance failed for {condition['id']}: {closure}, {balance}")
    error = limits["refinement_error_multiplier"] * movement + limits["absolute_power_W_m3"]
    return final, error, {"maximum_substeps": substeps, "maximum_relative_refinement": relative,
                          "state_closure_relative": closure, "work_balance_relative": balance,
                          "resolution_gate_passed": relative <= limits["relative_refinement"]}


def replay_port_work(port_history, maps, control, fits, period_s):
    """Replay the uniform end-of-step port histories without changing their phase."""
    ports = np.asarray(port_history).reshape(-1, 8, 5)
    temperature = ports[:, :, 1]+control["sink_K"]
    strain = np.einsum("tpc,bc->tbp", ports, np.asarray(maps))
    if not np.isfinite(strain).all() or not np.isfinite(temperature).all() or temperature.min() <= 0:
        raise ValueError("Invalid paired periodic strain and absolute temperature")
    materials = _materials(control, fits)
    conditions = [row for row in control["conditions"] if row["period_kind"] == "service"
                  and row["temperature_delay_cycles"] == 0.0]
    responses = {}
    for condition in conditions:
        output, error, numerical = _refine(strain, temperature, materials[condition["model"]], condition, control, period_s)
        power = output["power"]
        responses[condition["id"]] = {"cycle_work_J_m3": float(power.max()*period_s),
                                      "cycle_work_interval_J_m3": [float(np.maximum(power-error, 0).max()*period_s),
                                                                  float((power+error).max()*period_s)],
                                      "peak_abs_stress_MPa": float(output["peak_MPa"].max()),
                                      "numerical": numerical}
    if not responses or not all(row["numerical"]["resolution_gate_passed"] for row in responses.values()):
        raise ArithmeticError("The port-history replay did not pass periodic material refinement")
    return {"conditions": responses, "port_temperature_K": [float(temperature.min()), float(temperature.max())],
            "period_s": period_s, "samples_per_period": len(temperature)}


def _norton_cycle(mid, increment, amplitude, rate, exponent):
    """All implicit midpoints of a periodic power law, batched over restraints.

    p is creep strain in units of the strain range. Each Newton update is
    a cyclic scalar recurrence. Center the scan on its periodic initial
    value so that even a very small inelastic increment remains observable.
    """
    if np.any(amplitude<=0):
        raise ArithmeticError("A zero-range channel must be handled as a zero solution")
    factor = amplitude[:,None]**(exponent-1.) * rate[None,:]
    p = np.zeros_like(mid)
    for iteration in range(1,33):
        stress = mid - .5*(p+np.roll(p,-1,axis=1))
        slope = exponent*factor*abs(stress)**(exponent-1.)
        c = slope/(1.+.5*slope)
        product = np.cumprod(1.-c,axis=1)
        if product.min()<=1e-240 or not np.isfinite(product).all():
            raise ArithmeticError("Cyclic midpoint scan outside its conditioning range")
        # Divide the periodic equation by the product over the cycle.
        # The sum of positive weights avoids 1 minus a near-unit product.
        weights = c/product
        drive = mid-(1.-1./exponent)*stress
        initial = (drive*weights).sum(axis=1)/weights.sum(axis=1)
        shift = np.cumsum((drive-initial[:,None])*weights,axis=1)*product
        previous = np.roll(shift,1,axis=1)
        previous[:,0] = 0.
        updated = previous+initial[:,None]
        step = np.max(abs(updated-p))
        p = updated
        if step<=2e-13:
            break
    else:
        raise ArithmeticError("Cyclic Norton constitutive solve failed to converge")
    # Compare the integrated flux with every boundary state, including
    # closure. The reversible elastic contribution to external work is
    # zero on the ring, so subtract it before summing the small remainder.
    offset = .5*(previous+shift)
    stress = (mid-initial[:,None])-offset
    flux = factor*stress*abs(stress)**(exponent-1.)
    path = np.cumsum(flux,axis=1)
    closure = float(max(abs(path[:,-1]).max(),abs(path-shift).max()))
    internal = (flux*stress).sum(axis=1)
    external = -(offset*increment).sum(axis=1)
    balance = float(np.max(abs(external-internal)/np.maximum(internal,1e-26)))
    peak = abs(mid-.5*increment-p).max(axis=1)*amplitude
    return internal*amplitude**2,peak,closure,balance,iteration,initial


def _sequential_work(initial,increment,rate,exponent):
    """Independent step-by-step midpoint solution on the controlling channel."""
    from math import fsum, sqrt
    x = initial
    dissipation = []
    for inc,k in zip(increment,rate,strict=True):
        target = x+.5*inc
        if exponent==2:
            m = 2.*target/(1.+sqrt(1.+2.*k*abs(target)))
        else:
            m = target
            for _ in range(12):
                b = .5*k*abs(m)**(exponent-1.)
                change = (m*(1.+b)-target)/(1.+exponent*b)
                m -= change
                if abs(change)<1e-15:
                    break
            else:
                raise ArithmeticError("Sequential midpoint root failed")
        flux = k*m*abs(m)**(exponent-1.)
        dissipation.append(m*flux)
        x += inc-flux
    return fsum(dissipation),abs(x-initial)


def replay_solid_work(strain_ue,joint_rise_K,sink_K,control,fits,period_s):
    """Use each solid corner's own global opening and simultaneous gap-midplane temperature."""
    strain=np.asarray(strain_ue,dtype=float)*1e-6
    temperature=np.asarray(joint_rise_K,dtype=float)+sink_K
    if (strain.shape!=(2561,8) or strain.shape!=temperature.shape or float(sink_K)!=control["sink_K"]
            or np.max(np.abs(strain[0]-strain[-1]))>1e-11 or np.max(np.abs(temperature[0]-temperature[-1]))>1e-8):
        raise ValueError("The solid solution is not periodic on the frozen time grid")
    # Both states are end-of-step quantities. Retain each phase exactly once.
    strain,temperature=strain[1:,None,:],temperature[1:]
    power=replay_norton_powers(None,None,control,fits,period_s,solid=(strain,temperature))
    materials=_materials(control,fits)
    linear={}
    for c in control["conditions"]:
        if c["period_kind"]!="service" or c["temperature_delay_cycles"]:
            continue
        if (c["coarse_substeps"],c["maximum_substeps"])!=(4,8):
            raise ValueError("Changed the paired integration rule")
        y,error,num=_refine(strain,temperature,materials[c["model"]],c,control,period_s)
        work=y["power"]*period_s
        low=np.maximum(0.,work-error*period_s)
        high=work+error*period_s
        linear[c["id"]]=dict(work=float(work.max()),interval=[float(low.max()),float(high.max())],
                             peak_MPa=float(y["peak_MPa"].max()),corner=int(work.argmax()),numerical=num)
    return dict(linear=linear,power=power)


def replay_norton_powers(port_history,maps,control,fits,period_s,*,solid=None):
    """Re-use fixed nominees. Vary only the exponent of the pure Norton law."""
    started = process_time_ns()
    steady = _materials(control,fits)["steady"]
    E,ref = steady["modulus_MPa"],control["Norton_reference_stress_MPa"]
    if solid is None:
        ports = np.asarray(port_history,dtype=np.float64).reshape(-1,8,5)
        temperature = ports[:,:,1]+control["sink_K"]
        strain = np.einsum("tpc,bc->tbp",ports,np.asarray(maps))
        valid=strain.shape==(2560,25,8) and period_s==.64
    else:
        strain,temperature=solid
        valid=strain.shape==(2560,1,8) and temperature.shape==(2560,8) and period_s in (.16,.64)
    if (not valid or ref!=30 or not np.isfinite(temperature).all() or
            not np.isfinite(strain).all() or not np.all(temperature>0)):
        raise ValueError("Invalid nonlinear time-fine fields or normalization")
    limits = control["tolerances"]
    baseline = control["calibration_reference_K"]
    rate0 = E*steady["Norton_rate_ref_per_s"]/ref
    states = {}
    for depth in (4,8):
        f = (np.arange(depth)+.5)/depth
        dt = period_s/(depth*len(strain))
        for corner in range(8):
            temp = temperature[:,corner]
            t = (temp[:,None]+(np.roll(temp,-1)-temp)[:,None]*f).ravel()
            beta = (1./baseline-1./t)/R
            history = strain[:,:,corner].T
            ranges = np.ptp(history,axis=1)
            active = ranges>0.
            if not active.any():
                continue
            amplitude = E/ref*ranges[active]
            e = history[active]
            scaled = (e-.5*(e.min(axis=1)+e.max(axis=1))[:,None])/ranges[active,None]
            de = np.roll(scaled,-1,axis=1)-scaled
            mid = (scaled[:,:,None]+de[:,:,None]*f).reshape(len(e),-1)
            delta = np.repeat(de/depth,depth,axis=1)
            for q in (0,50,90):
                rate = dt*rate0*np.exp((q*1000)*beta)
                for n in (1.,2.,3.53):
                    internal,peak,closure,balance,it,p0 = _norton_cycle(mid,delta,amplitude,rate,n)
                    tag = f"n{n:g}-Q{q}"
                    item = states.setdefault((depth,tag),dict(work=np.zeros(strain.shape[1:]),peak=0.,closure=0.,
                                                balance=0.,iterations=0,sequential=0.,end=0.))
                    item["work"][active,corner] = internal*(1e6*ref**2/E)
                    item["peak"] = max(item["peak"],float(peak.max()*ref))
                    item["closure"] = max(item["closure"],closure)
                    item["balance"] = max(item["balance"],balance)
                    item["iterations"] = max(item["iterations"],it)
                    if depth==8 and n>1:
                        j = int(internal.argmax())
                        x0 = float((scaled[j,0]-p0[j])*amplitude[j])
                        val,err = _sequential_work(x0,(delta[j]*amplitude[j]).tolist(),rate.tolist(),n)
                        item["sequential"] = max(item["sequential"],float(abs(val/internal[j]-1)))
                        item["end"] = max(item["end"],float(err/amplitude[j]))
    out = {}
    for n in (1.,2.,3.53):
        for q in (0,50,90):
            tag = f"n{n:g}-Q{q}"
            a,b = (states[d,tag] for d in (4,8))
            work = b["work"]
            move = abs(work-a["work"])
            floor = period_s*limits["absolute_power_W_m3"]
            error = limits["refinement_error_multiplier"]*move+floor
            change = float((move/np.maximum(work,floor/limits["relative_refinement"])).max())
            out[tag] = dict(work=float(work.max()),interval=[float(np.maximum(0.,work-error).max()),
                                                            float((work+error).max())],
                            peak_MPa=b["peak"],change=change,closure=max(a["closure"],b["closure"]),
                            balance=max(a["balance"],b["balance"]),iterations=max(a["iterations"],b["iterations"]),
                            serial_error=b["sequential"],serial_closure=b["end"])
    return dict(responses=out,absolute_K=[float(temperature.min()),float(temperature.max())],
                shape=list(strain.shape),period_s=period_s,substeps=[4,8],cpu_ns=process_time_ns()-started)


def replay_parameter_work(port_history,maps,model,period_s,progress):
    """Frozen linear nominees. Integrate only responses altered by a one-at-a-time change."""
    control=model["control"]
    ports=np.asarray(port_history).reshape(-1,8,5)
    strain=np.einsum("tpc,bc->tbp",ports,np.asarray(maps))
    temperature=ports[:,:,1]+control["sink_K"]
    if strain.shape!=(2560,25,8) or period_s!=.64 or temperature.min()<=0:
        raise ValueError("Changed fine replay grid")
    conditions=[c for c in control["conditions"] if c["period_kind"]=="service" and not c["temperature_delay_cycles"]]
    mats=_materials(control,model["fits"])
    fields=("modulus_MPa","Norton_rate_ref_per_s","Kelvin_compliance_per_MPa","Kelvin_tau_s")
    responses={}
    total=49
    done=0
    closure=balance=0.
    for key in ("E","rate","J","tau","Q"):
        for scale in ((30,120) if key=="Q" else (75,125)):
            row=responses[key+str(scale)]={}
            for cond in conditions:
                change=cond
                original=mats[cond["model"]]
                if key=="Q":
                    prev=50000 if scale==30 else 90000
                    changes={k:scale*1000 for k in ("Norton_activation_J_mol","Kelvin_activation_J_mol")
                             if cond[k]==prev}
                    if not changes:
                        continue
                    change=cond|changes
                    mat=original
                else:
                    field=fields[("E","rate","J","tau").index(key)]
                    if key in ("J","tau") and original["Kelvin_compliance_per_MPa"]==0.:
                        continue
                    mat=original|{field:original[field]*scale/100.}
                progress("linear-sensitivity",done,total,unit="conditions")
                out,err,checks=_refine(strain,temperature,mat,change,control,period_s)
                if change["coarse_substeps"]!=4 or checks["maximum_substeps"]!=8:
                    raise ValueError("Changed material refinement")
                w=out["power"]
                row[cond["id"]]=[float(np.maximum(w-err,0.).max()*period_s),float((w+err).max()*period_s),
                                 checks["maximum_relative_refinement"]]
                closure=max(closure,checks["state_closure_relative"])
                balance=max(balance,checks["work_balance_relative"])
                done+=1
    if done!=total:
        raise ValueError("Different one-at-a-time count")
    progress("linear-sensitivity",done,total,unit="conditions")
    return dict(changed=responses,closure=closure,balance=balance,depth=[4,8],sample_count=len(ports))


def replay_sample_work(port_history, maps, control, fits, period_s, *, include_proxy=False):
    """Integrate one time-fine schedule under seven linear and three power-law conditions."""
    started = process_time_ns()
    ports = np.asarray(port_history, dtype=np.float64).reshape(-1, 8, 5)
    temperature = ports[:, :, 1] + control["sink_K"]
    strain = np.einsum("tpc,bc->tbp", ports, np.asarray(maps))
    ref = control["Norton_reference_stress_MPa"]
    reference = control["calibration_reference_K"]
    limits = control["tolerances"]
    materials = _materials(control, fits)
    conditions = [c for c in control["conditions"] if c["period_kind"] == "service"
                  and c["temperature_delay_cycles"] == 0.]
    if (strain.shape != (2560, 25, 8) or period_s != .64 or ref != 30 or reference != 298.15
            or not np.isfinite(strain).all() or not np.isfinite(temperature).all() or temperature.min() <= 0
            or len(conditions) != 7 or len({c["id"] for c in conditions}) != 7):
        raise ValueError("Invalid time-fine material sample or condition set")
    # Each condition shares the corner temperatures across all 25 maps.
    # The extrema of refinement errors need all maps, even for a triangular hull.
    material = {k: np.array([materials[c["model"]][k] for c in conditions])[:, None, None]
                for k in ("modulus_MPa", "Norton_rate_ref_per_s", "Kelvin_compliance_per_MPa", "Kelvin_tau_s")}
    activation = {k: np.array([c[k] for c in conditions])[:, None, None]
                  for k in ("Norton_activation_J_mol", "Kelvin_activation_J_mol")}
    E, J = material["modulus_MPa"], material["Kelvin_compliance_per_MPa"]
    divisor = np.where(J > 0., J, 1.)
    rise = np.roll(strain, -1, axis=0) - strain
    spans = np.ptp(strain, axis=0)
    cycle = np.concatenate((temperature, temperature[:1]))

    def linear(depth):
        dt = period_s / (depth * len(strain))
        increments = rise / depth

        def steps():
            # Keep the forward neighbour from the real cycle at each block edge.
            # Drop the extra interval formed by _step_coefficients' local roll.
            for start in range(0, len(strain), 256):
                block = cycle[start:start + 257]
                coeff = _step_coefficients(block, material, activation, reference, ref,
                                           dt * (len(block) * depth), depth)
                size = (len(block) - 1) * depth
                arrays = (np.ascontiguousarray(v[:, :size].transpose(1, 0, 2))[:, :, None, :]
                          for v in coeff)
                for i, values in enumerate(zip(*arrays, strict=True)):
                    yield increments[start + i // depth], values

        # Same update order as _periodic. Compose the two-state map once
        # per condition/corner. Its offsets carry the full set of restraints.
        u, v, w, z = 1., 0., 0., 1.
        x = y = 0.
        for delta, (s, t, f, g, _, _) in steps():
            de = delta / 2
            x, y = s * x + t * y + (1 + s) * de, f * x + g * y + f * de
            u, v, w, z = s * u + t * w, s * v + t * z, f * u + g * w, f * v + g * z
        determinant = (1 - u) * (1 - z) - v * w
        if np.any(determinant <= 0):
            raise ArithmeticError("Singular linear sample cycle")
        x0 = ((1 - z) * x + v * y) / determinant
        y0 = (w * x + (1 - u) * y) / determinant
        x, y = x0, y0
        norton, kelvin, external = (np.zeros_like(x) for _ in range(3))
        peak = abs(x)
        for de, (s, t, f, g, a, q) in steps():
            nx = s * x + t * y + (1 + s) * de / 2
            ny = f * x + g * y + f * de / 2
            mx, my = (x + nx) / 2, (y + ny) / 2
            norton += E * a * mx**2 * dt
            kelvin += J * q * (E * mx - my / divisor)**2 * dt
            external += E * mx * de
            peak = np.maximum(peak, abs(nx))
            x, y = nx, ny
        work = norton + kelvin
        closure = np.maximum(abs(x - x0), abs(y - y0)) / np.maximum(spans, 1e-16)
        balance = abs(external - work) / np.maximum(work, 1e-26)
        return work * 1e6 / period_s, peak * E, closure, balance

    responses = {}

    def record(name, coarse, fine, peak, closure, balance, unit):
        # Linear values use original W/m^3 arithmetic. The power-law solver
        # accumulates J/m^3 directly. Bound each channel before maximization.
        move = abs(fine - coarse)
        floor = limits["absolute_power_W_m3"] * (period_s / unit)
        error = limits["refinement_error_multiplier"] * move + floor
        change = np.max(move / np.maximum(fine, floor / limits["relative_refinement"]))
        low, high = np.maximum(fine - error, 0.).max(), (fine + error).max()
        if (not np.isfinite([low, high, peak, change, closure, balance]).all()
                or closure > limits["state_closure_relative"] or balance > limits["work_balance_relative"]):
            raise ArithmeticError(f"Invalid sample integration for {name}: {closure}, {balance}")
        responses[name] = dict(work=float(fine.max() * unit), interval=[float(low * unit), float(high * unit)],
                               peak_MPa=float(peak), change=float(change), closure=float(closure), balance=float(balance))

    coarse = linear(4)[0]
    fine, peak, closure, balance = linear(8)
    for i, condition in enumerate(conditions):
        record(condition["id"], coarse[i], fine[i], peak[i].max(), closure[i].max(), balance[i].max(), period_s)

    # Reuse the E2 cyclic Newton solve, only for the requested exponent.
    steady = materials["steady"]
    modulus = steady["modulus_MPa"]
    rate0 = modulus * steady["Norton_rate_ref_per_s"] / ref
    work = np.zeros((2, 3, 25, 8))
    peaks, closures, balances = np.zeros((3, 3))
    for level, depth in enumerate((4, 8)):
        fraction = (np.arange(depth) + .5) / depth
        dt = period_s / (depth * len(strain))
        for corner in range(8):
            active = spans[:, corner] > 0.
            if not active.any():
                continue
            temp = temperature[:, corner]
            t = (temp[:, None] + (np.roll(temp, -1) - temp)[:, None] * fraction).ravel()
            beta = (1. / reference - 1. / t) / R
            e = strain[:, active, corner].T
            span = spans[active, corner]
            amplitude = modulus / ref * span
            scaled = (e - .5 * (e.min(axis=1) + e.max(axis=1))[:, None]) / span[:, None]
            de = np.roll(scaled, -1, axis=1) - scaled
            mid = (scaled[:, :, None] + de[:, :, None] * fraction).reshape(len(e), -1)
            delta = np.repeat(de / depth, depth, axis=1)
            for i, q in enumerate((0, 50, 90)):
                rate = dt * rate0 * np.exp((q * 1000) * beta)
                internal, stress, state, residual, _, initial = _norton_cycle(mid, delta, amplitude, rate, 3.53)
                work[level, i, active, corner] = internal * (1e6 * ref**2 / modulus)
                closures[i] = max(state, closures[i])
                balances[i] = max(residual, balances[i])
                if depth == 8:
                    peaks[i] = max(stress.max() * ref, peaks[i])
                    j = int(internal.argmax())
                    x0 = float((scaled[j, 0] - initial[j]) * amplitude[j])
                    check, end = _sequential_work(x0, (delta[j] * amplitude[j]).tolist(), rate.tolist(), 3.53)
                    if not (abs(check / internal[j] - 1.) <= limits["work_balance_relative"]
                            and end / amplitude[j] <= limits["state_closure_relative"]):
                        raise ArithmeticError("Sequential Norton sample check failed")
    for i, q in enumerate((0, 50, 90)):
        record(f"n3.53-Q{q}", work[0, i], work[1, i], peaks[i], closures[i], balances[i], 1.)
    extra = {}
    if include_proxy:
        # Same midpoint rule as the linear screen, independently evaluated on time-fine ports.
        # A single step per temporal interval is used for nomination. The decision uses 4 -> 8.
        scores = []
        for q in (0, 50000, 90000):
            cond, = (c for c in conditions if c["model"] == "steady" and c["Norton_activation_J_mol"] == q)
            trial = _periodic(strain, temperature, steady, cond, reference, ref, period_s, 1)
            scores.append(float(trial["power"].max() * period_s))
        extra["midpoint"] = scores
    return dict(responses=responses, absolute_K=[float(temperature.min()), float(temperature.max())],
                shape=list(strain.shape), period_s=period_s, substeps=[4, 8], cpu_ns=process_time_ns() - started, **extra)
