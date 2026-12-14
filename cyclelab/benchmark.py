LAYOUTS = ('interior', 'edge')


def _matrix_seed(case_lock, seed):
    from hashlib import sha256

    return int.from_bytes(sha256(f"{case_lock}:{seed}".encode()).digest()[:4], "big") % (2**31-1) + 1


def _matrix_start(n, solver_seed):
    from random import Random

    rng = Random(solver_seed)
    first = rng.randrange(n)
    length = rng.randrange(1, n)
    chip = rng.choice("AB")
    other = "B" if chip == "A" else "A"
    bits = "".join(other if (index-first) % n < length else chip for index in range(n))
    return rng.choice(LAYOUTS)+":"+bits


def _tvlsi_thermal_profile(payload, *, power_scale=None):
    trace, mesh = dict(payload["trace"]), dict(payload["mesh"])
    stretch, default_scale = (4, 18/3.5) if payload["arm"] == "scaled-cap" else (1, 1)
    if power_scale is None:
        power_scale = payload.get("thermal_power_scale", default_scale)
    for key in ("period_ms", "setup_slot_ms"):
        trace[key] *= stretch
    for key in ("releases_ms", "deadlines_ms", "compute_ms"):
        value = trace[key]
        trace[key] = [entry*stretch for entry in value] if isinstance(value, list) else value*stretch
    for key in ("compute_extra_W", "idle_W_per_chip"):
        trace[key] *= power_scale
    if "task_compute_extra_W" in trace:
        trace["task_compute_extra_W"] = [value*power_scale for value in trace["task_compute_extra_W"]]
    if "fixed_heat" in trace:
        fixed = trace["fixed_heat"]
        trace["fixed_heat"] = {**fixed, "delay_ms": fixed["delay_ms"]*stretch, "extra_W": fixed["extra_W"]*power_scale,
                               "windows_ms": [[lo*stretch, hi*stretch] for lo, hi in fixed["windows_ms"]]}
    mesh["dt_ms"] *= stretch
    return payload | {"trace": trace, "mesh": mesh, "power_scale": power_scale, "physical_start": payload["start"]}


def _work_grid_trial(profile, plan, progress):
    """Use all stages for range and only complete time steps for periodic material work."""
    import numpy as np
    from cyclelab.core.dissipation import replay_port_work
    from cyclelab.core.mechanics import drives_and_ports
    from cyclelab.core.thermal import Package, periodic_trbdf2
    from cyclelab.opt.contract import schedule

    layout, bits = plan["candidate"].split(":")
    macro = profile["physics_definition"]["wluf-two-layouts"]
    offsets = macro["pilot_assumptions"]["layouts_chip_origins_mm"][layout]
    material = profile["physics_definition"]["wluf-corner"]["material_MPa_poisson_ppm_K"]
    maps = np.asarray(profile["nominal_ports"]["strain_map_per_port"])
    model = profile["material_replay"]
    trace = profile["trace"]
    values = {}
    grids = (("time-fine",) if plan["phase"] in ("refine","power","sample","constants") else
             ("matched", "space-coarse", "space-middle", "time-coarse", "space-fine", "time-fine"))
    for i,g in enumerate(grids):
        progress("grid-"+g,i,len(grids),unit="grids")
        dx,step = plan["grids"][g]
        package = Package(macro,layout,dx)
        nodes, ports, _, drives = drives_and_ports(package,offsets,material)
        power,service = schedule(trace,tuple("AB".index(chip) for chip in bits),step)
        if service["minimum_deadline_slack_ms"] < .75 or service["migrations_per_period"] > profile["cap"]:
            raise ArithmeticError("Work replay violates service")
        peaks, hist, diag = periodic_trbdf2(package,drives,nodes,ports,power[:,:,None],step*.001)
        eps = np.einsum("tpc,bc->tbp",hist[:,:,0].reshape(-1,8,5),maps)
        values[g] = [float(peaks[0]),float(np.ptp(eps,axis=0).max()*1e6),diag["closure_K"]]
        if g == "time-fine":
            if plan["phase"]=="constants":
                from cyclelab.core.dissipation import replay_parameter_work
                work=replay_parameter_work(hist[1::2,:,0],maps,model,trace["period_ms"]*.001,progress)
            elif plan["phase"] in ("sample","single-rate"):
                from cyclelab.core.dissipation import replay_sample_work
                work = replay_sample_work(hist[1::2,:,0],maps,model["control"],model["fits"],trace["period_ms"]*.001)
            elif plan["phase"]=="power":
                from cyclelab.core.dissipation import replay_norton_powers
                progress("periodic-norton",i,len(grids),unit="grids")
                work = replay_norton_powers(hist[1::2,:,0],maps,model["control"],model["fits"],trace["period_ms"]*.001)
            else:
                work = replay_port_work(hist[1::2,:,0],maps,model["control"],model["fits"],trace["period_ms"]*.001)
    progress("grid-time-fine",len(grids),len(grids),unit="grids")
    return dict(candidate=plan["candidate"], samples=values, cycle_work=work)


def _sensitivity_archive(payload, progress):
    """Re-evaluate a fixed union of low-budget fronts, changing one assumption at a time."""
    from cyclelab.opt.search import PhysicalOracle,prepare_kernel

    trace=payload["trace"]
    local=payload["physics_definition"]["wluf-corner"]
    macro=payload["physics_definition"]["wluf-two-layouts"]
    mech=payload["nominal_ports"]
    plan=payload["work_plan"]
    tags=plan["tags"]
    assignments=[(t.split(":")[0],*map("AB".index,t.split(":")[1])) for t in tags]
    layouts=sorted({d[0] for d in assignments})
    if (payload["mesh"]!={"dx_mm":.425,"dt_ms":.25} or trace["period_ms"]!=160 or
          trace["setup_energy_mJ"]!=.03 or trace["compute_extra_W"]!=3.5 or len(trace["compute_ms"])!=48 or
          macro["pilot_assumptions"]["effective_post_area_fraction"]!=.068 or
          macro["section"]["corner_inset_mm"]!=.54 or len(mech["boundaries"])!=25):
        raise ValueError("Sensitivity origin changed")
    samples={}
    def score(key, kernels, tr, mechanics):
        oracle=PhysicalOracle([k|dict(trace=tr) for k in kernels],mechanics,payload["cap"])
        samples[key]=[oracle(d) for d in assignments]
    for i,(label,area,dist) in enumerate((("nominal",.068,.54),("fill51",.051,.54),("fill85",.085,.54),
                                           ("inset42",.068,.42),("inset66",.068,.66))):
        progress("layout-conditions",i,5,unit="profiles")
        geometry=macro|dict(pilot_assumptions=macro["pilot_assumptions"]|dict(effective_post_area_fraction=area),
                            section=macro["section"]|dict(corner_inset_mm=dist))
        kernels=[prepare_kernel(local,geometry,trace,payload["mesh"],name) for name in layouts]
        score(label,kernels,trace,mech)
        if label!="nominal":
            continue
        if max(abs(a-b) for a,b in zip(samples[label],plan["score"],strict=True))>1.e-6:
            raise ArithmeticError("The baseline profile changed")
        for key,r in (("free",0.),("partial",.7)):
            rows=[m for m,(x,_) in zip(mech["strain_map_per_port"],mech["boundaries"],strict=True) if x<=r]
            if len(rows)!=(1 if not r else 17):
                raise ValueError("Unrecognized restraint family")
            score(key,kernels,trace,dict(strain_map_per_port=rows))
        duration=trace["compute_ms"]
        for start in (0,1):
            relative=[(.8,1.2)[(j+start)%2] for j in range(48)]
            energy=trace["compute_extra_W"]*sum(duration)
            scale=energy/sum(x*t for x,t in zip(relative,duration,strict=True))
            power=[f*scale for f in relative]
            if abs(energy-sum(x*t for x,t in zip(power,duration,strict=True)))>1e-8:
                raise ArithmeticError("A change of task powers altered the compute energy")
            score("alternating"+str(start),kernels,trace|dict(task_compute_extra_W=power),mech)
        for factor in (10,100):
            score("pulse"+str(factor),kernels,trace|dict(setup_energy_mJ=trace["setup_energy_mJ"]*factor),mech)
    progress("layout-conditions",5,5,unit="profiles")
    return dict(scores=samples)
