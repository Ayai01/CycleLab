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


def _independent_peak_search(payload, progress):
    """A separate Pareto local search. No strain values, reference limits or old schedules enter the move loop."""
    from hashlib import sha256
    from time import process_time_ns
    import numpy as np
    from scipy.fft import irfft, rfft
    from analysis import encode
    from cyclelab.core.thermal import Package, periodic_impulses
    from cyclelab.core.mechanics import drives_and_ports
    from cyclelab.opt.implicit import _initial_node, _switch_count
    from cyclelab.opt.contract import candidate_id, schedule
    from cyclelab.opt.streamed import _design
    from cyclelab.opt.ring_search import _expand_pls, switch_hv

    before=process_time_ns()
    trace,grid=payload["trace"],payload["mesh"]
    n,cap=payload["task_count"],payload["cap"]
    dt=grid["dt_ms"]
    bins=round(trace["period_ms"]/dt)
    macro=payload["physics_definition"]["wluf-two-layouts"]
    cfg=macro["pilot_assumptions"]
    mat=payload["physics_definition"]["wluf-corner"]["material_MPa_poisson_ppm_K"]
    sink=cfg["bottom_sink_K"]
    if (grid!={"dx_mm":.425,"dt_ms":.25} or bins!=640 or trace["period_ms"]!=160
            or len(trace["compute_ms"])!=n or trace["setup_energy_mJ"]!=.03 or trace["compute_extra_W"]!=3.5):
        raise ValueError("Wrong nominal thermal profile")
    response,hot={},{}
    for i,layout in enumerate(LAYOUTS):
        progress("peak-spectrum",i,2,unit="layouts")
        package=Package(macro,layout,grid["dx_mm"])
        obs,ports,_,drives=drives_and_ports(package,cfg["layouts_chip_origins_mm"][layout],mat)
        h,_=periodic_impulses(package,drives,obs,ports,bins,dt*1.e-3,check_phase=True)
        if h.shape!=(bins//2+1,len(obs)+40,2) or len(obs)==0:
            raise ValueError("Both die footprints and all mechanical ports are required")
        response[layout]=h
        hot[layout]=np.ascontiguousarray(h[:,:len(obs),:].transpose(2,1,0))
    def inputs(design):
        power,service=schedule(trace,design[1:],dt)
        if service["migrations_per_period"]>cap or service["minimum_deadline_slack_ms"]!=.75:
            raise ValueError("Invalid thermal schedule")
        return rfft(power,axis=0)
    def peak(design):
        f=inputs(design)
        a,b=hot[design[0]]
        return sink+float(irfft(a*f[:,0]+b*f[:,1],n=bins,axis=1).max())

    progress("temperature-search",0,16000,unit="evaluations")
    tick=process_time_ns()
    class Scores:
        pareto_cpu_probe=False
        def __init__(self):
            self.n,self.cap,self.layouts=n,cap,LAYOUTS
            self.levels=range(0,cap+1,2)
            self.observed={layout:{} for layout in LAYOUTS}
            self.elites={k:{} for k in self.levels}
            self.scale=None
            self.hv=0.
            self.tags=[]
            self.checkpoints=[]
        def can_replay(self):
            return len(self.tags)<16000
        def measure(self,place,mask,why):
            if not self.can_replay() or mask in self.observed[place]:
                raise ValueError("Non-unique thermal evaluation")
            design=_design(place,mask,n)
            k=_switch_count(mask,n)
            temperature=peak(design)
            self.observed[place][mask]=temperature
            self.tags.append(candidate_id(design))
            i=len(self.tags)
            current=self.elites[k].get(place)
            if current is None or temperature<current[0]:
                self.elites[k][place]=(temperature,mask)
                if self.scale is not None:
                    self.hv=switch_hv(self.objectives(),cap,self.scale)
            if i%1000==0:
                if i in (4000,16000):
                    front=[]
                    for level in self.levels:
                        if not self.elites[level]:
                            continue
                        value,where,bits=min((v[0],u,v[1]) for u,v in self.elites[level].items())
                        if not front or value<front[-1][1]:
                            front.append([level,value,candidate_id(_design(where,bits,n))])
                    self.checkpoints.append(dict(nfe=i,method_cpu_ns=process_time_ns()-tick,
                                front=front,ledger_sha256=sha256(encode(self.tags)).hexdigest()))
                progress("temperature-search",i,16000,unit="evaluations")
        def objectives(self):
            return [(k,min((v[0] for v in self.elites[k].values()),default=None)) for k in self.levels]
    ledger=Scores()
    for anchor in (0,(1<<n)-1):
        for place in LAYOUTS:
            ledger.measure(place,anchor,"common-anchor")
    ledger.scale=ledger.objectives()[0][1]
    ledger.hv=switch_hv(ledger.objectives(),cap,ledger.scale)
    ledger.measure(*_initial_node(payload["start"],LAYOUTS,n),"common-start")
    counts=_expand_pls(ledger,payload["solver_seed"])
    if len(ledger.tags)!=16000 or len(set(ledger.tags))!=16000 or ledger.tags[4]!=payload["start"]:
        raise ValueError("The full independent search and common start must be retained")

    # Only frozen nominations reach mechanical replay. Alternate evaluation
    # order and the full corner maps also check the spectral peak at each endpoint.
    verification=process_time_ns()
    maps=np.asarray(payload["nominal_ports"]["strain_map_per_port"])
    if maps.shape!=(25,5):
        raise ValueError("Wrong envelope shape")
    checked={}
    def replay(tag):
        if tag not in checked:
            place,mask=_initial_node(tag,LAYOUTS,n)
            f=inputs(_design(place,mask,n))
            field=irfft(np.einsum("foc,fc->fo",response[place],f),n=bins,axis=0)
            wave=field[:,-40:].reshape(bins,8,5) @ maps.T
            checked[tag]=[sink+float(field[:,:-40].max()),float(np.ptp(wave,axis=0).max()*1e6)]
        return checked[tag]
    error=0.
    for d in ledger.checkpoints:
        for row in d["front"]:
            k,value,tag=row
            t,j=replay(tag)
            error=max(error,abs(t-value))
            row.append(j)
    checks=[replay(tag) for tag in payload["work_plan"]["postcheck"]]
    anchors=[replay(tag) for tag in ledger.tags[:4]]
    if error>1.e-8:
        raise ArithmeticError("Top-surface replay changed a nominated peak")
    return dict(start=ledger.tags[4],solver_seed=payload["solver_seed"],points=ledger.checkpoints,
                unique_evaluations=len(ledger.tags),anchor=anchors,postcheck=checks,counts=counts,
                prepare_cpu_ns=tick-before,verify_cpu_ns=process_time_ns()-verification,
                nodes=len(obs),bins=bins,peak_error_K=error)


def _attribute_volume(thermal, ports, theta, maps, free, fixed, local, dx):
    """Replace field, motion and probe inputs before taking ranges. No waveforms leave this job."""
    import numpy as np

    eps = local["strain_ue"]
    if (theta.shape != (len(eps),8,5) or thermal.rise_K.shape != (len(eps),8,24,40)
            or maps.shape != (25,5) or not np.allclose(np.diff(thermal.x_faces_mm),dx)
            or not np.allclose(np.diff(thermal.y_faces_mm),dx) or not fixed[5]):
        raise ValueError("Expected the same eight local patches and time-fine control volumes")
    # Prolongation is unnecessary. Equal halves of each slab restrict the solid field
    # onto the lateral cells used for the five reduced ports.
    slabs = thermal.rise_K.reshape(len(eps),4,2,-1).mean(axis=2,dtype=float)
    common = (slabs.reshape(len(eps),-1) @ ports).reshape(theta.shape)
    temp, motion = local["probe_K"],local["motion_um"]
    ranges, corners = [],[]
    for mask in range(8):
        p = np.concatenate((temp if mask&1 else common[:,:,:3],
                            motion[:,:,:2] if mask&2 else common[:,:,3:]),axis=2)
        if mask&4:
            wave = p @ fixed[:5] + motion[:,:,2]*fixed[5]
        else:
            wave = p @ maps[free]
        amplitude = np.ptp(wave,axis=0)*1e6
        ranges.append(float(amplitude.max()))
        corners.append(int(amplitude.argmax()))
    error = float(np.max(np.abs(wave*1e6-eps)))
    if error>1.e-6:
        raise ArithmeticError("The fully substituted history does not reproduce the solid")
    # Freeze both in-plane slips and all three temperatures at the solid values.
    # The actual opening term at the solid extrema is compared with the
    # force-free opening inferred from the identical linear patch.
    j = corners[7]
    hi,lo = int(eps[:,j].argmax()),int(eps[:,j].argmin())
    delta = p[hi,j]-p[lo,j]
    gap = float(motion[hi,j,2]-motion[lo,j,2])
    relaxed = float(delta @ (maps[free]-fixed[:5])/fixed[5])
    return dict(endpoint_envelope_ue=float(np.ptp(theta @ maps.T,axis=0).max()*1e6),
                substituted_ue=ranges,governing_corner=corners,closure_ue=error,
                solid_input_envelope_ue=float(np.ptp(p @ maps.T,axis=0).max()*1e6),
                opening_nm=gap*1e3,relaxed_nm=relaxed*1e3,opening_weight=float(fixed[5]*1e3),
                relaxed_at_solid_extrema_ue=float(delta @ maps[free]*1e6))


def _check_volume_grid(payload,progress):
    """Recompute nine locked assignments at one of two separate refinements."""
    import numpy as np
    from cyclelab.core.mechanics import build_patch, independent_solder_waveforms
    from cyclelab.core.thermal import solve_periodic_fvm
    from cyclelab.opt.contract import schedule

    plan=payload["work_plan"]
    dx,dt=plan["grid"]
    profile=_tvlsi_thermal_profile(payload|dict(arm="scaled-cap"),power_scale=plan["scale"])
    macro=payload["physics_definition"]["wluf-two-layouts"]
    material=payload["physics_definition"]["wluf-corner"]["material_MPa_poisson_ppm_K"]
    patch=payload["nominal_ports"]["patches"][0]
    layout,word=plan["candidate"].split(":")
    power,service=schedule(profile["trace"],tuple("AB".index(t) for t in word),dt)
    progress("grid-resolution",0,3,unit="steps")
    field=solve_periodic_fvm(macro,layout,power,dt,dx_mm=dx,z_subdivisions=(4,2,2))
    progress("grid-resolution",1,3,unit="steps")
    free,fixed=build_patch(macro["section"],material,patch["cells_per_axis"],patch["refinement"],
                           thermal_endpoint_pair=True)["endpoints"]
    local=independent_solder_waveforms(field,macro,material,fixed)
    y=local["strain_ue"]
    theta=np.concatenate((local["probe_K"],local["motion_um"][:,:,:2]),axis=2)
    relaxed=(theta @ free[:5])*1e6
    widths=np.ptp(y,axis=0)
    j=int(widths.argmax())
    hi,lo=int(y[:,j].argmax()),int(y[:,j].argmin())
    dz=float(local["motion_um"][hi,j,2]-local["motion_um"][lo,j,2])*1e3
    fz=float((theta[hi,j]-theta[lo,j]) @ (free[:5]-fixed[:5])/fixed[5])*1e3
    progress("grid-resolution",2,3,unit="steps")
    out=dict(grid=[dx,dt],candidate=plan["candidate"],switches=service["migrations_per_period"],
             energy_J=float(power.sum()*dt*1.e-3),peak_K=float(field.peak_K.max()),strain_ue=float(widths[j]),
             channels=widths.tolist(),corner=j,relaxed_ue=float(np.ptp(relaxed,axis=0).max()),
             relaxed_at_extrema=float(relaxed[hi,j]-relaxed[lo,j]),opening_nm=dz,free_nm=fz,
             slope=float(fixed[5]*1e3),equilibrium=local["elastic_residual"],balances=field.diagnostics)
    if plan["source"]=="s08":
        out["expansion"]=_free_expansion_check(field,macro,material,patch)
        if plan["grid"][0]==.34:
            out["directed"]=_directed_price_check()
    progress("grid-resolution",3,3,unit="steps")
    return out


def _free_expansion_check(thermal, macro, material, patch):
    """Manufactured free expansion on the actual grid, including the six-port patch."""
    from types import SimpleNamespace
    import numpy as np
    from cyclelab.core.mechanics import build_patch, independent_solder_waveforms

    rise = np.array([0., 10., 40.])
    scenario = SimpleNamespace(**{k:getattr(thermal,k) for k in
                             ("chip_bounds_mm","x_faces_mm","y_faces_mm","z_faces_mm")},
                             time_s=rise/40., temperature_sampler=lambda xyz: np.broadcast_to(
                                 rise[:,None],(len(rise),len(xyz))))
    common = {k:[v[0],v[1],3.] for k,v in material.items()}
    uniform = build_patch(macro["section"],common,patch["cells_per_axis"],patch["refinement"],
                          thermal_endpoint_pair=True)
    local = independent_solder_waveforms(scenario,macro,common,uniform["endpoints"][1])
    motion = local["motion_um"]*1e3
    return dict(slip_nm=float(np.max(abs(motion[:,:,:2]))),
                opening_nm=float(np.max(abs(motion[:,:,2]-24*.003*rise[:,None]))),
                strain_ue=float(np.max(abs(local["strain_ue"]-3*rise[:,None]))),
                equilibrium=local["elastic_residual"])


def _directed_price_check():
    """Compare the production interval update to an independent enumeration of directed features."""
    import numpy as np
    from cyclelab.opt.ring_search import _interval_deltas

    n=4
    starts=np.repeat(np.arange(n),n-1)
    ends=starts+np.tile(np.arange(1,n),n)
    shifts=np.arange(n-1,-1,-1,dtype=np.int64).astype(np.uint64)
    rows=np.eye(3*n+1)
    checks=wrap=reverse=0
    for mask in range(1<<n):
        base,delta,k,changes=_interval_deltas(rows,mask,n,starts,ends,shifts)
        old=list(map(int,format(mask,"04b")))
        for j,(i,end) in enumerate(zip(starts,ends,strict=True)):
            bits=old.copy()
            for t in range(i,end):
                bits[t%n]^=1
            plus=[int(x>bits[t-1]) for t,x in enumerate(bits)]
            minus=[int(x<bits[t-1]) for t,x in enumerate(bits)]
            if (not np.array_equal(base+delta[:,j],[1]+bits+plus+minus)
                    or k+changes[j]!=sum(plus)+sum(minus)):
                raise ArithmeticError("Directed interval disagrees with direct cyclic features")
            checks+=1
            wrap+=int(end>n)
            reverse+=int(any(old[t%n]!=old[(t-1)%n] for t in range(i+1,end)))
    return [checks,wrap,reverse]
