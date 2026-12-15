LAYOUTS = ('interior', 'edge')
FRAME_SPECS = {'base': [40.0, 16.0, 2, 1.0, False], 'fast': [20.0, 16.0, 2, 1.0, False], 'link': [40.0, 8.0, 2, 1.0, False], 'wide': [40.0, 16.0, 4, 1.0, False], 'energy': [40.0, 16.0, 2, 0.5, False], 'dynamic': [40.0, 16.0, 2, 1.0, True]}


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


def _direct66(payload,power,*,diagnostic=False,layout="interior"):
    """Direct independent thermal/elastic solution at the registered, aligned geometry."""
    import numpy as np
    from cyclelab.core.mechanics import build_patch,independent_solder_waveforms
    from cyclelab.core.thermal import solve_periodic_fvm
    plan=payload["work_plan"]
    period,dx,dt=plan["grid"]
    macro=payload["physics_definition"]["wluf-two-layouts"]
    material=payload["physics_definition"]["wluf-corner"]["material_MPa_poisson_ppm_K"]
    section=macro["section"]|dict(probe_um=plan.get("probe_um",48),probe_grid=plan.get("probe_grid",[]))
    fill=plan.get("fill",macro["pilot_assumptions"]["effective_post_area_fraction"])
    macro=macro|dict(section=section,pilot_assumptions=macro["pilot_assumptions"]|
                     dict(effective_post_area_fraction=fill))
    patch=payload["nominal_ports"]["patches"][0]
    solid=build_patch(section,material,plan.get("cells",patch["cells_per_axis"]),
                      plan.get("refine",patch["refinement"]),thermal_endpoint_pair=True,face_maps=diagnostic)
    fixed=solid["coefficient"] if diagnostic else solid["endpoints"][1]
    if power.shape!=(round(period/dt),2):
        raise ValueError("Direct check changed the frame")
    heat=solve_periodic_fvm(macro,layout,power,dt,dx_mm=dx,z_subdivisions=tuple(plan.get("layers",[4,2,2])),
                            double_history=True,shift_equilibrium=period==20.)
    local=independent_solder_waveforms(heat,macro,material,fixed,objective=True,
                                      faces=solid if diagnostic else None)
    y=local["strain_ue"]
    stat=dict(closure_K=heat.diagnostics["closure_K"],cycle_gap_ue=float(np.max(abs(y[-1]-y[0]))),
              energy_error=heat.diagnostics["energy_relative_error"],peak_K=float(max(heat.peak_K)),
              elastic_error=local["elastic_residual"],steps=len(power),elements=local["solid_elements"],
              dof=local["free_dof"],history_bytes=heat.rise_K.nbytes,
              max_open_nm=float(np.max(np.abs(local["interface_opening_um"]))*1000),
              fill=fill,depth=section["probe_um"],dx_mm=float(np.max(np.diff(heat.x_faces_mm))))
    return local,stat,fixed


def _recover_solid(pieces,samples):
    import numpy as np
    from numpy.polynomial.chebyshev import chebvander
    history=np.empty((samples,8))
    k=0
    for n,terms in pieces:
        if not 1<=n<=samples-k or not 1<=len(terms)<=min(n,24):
            raise ValueError("Invalid response segment")
        nodes=chebvander(np.linspace(-1,1,n),len(terms)-1)
        history[k:k+n]=nodes@(np.asarray(terms,dtype=float)*2.**-47)
        k+=n
    if k!=samples or not np.isfinite(history).all():
        raise ValueError("Incomplete response")
    return history


def _solid_transfer_convolution(powers,response):
    """The (step,corner,input) response starts at the end of the driven step."""
    import numpy as np
    return np.fft.irfft(np.einsum("fci,bfi->bfc",np.fft.rfft(response,axis=0),
                                  np.fft.rfft(powers,axis=1)),n=len(response),axis=1)


def _cyclic_boolean_rows(basis):
    """Eliminate the two directed variables in favor of a bit and its XOR.
    A->B = (d + x_i - x_{i-1})/2 and the other edge has the opposite sign.
    Channels first, with sample times along axis 1.
    """
    import numpy as np
    n=(len(basis)-1)//3
    if len(basis)!=3*n+1:
        raise ArithmeticError("Expected directed edge incidence")
    base,x,ab,ba=np.split(basis,[1,1+n,1+2*n])
    shift=.5*(ab-ba)
    rows=np.concatenate([base,x+shift-np.roll(shift,-1,axis=0),.5*(ab+ba)],axis=0)
    return np.ascontiguousarray(rows.transpose(2,1,0))


def _frame_basis(payload):
    """Exact overlap with each thermal input cell. A slot holds one tensor
    if the next operator is placed remotely. Logits stay at the controller.
    """
    import numpy as np
    p=payload["work_plan"]
    frame,gbps,bytes_per_element,pj,dynamic=FRAME_SPECS[p["scenario"]]
    dt=p["grid"][2]
    points=round(frame/dt)
    ops=payload["trace"]["operations"]
    n=len(ops)
    power=np.zeros((1+3*n,points,2))
    volume=[0]+[v[1]*bytes_per_element for v in ops[:-1]]
    base=min(e/t for _,_,t,e in ops) if dynamic else 0.
    ends=np.arange(1,points+1)*dt
    clock=0.
    fill=0.
    def overlap(begin,stop):
        return np.maximum(0.,np.minimum(ends,stop)-np.maximum(ends-dt,begin))/dt
    for i,(_,_,t,e) in enumerate(ops):
        slot=volume[i]/(gbps*1.e6)
        if slot:
            # bit * pJ/bit -> mJ. Split TX/RX energy on the two chiplets.
            joules=volume[i]*8*pj*1.e-9
            move=overlap(clock,clock+slot)*joules/(2*slot)
            power[1+n+i]+=move[:,None]
            power[1+2*n+i]+=move[:,None]
            clock+=slot
        if t<=0 or e<=0:
            raise ValueError("Unmeasured service stage")
        rate=e/t-base
        work=overlap(clock,clock+t)*rate
        power[0,:,0]+=work
        power[1+i,:,0]-=work
        power[1+i,:,1]+=work
        clock+=t
        fill+=e-t*base
    if frame-clock<0 or abs(dt*power[0].sum()-fill)>1e-9:
        raise ValueError("Infeasible fixed frame or lost energy")
    if max(abs(power[i+1+n].sum()*dt-b*8*pj*1e-9) for i,b in enumerate(volume))>1e-10:
        raise ArithmeticError("Link energy mismatch")
    meta=dict(n=n,slack_ms=frame-clock,compute_ms=sum(row[2] for row in ops),
              reserved_ms=sum(volume)/(gbps*1.e6),work_mJ=fill,common_W=base,max_tensor=max(volume),
              full_traffic=sum(volume),gbps=gbps,pj=pj,frame=frame)
    return power,volume,meta


def _frame_initial(n,seed):
    """Identical first population for every arm. Pin controller input and output."""
    from random import Random
    rng=Random(seed)
    x=[0]
    while len(x)<80:
        w=rng.randrange(1<<(n-2))<<1
        if w not in x:
            x.append(w)
    return x


def _frame_vectors(masks,n):
    import numpy as np
    masks=np.asarray(masks,dtype=np.uint32)
    col=np.arange(n,dtype=np.uint32)
    if np.any(masks&1) or np.any(masks>>(n-1)):
        raise ValueError("Controller placement changed")
    x=(masks[:,None]>>col)&1
    d=x ^ np.roll(x,1,axis=1)
    return np.column_stack((np.ones(len(x)),x,d)),d.sum(axis=1).astype(int)


def _frame_intervals(n):
    from itertools import combinations
    # Endpoints are edges before stages i and j. Bits i ... j-1 change.
    masks=[(1<<j)-(1<<i) for i,j in combinations(range(1,n),2)]
    if (len(set(masks))!=(n-1)*(n-2)//2 or any(
            w&1 or w>>(n-1) or (w^(w<<1)).bit_count()!=2 for w in masks)):
        raise ArithmeticError("Incomplete or unpinned two-transfer layer")
    return masks


def _frame_trajectory(rows,volume,seed,mode,initial,*,stop=16000):
    """Search without the decision target or an exact front. Count unique waveforms."""
    import numpy as np
    from time import process_time_ns
    from random import Random
    from math import fsum
    from hashlib import sha256
    start=process_time_ns()
    n=len(volume)
    cap=(n-1)//2*2
    w=n-2
    rng=Random(seed)
    samples=rows.reshape(-1,rows.shape[-1])
    history={}
    watch={}
    labels=list(range(0,n,2))
    curve=[]
    best={}
    elite={}
    points=[]
    hv=0.
    stamp=sha256()
    costs=dict(proposed=0,quotes=0,supports=0)
    size=1_048_576//len(samples)
    def score(masks):
        nonlocal hv
        z,k=_frame_vectors(masks,n)
        byte=(z[:,n+1:]@volume).astype(int)
        for i in range(0,len(masks),size):
            waves=(z[i:i+size]@samples.T).reshape(-1,*rows.shape[:2])
            ranges=np.ptp(waves,axis=2)
            for j,y in enumerate(waves):
                l=i+j
                d,b,code=int(k[l]),int(byte[l]),int(masks[l])
                corner=int(ranges[j].argmax())
                v=float(ranges[j,corner])
                if code in history or v<=0 or not np.isfinite(v):
                    raise ArithmeticError("Invalid unique evaluation")
                stamp.update(code.to_bytes(4,"little"))
                history[code]=(d,v,b)
                if mode in ("affine","local"):
                    pool=elite.setdefault(d,[])
                    if len(pool)<4 or v<=pool[-1][0]:
                        pool.append((v,code))
                        pool.sort()
                        del pool[4:]
                if d not in best or (v,b,code)<best[d]:
                    best[d]=(v,b,code)
                    if mode=="affine":
                        for a in np.argsort(-ranges[j],kind="stable")[:2]:
                            u,t=int(y[a].argmax()),int(y[a].argmin())
                            watch[int(a),u,t]=rows[a,u]-rows[a,t]
                    height=hv=0.
                    for width in labels:
                        if width in best:
                            height=max(height,1.1-best[width][0]/best[0][0])
                        hv+=height*(2/cap if width<cap else .1)
                curve.append(hv)
                if len(history) in (4000,16000):
                    points.append(dict(nfe=len(history),cpu_ns=process_time_ns()-start,final_hv=hv,
                        hv_auc=fsum(curve)/len(curve),ledger_sha256=stamp.hexdigest(),
                        layers=[[d,*best[d]] for d in sorted(best)]))
    if mode=="nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.pntx import TwoPointCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation
        bits=1<<np.arange(1,n-1)
        matrix=(np.array(initial)[:,None]&bits)!=0
        nsga=NSGA2(pop_size=len(initial),sampling=matrix,crossover=TwoPointCrossover(prob=.9),
               mutation=BitflipMutation(prob=1.,prob_var=1./w),eliminate_duplicates=True)
        nsga.setup(Problem(n_var=w,n_obj=2,xl=0,xu=1,vtype=bool),seed=seed,
                   termination=("n_gen",50000),verbose=False)
        for _ in range(50000):
            pop=nsga.ask()
            if pop is None or not len(pop):
                raise ArithmeticError("Exhausted evolutionary population")
            words=(pop.get("X").astype(int)@bits).tolist()
            new=[u for u in dict.fromkeys(words) if u not in history]
            costs["proposed"]+=len(words)
            if new:
                score(new[:stop-len(history)])
            if len(history)==stop:
                break
            pop.set("F",np.array([[history[m][0],history[m][1]] for m in words],dtype=float))
            nsga.tell(infills=pop)
    else:
        score(initial)
        costs["proposed"]+=len(initial)
        if mode in ("affine","local"):
            # Close k=2, then modify one interval, a pair, or splice two
            # measured elites. The local comparator skips only affine ranking.
            moves=_frame_intervals(n)
            low=[v for v in moves if v not in history]
            costs["proposed"]+=len(moves)
            score(low)
        while len(history)<stop:
            take=min(80,stop-len(history))
            if mode=="sample":
                offered={}
                while len(offered)<take:
                    v=rng.randrange(1<<w)<<1
                    costs["proposed"]+=1
                    if v not in history:
                        offered[v]=None
                score(list(offered))
                continue
            parents=[word for k in sorted(elite) for _,word in elite[k]]
            offer={}
            for t in range(4096):
                base=rng.choice(parents)
                change=rng.choice(moves)
                if t%3==1:
                    change^=rng.choice(moves)
                if t%3==2:
                    change&=base^rng.choice(parents)
                word=base^change
                if word not in history:
                    offer[word]=None
            costs["proposed"]+=4096
            while len(offer)<4*take:
                v=rng.randrange(1<<w)<<1
                costs["proposed"]+=1
                if v not in history:
                    offer[v]=None
            words=list(offer)
            z,d=_frame_vectors(words,n)
            if mode=="affine":
                cuts=np.array(list(watch.values()))
                costs["quotes"]+=len(words)
                costs["supports"]=len(cuts)
                bound=np.max(np.abs(z@cuts.T),axis=1)
            else:
                bound=np.zeros(len(words))
            order=np.lexsort((np.arange(len(words)),bound,d))
            # Round-robin layers, sorting each layer only by observable witnesses.
            ranks=np.arange(len(d))
            pos=np.repeat(np.cumsum(np.bincount(d))-np.bincount(d),np.bincount(d))
            perlayer=ranks-pos
            order=order[np.argsort(perlayer,kind="stable")[:take]]
            score([words[int(t)] for t in order])
    if len(history)!=stop or list(history)[:80]!=initial or len(points)!=(1 if stop==4000 else 2):
        raise ArithmeticError("Changed evaluation budget or start")
    return dict(points=points,counts=costs,cpu_ns=process_time_ns()-start),history


def _guide_start66(n,seed,pinned):
    if pinned:
        return _frame_initial(n,seed)
    from random import Random
    rng=Random(seed)
    init=_matrix_start(n,seed).split(":")[1]
    base=sum(int(t=="B")<<i for i,t in enumerate(init))
    items={base:None,0:None,(1<<n)-1:None}
    while len(items)<80:
        k=2*rng.randint(1,n//4)
        boundaries=set(rng.sample(range(n),k))
        bit=rng.randrange(2)
        mask=0
        for j in range(n):
            bit^=int(j in boundaries)
            mask|=bit<<j
        items[mask]=None
    return list(items)


def _code_rows66(words,n,pinned):
    import numpy as np
    if pinned:
        return _frame_vectors(words,n)
    w=np.array(words,dtype=np.uint64)
    x=(w[:,None]>>np.arange(n,dtype=np.uint64))&1
    d=x^np.roll(x,1,axis=1)
    return np.column_stack((np.ones(len(w)),x,d)),d.sum(axis=1).astype(int)


def _compact_sky66(table):
    """Emit all cost pairs at which the best continuous response decreases.
    No threshold or solution of a reference problem enters this summary.
    """
    keep=[]
    for y,k,b,u in sorted((y,k,b,u) for u,(k,y,b) in table.items()):
        if not any(q<=k and r<=b for q,r,_,_ in keep):
            keep.append((k,b,y,u))
    return keep


def _guide_search66(rows,seed,initial,mode,*,volume=None):
    """Select from a common move library with online supports and observed aspiration levels.
    Neither a requested strain cap nor a ground-truth decision is available here.
    """
    from time import process_time_ns
    from itertools import combinations
    from hashlib import sha256
    import numpy as np
    begin=process_time_ns()
    pinned=volume is not None
    price=mode!="unpriced"
    use_bytes=pinned and mode!="count"
    mate=mode!="one-parent"
    n=(rows.shape[-1]-1)//2
    max_k=(n-1)//2*2 if pinned else n//2
    full=(1<<n)-1
    seen={}
    support={}
    leading={}
    samples=rows.reshape(-1,2*n+1)
    chunk=max(2,786432//len(samples))
    gen=np.random.default_rng(seed)
    log=sha256()
    measured={}
    per_layer={}
    candidate_count=quoted=crossed=guided=size_priced=0
    size_compared=size_changed=0
    def eval_batch(words):
        z,counts=_code_rows66(words,n,pinned)
        if counts.max()>max_k:
            raise ArithmeticError("Transfer cap changed")
        cost=(z[:,n+1:]@volume).astype(int) if pinned else np.zeros(len(words),int)
        for off in range(0,len(words),chunk):
            waves=(z[off:off+chunk]@samples.T).reshape(-1,*rows.shape[:2])
            amp=np.ptp(waves,axis=2)
            for i,wave in enumerate(waves):
                k,b,u=int(counts[off+i]),int(cost[off+i]),int(words[off+i])
                y=float(amp[i].max())
                if u in seen or not 0<y<1.e7:
                    raise ArithmeticError("Repeated or invalid physical evaluation")
                seen[u]=(k,y,b)
                log.update(u.to_bytes(8,"little"))
                candidates=per_layer.setdefault(k,[])
                if len(candidates)<4 or y<=candidates[-1][0]:
                    candidates.append((y,u))
                    candidates.sort()
                    del candidates[4:]
                advance=k not in measured or y<measured[k][0]
                if advance:
                    measured[k]=(y,u)
                if price:
                    # Two most active corners at every evaluated word. Ties are deterministic.
                    for column,a in enumerate(np.argsort(-amp[i],kind="stable")[:2]):
                        hi,lo=int(wave[a].argmax()),int(wave[a].argmin())
                        key=(int(a),hi,lo)
                        if hi!=lo and key not in support:
                            support[key]=rows[a,hi]-rows[a,lo]
                        if advance and hi!=lo:
                            leading[k,column]=key
    eval_batch(initial)
    moves=np.array(_frame_intervals(n) if pinned else
             [(1<<b)-(1<<a) for a,b in combinations(range(n),2)],dtype=np.uint64)
    if pinned:
        eval_batch([int(y) for y in moves if int(y) not in seen])
    # The four-boundary stencil changes two disjoint intervals. On the chain its
    # full size is <= 10,626. On a longer ring sample from this stencil instead.
    if pinned:
        wide=np.array([((1<<b)-(1<<a))|((1<<d)-(1<<c))
                       for a,b,c,d in combinations(range(1,n),4)],dtype=np.uint64)
    step=0
    while len(seen)<4000:
        take=min(64,4000-len(seen))
        leaders=[u for k in sorted(per_layer) for _,u in per_layer[k]]
        global_y,global_u=min(measured.values())
        zero=measured[0][0]
        # Both cues use only the range measured so far, including under each ablation.
        levels=[zero+rho*(global_y-zero) for rho in (.90,.95)]
        focus=[global_u]
        if pinned:
            for level in levels:
                eligible=[(k,b if use_bytes else 0,y,u) for u,(k,y,b) in seen.items() if y<=level+1.e-6]
                if eligible:
                    low=min(eligible)[-1]
                    cheap=min(eligible,key=lambda x:(x[1],x[0],x[2],x[3]))[-1] if use_bytes else global_u
                    focus.extend([low,cheap])
                    leaders.extend([low,cheap])
        ranked=sorted(measured)
        active=ranked[step%len(ranked)]
        parent=focus[step%len(focus)] if pinned else measured[active][1]
        pool=np.array(leaders,dtype=np.uint64)
        # The same number of proposals and the same random index streams in
        # each arm. All differing parents are consequences of earlier decisions.
        count=4096
        roots=gen.choice(pool,count)
        first=gen.choice(moves,count)
        second=gen.choice(moves,count)
        donors=gen.choice(pool,count)
        change=first.copy()
        change[1::3]^=second[1::3]
        if mate:
            change[2::3]&=roots[2::3]^donors[2::3]
            crossed+=int(np.count_nonzero(change[2::3]))
        else:
            change[2::3]^=second[2::3]
        offered=[roots^change]
        if pinned:
            offered.extend((wide^np.uint64(parent),moves^np.uint64(parent)))
        else:
            for u in (parent,global_u,measured[ranked[(step+len(ranked)//2)%len(ranked)]][1]):
                offered.extend((moves^np.uint64(u),moves^np.uint64(full^u)))
            # Sample a larger neighborhood around an observed layer leader.
            offered.append(np.uint64(parent)^gen.choice(moves,count)^gen.choice(moves,count))
        ids=np.concatenate(offered)
        candidate_count+=len(ids)
        # Preserve seed-specific encounter order among duplicate proposals.
        masks=list(dict.fromkeys(u for u in ids.tolist() if u not in seen))
        z,d=_code_rows66(masks,n,pinned)
        ok=d<=max_k
        u=np.array(masks,dtype=np.uint64)[ok]
        z=z[ok]; d=d[ok]
        if len(d)<take:
            raise ArithmeticError("Insufficient distinct offers")
        tie=gen.permutation(len(d))
        if price:
            # At most 80 leader and recent price rows per batch. All are
            # necessary lower bounds, never used as actual evaluations.
            keys=dict.fromkeys([*leading.values(),*reversed(support)])
            bank=np.array([support[t] for t in list(keys)[:80]])
            lb=np.max(np.abs(z@bank.T),axis=1)
            quoted+=len(d)
        else:
            lb=np.zeros(len(d))
        by_layer=np.lexsort((tie,lb,d))
        sizes=np.bincount(d)
        offset=np.repeat(np.cumsum(sizes)-sizes,sizes)
        within=np.arange(len(d))-offset
        layered=by_layer[np.argsort(within,kind="stable")]
        orders=[layered,np.lexsort((tie,lb))]
        if pinned:
            b=(z[:,n+1:]@volume).astype(int) if use_bytes else np.zeros(len(u),int)
            for level in levels:
                ok=lb<=level+1.e-6
                # Prefer smaller cost at equal admissibility, then the tighter bound.
                orders.extend((np.lexsort((tie,lb,b,d,~ok)),np.lexsort((tie,lb,d,b,~ok))))
                if use_bytes:
                    size_priced+=int(ok.sum())
        else:
            # Rank by potential improvement at each measured layer. Preserve a
            # balanced prefix even when many layers have similar lower bounds.
            incumbent=np.array([measured[k][0] if k in measured else zero for k in range(max_k+1)])
            orders.append(np.lexsort((tie,lb-incumbent[d])))
            orders.append(layered)
        chosen={}
        for batch in zip(*orders):
            for col,t in enumerate(batch):
                j=int(u[t])
                if j not in chosen:
                    chosen[j]=None
                    guided+=int(price and col==0)
                if len(chosen)==take:
                    break
            if len(chosen)==take:
                break
        if use_bytes:
            # A price comparison is performed for every offered word even
            # when none falls below the current online aspiration. Hold
            # parents, estimates and random tie order fixed for this audit.
            size_compared+=len(u)*len(levels)
            counterfactual={}
            no_size=orders[:2]
            for level in levels:
                off=lb>level+1.e-6
                no_size.extend((np.lexsort((tie,lb,d,off)),np.lexsort((tie,lb,d,off))))
            for batch in zip(*no_size):
                for t in batch:
                    counterfactual[int(u[t])]=None
                    if len(counterfactual)==take:
                        break
                if len(counterfactual)==take:
                    break
            size_changed+=len(chosen.keys()-counterfactual.keys())
        eval_batch(list(chosen))
        step+=1
    if len(seen)!=4000 or list(seen)[:80]!=initial:
        raise ArithmeticError("Changed the registered population or count")
    return dict(cpu_ns=process_time_ns()-begin,proposals=candidate_count,quoted=quoted,rows=len(support),
                size_priced=size_priced,size_compared=size_compared,size_changed=size_changed,
                crossed=crossed,guided=guided,ledger=log.hexdigest()),seen


def _neighbor_nsga66(rows,seed,initial,volume):
    """Direct NSGA-II with all stated objectives, identical inputs and evaluation cost."""
    import numpy as np
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.pntx import TwoPointCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from time import process_time_ns
    from hashlib import sha256
    start=process_time_ns()
    pinned=volume is not None
    n=(rows.shape[-1]-1)//2
    mask=1<<np.arange(1,n-1,dtype=np.int64) if pinned else 1<<np.arange(n,dtype=np.int64)
    m=3 if pinned else 2
    x=(np.array(initial,dtype=np.int64)[:,None]&mask)!=0
    alg=NSGA2(pop_size=len(initial),sampling=x,crossover=TwoPointCrossover(prob=.9),
               mutation=BitflipMutation(prob=1.,prob_var=1./len(mask)),eliminate_duplicates=True)
    alg.setup(Problem(n_var=len(mask),n_obj=m,xl=0,xu=1,vtype=bool),seed=seed,termination=("n_gen",50000),verbose=False)
    seen={}
    attempts=0
    h=sha256()
    samples=rows.reshape(-1,rows.shape[-1])
    for _ in range(50000):
        pop=alg.ask()
        if pop is None or not len(pop):
            raise ArithmeticError("No valid population at the 4000 count")
        words=(pop.get("X").astype(np.int64)@mask).tolist()
        attempts+=len(words)
        new=[u for u in dict.fromkeys(words) if u not in seen and (pinned or
            (u^(((u<<1)&((1<<n)-1))|(u>>(n-1)))).bit_count()<=n//2)][:4000-len(seen)]
        if new:
            vectors,k=_code_rows66(new,n,pinned)
            b=(vectors[:,n+1:]@volume).astype(int) if pinned else np.zeros(len(new),int)
            for j in range(0,len(new),32):
                wave=(vectors[j:j+32]@samples.T).reshape(-1,*rows.shape[:2])
                y=np.max(np.ptp(wave,axis=2),axis=1)
                for i,v in enumerate(y,j):
                    h.update(int(new[i]).to_bytes(8,"little"))
                    seen[new[i]]=(int(k[i]),float(v),int(b[i]))
        if len(seen)==4000:
            break
        # Illegal 48-task assignments are dominated, consume no physical call.
        pop.set("F",np.asarray([seen.get(u,(n,1.e8,0))[:m] for u in words],float))
        alg.tell(infills=pop)
    # pymoo can return the original population in a different order. It has
    # to be the same set of complete assignments before any update.
    if len(seen)!=4000 or set(list(seen)[:80])!=set(initial):
        raise ArithmeticError("Different population or scoring budget")
    return dict(cpu_ns=process_time_ns()-start,proposals=attempts,quoted=0,rows=0,
                size_priced=0,crossed=0,guided=0,ledger=h.hexdigest()),seen
