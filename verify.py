"""Rebuild the article results from paired numerical observations (standard library only)."""
import argparse
import csv
import hashlib
import json
import lzma
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import analysis as a


def _service_ticks(row):
    """Check the 48-task calendar at its native quarter-millisecond resolution."""
    if "compute_ms" in row:
        if row["setup_slot_ms"]!=.25 or row["period_ms"]!=160:
            raise ValueError("Different transfer slot or frame")
        def ticks(v):
            if type(v) not in (int,float) or not float(4*v).is_integer():
                raise ValueError("Off-grid service event")
            return int(4*v)
        release,compute,due=([ticks(v) for v in row[k]]
                            for k in ("releases_ms","compute_ms","deadlines_ms"))
        idle=[r-d for r,d in zip(release[1:]+[640],due,strict=True)]
    else:
        compute,idle=row["compute"],row["idle"]
        release=due=None
    if (len(compute)!=48 or len(idle)!=48 or idle[-1]!=0 or
            any(type(c)!=int or c<2 for c in compute) or any(type(i)!=int or i<0 for i in idle) or
            sum(compute)!=320 or sum(idle)!=128):
        raise ValueError("Expected 320 compute and 128 gap ticks over 48 tasks")
    clock=0
    windows=[]
    for i,(c,gap) in enumerate(zip(compute,idle,strict=True)):
        start=clock+1
        end=start+c
        windows.append((clock,start,end))
        if release is not None and (release[i]!=clock or due[i]!=end+3):
            raise ValueError("Each task reserves one transfer and three guard ticks")
        clock=end+3+gap
    if clock!=640:
        raise ValueError("Incomplete service period")
    return windows


def _verify_followup(x,base,sites):
    """Rebuild the paired-window, intervention and physical design tables from retained observations."""
    from bisect import bisect_right
    from collections import Counter
    from itertools import product
    from math import comb, hypot
    from statistics import mean
    import hashlib
    import json

    def require(ok,label):
        if not ok:
            raise ValueError("Follow-up evidence mismatch: "+label)

    def changes(word):
        require(len(word)>1 and set(word)<={"A","B"},"assignment alphabet")
        return sum(u!=word[i-1] for i,u in enumerate(word))

    def scores(front,scale,cap,reference):
        area=0.
        last=1.1
        prior=-1
        for k,y in front:
            require(prior<k<=cap and k%2==0 and 0<y,"front")
            h=min(last,y/scale)
            area+=(last-h)*(1.1-k/cap)
            last,prior=h,k
        igd=mean(min(hypot(max(0,(k-j)/cap),max(0,(y-z)/scale)) for k,y in front)
                 for j,z in reference)
        return area,igd

    def frontier(points):
        out=[]
        for k,y in sorted(points):
            if not out or y<out[-1][1]:
                out.append([k,y])
        return out

    def test(arm,metric,budget,effects,*,two=False):
        # Exact subset enumeration by halves. Only original sources receive independent signs.
        v=list(effects.values())
        if two and sum(v)<0:
            v=[-z for z in v]
        terms=[float(z).as_integer_ratio() for z in v]
        p,q=(1e-12).as_integer_ratio()
        scale=max(q,*(d for _,d in terms))
        terms=[2*a*(scale//d) for a,d in terms]
        def sums(items):
            out=[0]
            for z in items:
                out+=[r+z for r in out]
            return out
        i=len(v)//2
        right=sorted(sums(terms[i:]))
        count=sum(bisect_right(right,p*(scale//q)-z) for z in sums(terms[:i]))
        prob=min(1.,count*(2 if two else 1)/(1<<len(v)))
        wins=sum(z>1e-12 for z in effects.values())
        losses=sum(z< -1e-12 for z in effects.values())
        return dict(baseline=arm,metric=metric,nfe=budget,case_effects=effects,p=prob,
                    mean=mean(effects.values()),wins=wins,ties=len(v)-wins-losses,losses=losses)

    tests={}
    def adjust(label,rows):
        require(label not in tests,"duplicate family")
        last=0.
        for j,t in enumerate(sorted(rows,key=lambda r:r["p"])):
            last=min(1.,max(last,(len(rows)-j)*t["p"]))
            t.update(holm_p=last,superior=last<.05 and t["mean"]>0)
        tests[label]=rows
        return rows

    budgets=(4000,16000)
    methods=("full","epsilon-highs","anytime-pareto-local-search","moea-d","nsga-ii","sms-emoa","como-catcmawm")
    modes=("observe","separated","parents","both")
    metrics=("final_hv","hv_auc","igd_plus")
    decisions=("reach","minimum")
    panels=x["panels"]
    sources=base["sites"]["sources"]
    require(set(panels)=={"held","first","later"} and len(panels["held"])==16 and
            set(panels["first"])==set(panels["later"])==set(sources) and len(sources)==17,"panel identities")
    base_intervals={k:v["interval"] for k,v in sites["cases"].items()}
    cycles={row["cycle_sha256"] for row in sources.values()}
    observed={}
    for name,rows in panels.items():
        observed[name]={}
        for source,r in rows.items():
            if name in ("first","later"):
                _service_ticks(sources[source] if name=="first" else r)
            if name=="later":
                q=list(zip(r["compute"],r["idle"],strict=True))
                canonical=min(q[i:]+q[:i] for i in range(len(q)))
                sig=hashlib.sha256(json.dumps(canonical,separators=(",",":")).encode()).hexdigest()
                require(sig==r["cycle_sha256"] and sig not in cycles and sources[source]["domain"]==r["domain"]
                        and r["window_sha256"]!=sources[source]["source_sha256"],"window identity")
                cycles.add(sig)
            if name=="first":
                arms={a:[[p[1:] for p in trial[1:]] for trial in runs]
                      for a,runs in sources[source]["arms"].items()}
            elif name=="held":
                old=base["extra"]["observations"]["fronts"]["external"][source]
                arms={a:[list(zip(areas,f,strict=True)) for areas,f in zip(r["areas"][a],runs,strict=True)]
                      for a,runs in old.items()}
            else:
                arms=r["searches"]
            require(set(arms)==set(methods) and set(r["factors"])==set(modes) and
                    all(len(v)==10 for v in (*arms.values(),*r["factors"].values())),"ten paired seeds")
            scale=r["scale"]
            ref=frontier(pt for runs in arms.values() for trial in runs for pt in trial[1][1])
            limit=scale-.9*(scale-ref[-1][1])+1e-6
            fixed=r["fixed"].values()
            require(len(r["fixed"])==2 and all(abs(b["limit"]-limit)<1e-8 for b in fixed),"threshold")
            lo=min(b["lower"] for b in fixed)
            hi=min([k for a in arms.values() for pair in a for _,front in pair for k,y in front if y<=limit]+
                   [b["upper"] for b in fixed if b["upper"] is not None])
            if name=="first":
                # The earlier independent partition certificate may already exclude more levels.
                lo=max(lo,base_intervals[source][0])
                hi=min(hi,base_intervals[source][1])
            if "witness" in r:
                w=r["witness"]
                arm=r["factors"][w["arm"]][w["seed"]-7101]
                require(w["score"]<=limit and changes(w["word"].split(":")[1])==w["k"]<hi and
                        any(k==w["k"] and n==w["nfe"] for k,n,_ in arm[0]),"additional witness")
                hi=w["k"]
            for k,layouts,parts,done,total,excluded,reached in r["layers"]:
                require(k==lo<hi and total==2*layouts*comb(48,k) and parts>0 and
                        0<=excluded<=total and done+reached<=parts,"partition coverage")
                if reached:
                    hi=k
                else:
                    require(done==parts and total==excluded,"open exclusion")
                    lo=k+2
            require(lo==hi,"unresolved exact minimum "+source)
            scored={}
            for method in (*methods,*modes):
                pair=method in modes
                result=[]
                for i,budget in enumerate(budgets):
                    values=[]
                    flags=[]
                    times=[]
                    first=[]
                    actions=Counter()
                    for j in range(10):
                        point=arms["full" if pair else method][j][i]
                        if pair:
                            trial=r["factors"][method][j]
                            cpu,counts,ablation=trial[i+1]
                            if method!="observe":
                                point=ablation
                            times.append(cpu*1e-9)
                            actions.update(counts)
                            require(not (method in ("separated","both") and counts.get("separated")) and
                                    not (method in ("parents","both") and (counts.get("parents") or counts.get("overflow"))),
                                    "disabled component active")
                        auc,f=point
                        hv,igd=scores(f,scale,24,ref)
                        require(0<auc<=hv+1e-9,"area outside endpoint")
                        hit=min((k for k,y in f if y<=limit),default=None)
                        require(hit is None or hit>=lo,"budget below bound")
                        if pair:
                            arrivals=[t for t in trial[0] if t[1]<=budget]
                            require(hit==(arrivals[-1][0] if arrivals else None),"first-hit trace")
                            if arrivals:
                                first.append(arrivals[0][2])
                        values.append((hv,auc,igd))
                        flags.append(hit)
                    result.append(dict(zip(metrics,map(mean,zip(*values))),reach=10-flags.count(None),
                        minimum=flags.count(lo),hits=flags,cpu_s=mean(times) if times else None,
                        actions=dict(actions),first=dict(Counter(first))))
                scored[method]=result
            observed[name][source]=dict(k=lo,limit=limit,domain=r["domain"],scores=scored)
    # Pool neither the two windows as separate sources nor the seeds as independent trials.
    totals={}
    for label,names in (("first",["first"]),("later",["later"]),("paired",["first","later"]),("held",["held"])):
        ids=observed[names[0]]
        def cells(source,arm,j):
            return [observed[g][source]["scores"][arm][j] for g in names]
        def contrast(arm,m,j,reference="full",subset=ids):
            return {c:mean((a[m]-b[m])*(-1 if m=="igd_plus" else 1)/(10 if m in decisions else 1)
                    for a,b in zip(cells(c,reference,j),cells(c,arm,j),strict=True)) for c in subset}
        def compare(arm,m,j,ref="full",subset=ids):
            return test(arm,m,budgets[j],contrast(arm,m,j,ref,subset),two=m in decisions or arm in modes)
        if label!="held":
            adjust(label+"-decision",[compare("epsilon-highs",m,0) for m in decisions])
            if label!="first":
                adjust(label+"-quality",[compare(a,m,j) for j,m,a in product((0,1),metrics,methods[1:])])
        totals[label]={}
        for arm in (*methods,*modes):
            totals[label][arm]=[]
            for j in (0,1):
                pts=[d for c in ids for d in cells(c,arm,j)]
                totals[label][arm].append(dict(
                    **{m:mean(z[m] for z in pts) for m in metrics},
                    **{m:sum(z[m] for z in pts) for m in decisions},
                    cpu_s=mean(z["cpu_s"] for z in pts) if arm in modes else None,
                    first=dict(sum((Counter(z["first"]) for z in pts),Counter())),
                    actions=dict(sum((Counter(z["actions"]) for z in pts),Counter()))))
        if label!="paired":
            continue
        adjust("paired-all-decision",[compare(a,m,j) for j,m,a in product((0,1),decisions,methods[1:])])
        adjust("ablation-quality",[compare(a,m,j,"observe") for a,j,m in product(modes[1:3],(0,1),metrics)])
        adjust("ablation-decision",[compare(a,m,0,"observe") for a,m in product(modes[1:3],decisions)])
        for short in modes[1:]:
            adjust(short+"-vs-external",[compare(a,m,j,short) for j,m,a in product((0,1),metrics,methods[1:])])
        def deletion(excluded):
            keep=set(ids)-set(excluded)
            rows=[compare("epsilon-highs",m,0,subset=sorted(keep)) for m in decisions]
            return [[round(r["mean"]*20*len(keep)),min(1.,max(r["p"],2*min(z["p"] for z in rows)))] for r in rows]
        domains={p["domain"] for p in ids.values()}
        influence=dict(
            omit_source={c:deletion([c]) for c in ids},
            omit_domain={d:deletion([c for c in ids if ids[c]["domain"]==d]) for d in domains},
            domain_balanced={m:mean(mean(v for c,v in contrast("epsilon-highs",m,0).items()
                                      if ids[c]["domain"]==d) for d in domains) for m in decisions})
        for a in modes[1:3]:
            for m in decisions:
                wins=losses=0
                for c in ids:
                    for g in names:
                        z=observed[g][c]
                        def met(k):
                            return k is not None if m=="reach" else k==z["k"]
                        for u,v in zip(z["scores"]["observe"][0]["hits"],z["scores"][a][0]["hits"],strict=True):
                            wins+=met(u) and not met(v)
                            losses+=met(v) and not met(u)
                totals[label][a][0][m+"_discordant"]=[wins,losses]

    # The lower bounds come from certified layer exclusions. Reprice feasible words
    # and check the independently recorded response under every required condition.
    check_rows=x["checks"]
    require(len(check_rows)==564 and len({tuple(row[:2]) for row in check_rows})==564,"wave checks")
    physical=dict(samples=sum(row[2]*8 for row in check_rows),max_wave=max(row[3] for row in check_rows),
                  max_range=max(row[4] for row in check_rows),index_errors=sum(sum(row[5:]) for row in check_rows))
    grids=("nominal","swing","space","time","joint")
    require(set(x["solids"])==set(x["material"])==set(panels["held"]),"physical panel")
    summary={g:Counter() for g in grids}
    common={}
    tiers=Counter()
    cold=Counter()
    offers={}
    archives=0
    def bound(z,limit):
        k=z["upper"]
        require(z["closed"] and z["lower"]==(k if k is not None else 26) and
                abs(z["limit"]-limit)<1e-8 and z["margin"]==1e-7,"closed certificate")
        if k is None:
            require(z["achieved"] is None and z["feasible"] is None,"infeasible layer")
        else:
            require(k==changes(z["feasible"]) and len(z["feasible"])==48 and k<=24
                    and z["achieved"]+z["margin"]<=limit,"feasible witness")
        return k
    for c,case in x["solids"].items():
        for g in grids:
            role="nominal" if g=="nominal" else "swing"
            anchor=case["anchors"][role]
            limit=anchor["zero"]-.9*(anchor["zero"]-anchor["observed"])+1e-6
            group=case["grids"][g]
            k=bound(group["linear"],limit)
            q=bound(group["fixed"],limit)
            response=group["anchor_response"]
            relative=bound(group["relative"],response[0]-.9*(response[0]-min(response))+1e-6)
            summary[g].update(attained=int(k is not None),transfers=k or 0,
                    newly_feasible=int(k is None and q is not None),
                    repriced=int(group["at_linear"] is not None and group["at_linear"]<=limit),
                    lower_at_fixed=int(k is not None and q is not None and q<k),
                    same_at_relative=int(k is not None and relative==k))
            if g in ("nominal","swing"):
                a,y=case["reduced"][g]
                summary[g].update(archived=anchor["archived_upper"],improved=int(k<anchor["archived_upper"]),
                                  absolute_miss=int(y>limit),under_budget=int(a<k))
        for key,z in case["common"].items():
            k=z["upper"]
            group=common.setdefault(key,dict(certified=0,excluded=0,transfers=0,min_slack={},added={},checks=0))
            roles=grids if key=="both" else grids[1:]
            minima=[case["grids"][g]["linear"]["upper"] for g in roles]
            if k is None:
                require(None in minima,"missing feasible witness")
                group["excluded"]+=1
                continue
            require(k==changes(z["word"])==z["lower"] and k>=max(minima) and
                    set(z["slack"])==set(roles),"joint lower and upper")
            for g in roles:
                group["checks"]+=1
                for order in ("linear","quadratic"):
                    y=z["slack"][g][order]
                    require(y>=1e-7,"joint replay below margin")
                    margins=group["min_slack"]
                    margins[order]=min(y,margins.get(order,y))
            group["certified"]+=1
            group["transfers"]+=k
            if k>max(minima):
                group["added"][c]=k-max(minima)
        z=case["grids"]["swing"]["linear"]
        for key,d in case["cold"].items():
            limit=z["limit"] if key=="fixed90" else min(z["zero"])*(1-int(key[-2:])/100)+1e-6
            k=bound(d,limit)
            if key=="fixed90":
                require(k==z["upper"],"constant-start proof")
            cold[key]+=int(k is not None)
        for pct,d in case["tiers"].items():
            anchor=case["anchors"]["swing"]
            limit=anchor["zero"]-int(pct)/100*(anchor["zero"]-anchor["observed"])+1e-6
            require(d["lower"]==d["upper"]==changes(d["feasible"]) and
                    abs(d["limit"]-limit)<1e-8 and d["actual"]<=limit,"tier certificate")
            tiers[pct]+=d["upper"]
        archives+=len(case["projected"])
        if not case["tiers"]:
            continue
        offers[c]={}
        for j,n in enumerate(budgets):
            offers[c][str(n)]={}
            limit=z["limit"]
            for arm in methods:
                tally=Counter()
                for refs in case["fronts"][arm]:
                    pts=sorted((changes(w),w,y,t) for w,y,t in (case["projected"][i] for i in refs[j]))
                    best=min(pts,key=lambda u:u[2])
                    cut=pts[0][2]-.9*(pts[0][2]-best[2])+1e-6
                    first=next(u for u in pts if u[2]<=cut)
                    chosen=first if first[3]<=limit else best
                    k=min((u[0] for u in pts if u[3]<=limit),default=None)
                    success=chosen[3]<=limit
                    exact=success and chosen[0]==z["upper"]
                    require(k is None or k>=z["upper"],"archive contradicts certificate")
                    tally.update(reach=int(success),minimum=int(exact),absent=int(k!=z["upper"]),
                                 missed=int(k==z["upper"] and not exact))
                offers[c][str(n)][arm]=dict(tally)
    require(archives==2831 and len(offers)==14,"archive coverage")
    adjust("two-replays",[test(a,"reach",n,{c:(t[str(n)]["full"]["reach"]-t[str(n)][a]["reach"])/10
           for c,t in offers.items()},two=True) for a,n in product(methods[1:],budgets)])
    physical.update(grids=summary,common=common,tiers=tiers,from_constants=cold,
        two_queries={str(n):{arm:dict(sum((Counter(tab[str(n)][arm]) for tab in offers.values()),Counter()))
                              for arm in methods} for n in budgets})

    # Controller placement fixes both ends. The charged bytes belong to the preceding operator.
    applications={}
    arms=("affine","local","nsga2","sample")
    goals=("p90","p95")
    require(len(x["operators"])==33 and len(x["frames"])==3 and len(x["specs"])==6,"application roster")
    def volume(word,sizes):
        require(len(word)==len(sizes) and word[0]==word[-1]=="A","controller placement")
        return sum(v for i,v in enumerate(sizes) if word[i]!=word[i-1])
    def model_sizes(ops,mode):
        return [0]+[o[1]*x["specs"][mode][2] for o in ops[:-1]]
    def checked(word,k,b,sizes):
        require(changes(word)==k and volume(word,sizes)==b,"word, transfers or charged bytes")
    for c,f in x["frames"].items():
        ops=[x["operators"][i] for i in x["chains"][c]]
        count=len(ops)
        cap=(count-1)//2*2
        require(set(f["trials"])==set(x["specs"]),"six conditions per chain")
        info=dict(compute_ms=sum(o[2] for o in ops),energy_mJ=sum(o[3] for o in ops),conditions={})
        applications[c]=info
        for role,r in f["models"].items():
            mode=role.removeprefix("q-")
            mode={"joint":"base","fastfine":"fast"}.get(mode,mode)
            sizes=model_sizes(ops,mode)
            period,rate,_,_,dynamic=x["specs"][mode]
            delta=min(o[3]/o[2] for o in ops) if dynamic else 0.
            times=r["profile"]
            require(abs(times["compute_ms"]-info["compute_ms"])<1e-9 and
                abs(times["work_mJ"]-sum(o[3]-o[2]*delta for o in ops))<1e-9 and
                abs(times["slack_ms"]-(period-info["compute_ms"]-sum(sizes)/(rate*1e6)))<1e-9
                and times["slack_ms"]>=0,"operator or frame charges")
            require(r["per_layer"]==[comb(count-1,k) if k%2==0 else 0 for k in range(count)] and
                    sum(r["per_layer"])==2**(count-2) and
                    [p["switches"] for p in r["front"]]==list(range(0,count,2)),"layer coverage")
            for p in r["front"]:
                checked(p["word"],p["switches"],p["bytes"],sizes)
            zero=r["front"][0]["strain"]
            for key,pick in r["choices"].items():
                target=zero-(int(key[1:])/100)*(zero-min(p["strain"] for p in r["front"]))
                least=min(p["switches"] for p in r["front"] if p["strain"]<=target+1e-6)
                require(abs(target-pick["threshold"])<1e-9 and least==pick["kmin"]==pick["minimum_k"]["switches"],
                        "per-model minimum")
                for p in (pick["minimum_k"],pick["minimum_bytes"]):
                    checked(p["word"],p["switches"],p["bytes"],sizes)
                    require(p["strain"]<=target+1e-6,"per-model feasible word")
        for mode,runs in f["trials"].items():
            exact=f["models"][mode]
            ref=frontier((p["switches"],p["strain"]) for p in exact["front"])
            scale=ref[0][1]
            sizes=model_sizes(ops,mode)
            require(set(runs)=={str(i) for i in range(7101,7111)} and all(set(t)==set(arms) for t in runs.values()),
                    "paired application searches")
            result={"flat":len(ref)==1}
            for arm in arms:
                result[arm]=[]
                for j,n in enumerate(budgets):
                    samples=[]
                    counts=Counter()
                    for trial in runs.values():
                        auc,layers,*selected=trial[arm][j]
                        hv,igd=scores([(k,y) for k,y,_,_ in layers],scale,cap,ref)
                        require(0<auc<=hv+1e-9,"application prefix area")
                        samples.append((hv,auc,igd))
                        def verify_mask(k,y,b,mask):
                            w="".join("B" if (mask>>i)&1 else "A" for i in range(count))
                            checked(w,k,b,sizes)
                            require(y+1e-7>=exact["front"][k//2]["strain"],"lower bound of a transfer layer")
                        for layer in layers:
                            verify_mask(*layer)
                        for goal,p in zip(goals,selected,strict=True):
                            truth=exact["choices"][goal]
                            hit=min((k for k,y,*_ in layers if y<=truth["threshold"]+1e-6),default=None)
                            require((p is None)==(hit is None),"application reach")
                            minimum=joint=False
                            if p is not None:
                                k,b,y,mask,first=p
                                verify_mask(k,y,b,mask)
                                require(y<=truth["threshold"]+1e-6 and 1<=first<=n and k==hit>=truth["kmin"],
                                        "application decision")
                                minimum=k==truth["kmin"]
                                joint=minimum and b==truth["minimum_k"]["bytes"]
                            counts[goal+"_reach"]+=p is not None
                            counts[goal+"_minimum"]+=minimum
                            counts[goal+"_joint"]+=joint
                    result[arm].append(dict(zip(metrics,map(mean,zip(*samples))),**counts))
            info["conditions"][mode]=result
    def summary_of(rows):
        def column(a,j):
            cells=[r[a][j] for r in rows]
            return {k:(sum if k.startswith("p") else mean)(v[k] for v in cells) for k in cells[0]}
        return dict(pairs=10*len(rows),methods={a:[column(a,j) for j in (0,1)] for a in arms})
    settings=[z for app in applications.values() for z in app["conditions"].values()]
    fbnet=dict(cases=applications,primary=summary_of([app["conditions"]["base"] for app in applications.values()]),
               all=summary_of(settings),nonflat=summary_of([s for s in settings if not s["flat"]]))
    feasible=Counter()
    swaps=[]
    direct=x["direct"]
    require(len(direct)==106,"direct application checks")
    for c,mode,key in product(x["frames"],("base","fast"),goals):
        b="joint" if mode=="base" else "fastfine"
        models=[x["frames"][c]["models"][p+g] for g in (mode,b) for p in ("","q-")]
        sizes=model_sizes([x["operators"][i] for i in x["chains"][c]],mode)
        choices=[m["choices"][key] for m in models]
        # First 104 checks establish the original grid comparison. The final two
        # complete the separate minimum-traffic certificates for relative targets.
        for tag in ("fixed","relative"):
            by_grid={mode:{},b:{}}
            for row in direct[:104] if tag=="fixed" else direct:
                if row["case"]!=c:
                    continue
                for grid,_ in row["uses"]:
                    if grid in by_grid:
                        checked(row["word"],row["k"],row["volume"],sizes)
                        values=[row["score"],row["quadratic"]]
                        require(by_grid[grid].setdefault(row["word"],values)==values,"repeated direct response")
            limits=[z["threshold"] for z in choices]
            if tag=="fixed":
                limits=[limits[0]]*4
            minima=[min((p["switches"] for p in m["front"] if p["strain"]<=q+1e-6),default=None)
                    for m,q in zip(models,limits,strict=True)]
            candidates=[]
            for w in by_grid[mode].keys() & by_grid[b].keys():
                values=by_grid[mode][w]+by_grid[b][w]
                if all(t<=q+1e-6 for t,q in zip(values,limits,strict=True)):
                    candidates.append((changes(w),volume(w,sizes),w))
            if None in minima:
                require(not candidates,"joint infeasibility")
                continue
            require(candidates and min(candidates)[0]==max(minima),"common direct witness")
            feasible[tag]+=1
            if tag=="fixed":
                continue
            k,low,word=min(candidates)
            least,j,small=min((v,n,w) for n,v,w in candidates)
            require(low==max(m["minimum_k" if k==m["kmin"] else "minimum_bytes"]["bytes"] for m in choices)
                    and least==max(m["minimum_bytes"]["bytes"] for m in choices),"common byte bounds")
            swaps.append(dict(case=c,mode=mode,goal=key,minimum=[k,low],traffic=[j,least],
                              words=[word,small],saved_fraction=(low-least)/low if low else 0.))
    fbnet.update(common=feasible,tradeoffs=swaps)

    material={}
    for role in ("nominal","swing"):
        wins=Counter()
        choices=Counter()
        new=0
        diagnostics={}
        for c,data in x["material"].items():
            item=data[role]
            w=item["candidate"]
            cert=x["solids"][c]["grids"][role]["linear"]
            require(w==cert["feasible"],"material witness")
            ref=item["control"]
            groups={key:[t for t in ref if t.startswith(key+"-")] for key in ("n1","n2","n3.53")}
            groups["linear"]=[t for t in ref if t.startswith("norton")]
            require(list(map(len,groups.values()))==[3,3,3,7],"material scenarios")
            new+=len(item["pool"])
            if w==item["reference"]:
                choices["self"]+=1
                continue
            def ratio(y,law):
                return max(y[t][1]/ref[t][0] for t in groups[law])
            original={law:ratio(item["pick"],law) for law in groups}
            for key,upper in original.items():
                wins[key]+=upper<1
            if max(original[law] for law in ("linear","n2","n3.53"))<1:
                choices["kept"]+=1
            else:
                candidates=[]
                for word,(span,values) in item["pool"].items():
                    require(changes(word)>=cert["upper"] and span<=cert["limit"],"material pool feasibility")
                    if max(ratio(values,key) for key in ("linear","n2","n3.53"))<1:
                        candidates.append(changes(word))
                choices["unresolved" if not candidates else
                        "same-k" if min(candidates)==changes(w) else "higher-k"]+=1
            if max(item["pick"][t][0]/ref[t][1] for t in groups["linear"])>1:
                drive={}
                for tag in ("n1-Q0","n1-Q50","n1-Q90","n2-Q90","n3.53-Q90"):
                    y,a,b=(response[tag][2]/ref[tag][2] for response in
                           (item["pick"],item["cross"]["strain"],item["cross"]["temperature"]))
                    drive[tag]=dict(chosen=y,strain_only=a,temperature_only=b,interaction=y-a-b+1)
                diagnostics[c]=drive
        diagnostic={key:{m:mean(row[key][m] for row in diagnostics.values()) for m in terms}
                    for key,terms in next(iter(diagnostics.values())).items()}
        material[role]=dict(improved=wins,actions=choices,new_candidates=new,posthoc_increases=diagnostics,
                            averages=diagnostic)
    def bill(records):
        return [sum(col) for col in zip(*records.values(),strict=True)]
    accepted,failed=map(bill,(x["settlements"],x["rejected"]))
    require(accepted[0]==3979 and failed[0]==58 and accepted[1]+failed[1]==1067550732186,
            "accounted positions and CPU costs")
    return dict(totals=totals,sources=observed,influence=influence,tests=tests,physical=physical,
                fbnet=fbnet,material=material,receipts=dict(accepted=accepted,rejected=failed))


def _align_design65(d,report,sites):
    """Join the 13 design families to independently rebuilt trials by arm, metric and budget."""
    def same(ok,key):
        if not ok:
            raise ValueError("Article and independent observations disagree: "+str(key))

    def close(x,y):
        return abs(x-y)<1e-11

    early,later=d["panels"]
    factor=d["factors"]
    groups={"sites-frontier":early["tests"],"first-decision":early["primary"],
            "later-quality":later["tests"],"later-decision":later["primary"],
            "paired-quality":d["paired"],"paired-decision":d["primary"],
            "paired-all-decision":d["posthoc"],"ablation-quality":factor["quality"],
            "ablation-decision":[dict(test=k,mean=v["mean"][0],holm_p=v["holm_p"][0])
                                 for k,v in factor["decisions"].items()],
            "two-replays":d["stored"]["tests"]}
    groups.update({arm+"-vs-external":r for arm,r in factor["controls"].items()})
    computed={"sites-frontier":sites["tests"],**report["tests"]}
    same(groups.keys()==computed.keys() and sum(map(len,groups.values()))==274,"design families")
    for name,rows in groups.items():
        lookup={(u["baseline"],u["nfe"],u["metric"]):u for u in computed[name]}
        for z in rows:
            if "test" in z:
                arm,n,metric=z["test"].split(".")
            else:
                arm=z.get("baseline","epsilon-highs")
                n=z.get("nfe",16000 if z.get("cutoff")=="at_16k" else 4000)
                metric="reach" if z["metric"]=="met" else z["metric"]
            key=(arm,int(n),metric)
            t=lookup.pop(key)
            same(close(t["mean"],z["mean"]) and t["holm_p"]==z["holm_p"] and
                 ("p" not in z or t["p"]==z["p"]),(name,key))
        same(not lookup,name)
    for label,part in (("first",early),("later",later)):
        for c,t in part["decisions"].items():
            case=report["sources"][label][c]
            same(case["k"]==t["k"],c)
            for j,budget in enumerate(("4000","16000")):
                for arm,values in t["scores"].items():
                    p=case["scores"][arm][j]
                    same(p["hits"]==t["counts"][j][arm] and all(close(p[m],y)
                         for m,y in zip(("final_hv","hv_auc","igd_plus"),values[j],strict=True)),(label,c,arm,budget))
                for arm,values in t["factors"].items():
                    p=case["scores"][arm][j]
                    z=values[budget]
                    same(z["flags"]["reach"]==[k is not None for k in p["hits"]] and
                         z["flags"]["minimum"]==[k==case["k"] for k in p["hits"]] and
                         all(close(z[k],p[k]) for k in ("final_hv","hv_auc","igd_plus","cpu_s")) and
                         all(z[k]==p["actions"].get(k,0) for k in
                             ("parents","parents_updates","separated","separated_updates","overflow","overflow_updates")),
                         (label,c,arm,budget))
    for mode,z in report["physical"]["common"].items():
        ref=d["bridge"]["summary"][mode]
        same(all(z[k]==ref[k] for k in ("certified","excluded")) and z["transfers"]==ref["total_k"] and
             z["min_slack"]==ref["min_slack"],mode)
    for case,settings in d["app"]["cases"].items():
        for mode,z in settings.items():
            trial=report["fbnet"]["cases"][case]["conditions"][mode]
            for arm,values in z["arms"].items():
                for j,n in enumerate(("4000","16000")):
                    r=trial[arm][j]
                    same(all(close(r[k],values[n][key]) for k,key in
                             (("final_hv","hv"),("hv_auc","auc"),("igd_plus","igd"))) and
                         all(r[p+"_"+k]==values[n][p+"_"+key] for p in ("p90","p95")
                             for k,key in (("reach","hit"),("minimum","min"),("joint","joint"))),(case,mode,arm,n))
    traffic={(v["case"],v["mode"],v["goal"]):v for v in report["fbnet"]["tradeoffs"]}
    for z in d["traffic"]["rows"]:
        t=traffic.pop((z["case"],z["mode"],z["goal"]))
        same(t["minimum"]==[z["minimum_k"],z["bytes_at_k_witness"]] and
             t["traffic"]==[z["k"],z["upper"]],z["case"])
    same(not traffic,"traffic")
    for role,grid in d["work"].items():
        r=report["material"][role]
        for group,n in r["improved"].items():
            same(n==sum(v[group][2]<1 for v in grid.values()),(role,group))
        for c,conditions in r["posthoc_increases"].items():
            for law,t in conditions.items():
                same(all(close(v,grid[c][law][k][1]) for k,v in t.items()),(role,c,law))


def _pulse_streams(pieces,size):
    """Decode eight signed Chebyshev streams in units of 2^-47 µε/W.

    Node j of width w uses z/d = (2j-w+1)/(w-1). Evaluate d^k T_k
    with integer recurrence, then round once, to the nearest integer.
    """
    from functools import lru_cache

    @lru_cache(None)
    def basis(width,m):
        d=max(1,width-1)
        powers=[d**i for i in range(m)]
        rows=[]
        for j in range(width):
            z=2*j-d
            terms=[1,z]
            while len(terms)<m:
                terms.append(2*z*terms[-1]-d*d*terms[-2])
            rows.append([v*p for v,p in zip(terms,reversed(powers))])
        return powers[-1],rows

    channels=[[] for _ in range(8)]
    samples=0
    for width,coeff in pieces:
        samples+=width
        if (type(width)!=int or samples>size or not 1<=len(coeff)<=min(width,24) or
                any(len(r)!=8 or any(type(x)!=int for x in r) for r in coeff)):
            raise ValueError("Invalid response polynomial")
        divisor,rows=basis(width,len(coeff))
        for stream,c in zip(channels,zip(*coeff,strict=True),strict=True):
            stream.extend((divisor//2+sum(a*b for a,b in zip(c,r,strict=True)))//divisor for r in rows)
    if samples!=size:
        raise ValueError("Incomplete impulse")
    return channels


class _ResponseCorner:
    """One periodic, sampled channel. Integrate rectangular power slots from pulse prefixes."""
    def __init__(self,pulses,slots,compute,transfer):
        from itertools import accumulate
        self.n=len(pulses[0])
        self.sums=[list(accumulate(p+p,initial=0)) for p in pulses]
        self.slots=slots
        self.compute=compute
        self.transfer=transfer

    def cut(self,hi,lo):
        # Prefix at n+1+t-u includes lag t-u. This also handles the wrap.
        n=self.n
        def price(chip,start,end):
            p=self.sums[chip]
            a,b=n+1-start,n+1-end
            return (p[hi+a]-p[hi+b])-(p[lo+a]-p[lo+b])
        costs=[]
        for t,u,v in self.slots:
            a=self.compute*price(0,u,v)
            b=self.compute*price(1,u,v)
            costs.append((a,b+self.transfer*price(1,t,u),a+self.transfer*price(0,t,u),b))
        return costs

    def span(self,word):
        # Constant idle power cancels in a phase difference. The incoming
        # chip alone pays for a migration, including on the cyclic first edge.
        events=[]
        for i,(t,u,v) in enumerate(self.slots):
            p=self.sums[word[i]=="B"]
            events.append((p,u,v,self.compute))
            if word[i]!=word[i-1]:
                events.append((p,t,u,self.transfer))
        y=[0]*self.n
        for p,u,v,w in events:
            a,b=self.n+1-u,self.n+1-v
            for j in range(self.n):
                y[j]+=w*(p[j+a]-p[j+b])
        high,low=max(y),min(y)
        return high-low,y.index(high),y.index(low)


def _exclude_ring(cuts,n,budget,*,used=None):
    """Cover the ring with exact integer inequalities. Return a surviving word, if any.

    Each cut is (rhs, costs) with four edge costs AA, AB, BA, BB per task.
    For a prefix ending on p and m remaining switches the cheapest suffix of
    *each cut separately* bounds every completion. Different cheapest words
    are fine. A single bound above its rhs rejects the entire subtree.
    """
    from functools import lru_cache
    from math import comb
    if type(budget)!=int or not 0<=budget<=n or budget%2 or not cuts:
        raise ValueError("Missing cuts or invalid cyclic budget")
    # Pack nonnegative bound increases into disjoint integer lanes. Before
    # overflow, a lane's high bit denotes a strict violation, never equality.
    scale=max(abs(rhs)+sum(max(map(abs,t)) for t in costs) for rhs,costs in cuts)
    width=(scale.bit_length()+8)//8
    bits=width*8
    sign=1<<(bits-1)
    high=int.from_bytes(sign.to_bytes(width,"little")*len(cuts),"little")
    def pack(values):
        return int.from_bytes(b"".join(v.to_bytes(width,"little") for v in values),"little")
    rhs=tuple(r for r,_ in cuts)
    total=2*sum(comb(n,k) for k in range(0,budget+1,2))
    nodes=leaves=0
    for last in (0,1):
        @lru_cache(None)
        def population(i,p,m):
            # l remaining flips give C(n-i,l) completions of the required parity.
            return sum(comb(n-i,l) for l in range(p!=last,min(m,n-i)+1,2))

        @lru_cache(None)
        def state(i,p,m):
            if i==n:
                return (0,)*len(cuts),()
            alternatives=[]
            for b in (0,1):
                rest=m-(p!=b)
                if rest<(b!=last) or i+1==n and b!=last:
                    continue
                suffix=state(i+1,b,rest)[0]
                costs=tuple(v+edges[i][2*p+b] for v,(_,edges) in zip(suffix,cuts,strict=True))
                alternatives.append((b,rest,costs))
            floor=tuple(map(min,zip(*(x[2] for x in alternatives),strict=True)))
            steps=tuple((b,rest,pack(x-y for x,y in zip(costs,floor,strict=True)))
                        for b,rest,costs in alternatives)
            return floor,steps

        def visit(i,p,m,bound):
            nonlocal nodes,leaves
            nodes+=1
            violations=bound & high
            if violations:
                if used is not None:
                    # One strict inequality suffices to justify this entire prefix.
                    used.add((violations.bit_length()-1)//bits)
                leaves+=population(i,p,m)
                return None
            if i==n:
                return ""
            for b,rest,delta in state(i,p,m)[1]:
                word=visit(i+1,b,rest,bound+delta)
                if word is not None:
                    return "AB"[b]+word
            return None

        first=state(0,last,budget)[0]
        bound=pack(sign-1+x-r for x,r in zip(first,rhs,strict=True))
        survivor=visit(0,last,budget,bound)
        state.cache_clear()
        if survivor is not None:
            return survivor,dict(nodes=nodes,covered=leaves,domain=total)
    if leaves!=total:
        raise ValueError("Incomplete cyclic exclusion")
    return None,dict(nodes=nodes,covered=leaves,domain=total)


def _star14_grids(*,spatial=False):
    # Generation order fixes the channel indices, independently of JSON key order.
    d={q+"/"+g:steps for q in ("Q1","Q2") for g,steps in
            (("nominal",2560),("swing",2560),("space",2560),("time",5120),("joint",5120))}
    if spatial:
        d.update({q+"/"+g:2560 for q in ("Q1","Q2") for g in ("nomspace","nomthird","third")})
    return d


def _verify_star14(data,calendars,legacy,*,selected=None,spatial=False,case="wf-star-fresh-14-48",subset="both"):
    """Verify the revised joint bracket directly in each native grid."""
    from fractions import Fraction
    from math import ceil
    config=calendars[case]
    trace=config["trace"]
    windows=_service_ticks(trace)
    if (config["panel"]!="held" or config["cap"]!=24 or
            (trace["compute_extra_W"],trace["setup_energy_mJ"],trace["idle_W_per_chip"])!=(3.5,.03,.15)
            or set(trace)!={"compute_ms","releases_ms","deadlines_ms","period_ms","setup_slot_ms",
                            "compute_extra_W","setup_energy_mJ","idle_W_per_chip"}):
        raise ValueError("Different STAR power or transfer budget")
    claim=data["claim"]
    if subset!="both":
        if subset not in ("nominal","swing") or case!="wf-star-fresh-12-48" or spatial:
            raise ValueError("Unknown joint certificate")
        w=data["words"][subset]
        claim=dict(lower=8,upper=8,closed=True,word=w,scores=None)
    low,high,word=claim["lower"],claim["upper"],claim["word"]
    ceiling=26 if high is None else high
    if (type(low)!=int or type(ceiling)!=int or low%2 or ceiling%2 or
            not 0<=low<=ceiling<=26 or claim["closed"] is not (low==ceiling)):
        raise ValueError("Invalid joint bracket")
    if high is None:
        if word is not None or claim["scores"] or "sample" in data:
            raise ValueError("Missing upper bound carries a witness")
    elif (high>24 or not isinstance(word,str) or len(word)!=48 or not set(word)<={"A","B"} or
          sum(t!=word[i-1] for i,t in enumerate(word))!=high):
        raise ValueError("Different assignment or cyclic transfer count")

    names=_star14_grids(spatial=spatial)
    if set(data["pulses"])!=set(names) or word and subset=="both" and set(claim["scores"])!=set(names):
        raise ValueError("Missing response channel")
    sample=data.get("sample")
    if word and subset=="both":
        if (not sample or sample["case"]!=case or sample["candidate"]!="interior:"+word or
                sample["role"]!="swing" or sample["scale"]!=6 or sample["grid"]!=[640,.425,.25] or
                sample["switches"]!=high or len(sample["tensor"])!=6 or not sample["peak_K"]>0):
            raise ValueError("Direct replay and joint certificate must use the same STAR assignment")
        energy=(2*640*trace["idle_W_per_chip"]*6+320*trace["compute_extra_W"]*6+
                high*trace["setup_energy_mJ"])*.001
        if not abs(energy-sample["energy_J"])<=1e-8:
            raise ValueError("Inconsistent direct energy")
    # Freeze the physical specification using the original zero and anchor
    # values. The revised responses never enter the threshold calculation.
    anchors=legacy["solids"][case]["anchors"]
    limits={}
    for g in names:
        a=anchors["nominal" if "/nom" in g else "swing"]
        jlim=a["zero"]-.9*(a["zero"]-a["observed"])
        if data["pulses"][g]["threshold"]!=jlim:
            raise ValueError("Changed absolute strain limit")
        limits[g]=Fraction(jlim)+Fraction(1,10**6)
    def chosen(g):
        return subset=="both" or ("/nom" in g)==(subset=="nominal")
    unit=100*(1<<47)  # centiwatts times fixed-point pulse samples
    guard=Fraction(1,10**7)
    minimum=min(t for g,t in limits.items() if chosen(g))
    rows={}
    channels=[]
    scores={}
    constraints={}
    for g in names:
        # Nominal: 0.25 ms/tick. Swing: 1 ms/tick and sixfold compute
        # power. The transfer still dissipates 0.03 mJ per change.
        nominal="/nom" in g
        size=names[g]
        repeat=size//640
        levels=(350,12) if nominal else (2100,3)
        slots=[tuple(repeat*t for t in slot) for slot in windows]
        if not chosen(g):
            channels.extend([None]*8)
            continue
        a,b=(_pulse_streams(x,size) for x in data["pulses"][g]["chips"])
        factor=minimum/limits[g]
        # The two independent signed bounds are rounded outwards. Discrete
        # impulse fit and fixed-point rounding together cost < 1e-7 µε.
        watts=Fraction(repeat*(320*levels[0]+48*levels[1]),100)
        error=2*watts*(Fraction(16,10**14)+Fraction(1,1<<48))
        if error>=guard:
            raise ValueError("Insufficient arithmetic margin")
        rhs=ceil((limits[g]+guard/factor)*unit)
        constraints[g]=dict(jlim=data["pulses"][g]["threshold"],limit=float(limits[g]),factor=float(factor),
                            native_steps=size,error_bound=float(error),outer_rhs=rhs)
        corners=[]
        for p,q in zip(a,b,strict=True):
            ch=_ResponseCorner((p,q),slots,*levels)
            channels.append((ch,rhs))
            if word:
                corners.append(ch.span(word))
        if word:
            amplitude=max(t[0] for t in corners)
            peak=Fraction(amplitude,unit)
            raw=claim["scores"][g] if subset=="both" else float(peak)
            if (not 0<=raw or abs(float(peak)-raw)>float(error) or peak+error>limits[g]
                    or Fraction(raw)*factor+guard>minimum):
                raise ValueError("Mismatch in "+g+" strain or acceptance")
            j=next(i for i,t in enumerate(corners) if t[0]==amplitude)
            scores[g]=dict(response=float(peak),slack=float(limits[g]-peak),reported=raw,
                           scaled_slack=float(minimum-peak*factor),corner=j,
                           peak=corners[j][1],valley=corners[j][2])
            if subset=="both" and g.endswith("/swing"):
                spans=sample["per_corner_range" if g=="Q1/swing" else "quadratic_range"]
                delta=[abs(float(p)/unit-direct) for (p,_,_),direct in zip(corners,spans,strict=True)]
                if not all(d<=1e-6 for d in delta):
                    raise ValueError("Recorded direct ranges differ from the reconstructed impulses")
                scores[g].update(direct=spans,direct_max_error=max(delta))
                if g=="Q1/swing" and "peak_valley" in sample:
                    phase=sample["peak_valley"]
                    if (len(phase)!=8 or any(len(pair)!=2 or any(type(t)!=int or not 0<=t<size for t in pair)
                                             for pair in phase)):
                        raise ValueError("Invalid direct extrema")
                    scores[g].update(phase_matches=sum([u,v]==pair for (_,u,v),pair in zip(corners,phase,strict=True)))
            for k,(_,u,v) in enumerate(corners):
                if u!=v:
                    rows[len(channels)-8+k,u,v]=None

    def add(key):
        j,u,v=key
        if type(j)==int and 0<=j<len(channels) and channels[j] is None:
            return
        if (any(type(t)!=int for t in key) or not 0<=j<len(channels) or
                not 0<=min(u,v)<max(u,v)<channels[j][0].n):
            raise ValueError("Invalid native support")
        ch,rhs=channels[j]
        edges=ch.cut(u,v)
        if sum(max(edge) for edge in edges)>rhs:
            cuts[key]=(rhs,edges)

    cuts={}
    for point in data["support"]:
        add(tuple(point))
    for key in rows:
        if key not in cuts:
            add(key)
    # A proposed support is just an index. Its integer coefficients above
    # always come from the pulses. A word escaping this relaxation triggers
    # a direct range check and a new support, never an assumed exclusion.
    cover=dict(covered=0,domain=0,nodes=0)
    if low:
        for _ in range(513):
            if cuts:
                used=set() if selected is not None else None
                survivor,cover=_exclude_ring(list(cuts.values()),48,low-2,used=used)
                if survivor is None:
                    if selected is not None:
                        selected.extend(key for i,key in enumerate(cuts) if i in used and key not in rows)
                    break
            else:
                survivor="A"*48
            for j,row in enumerate(channels):
                if row is None:
                    continue
                ch,rhs=row
                amplitude,u,v=ch.span(survivor)
                if amplitude>rhs:
                    add((j,u,v))
                    break
            else:
                raise ValueError("Unexcluded assignment below the reported lower bound: "+survivor)
        else:
            raise ValueError("More native supports needed for joint exclusion")
    state="open" if low!=ceiling else "infeasible" if high is None else "certified"
    return dict(case=case,lower=low,upper=high,outcome=state,word=word,responses=scores,
                domains=constraints,scaled_limit=float(minimum),scaled_guard=float(guard),units_per_ue=unit,
                exclusion=dict(**cover,through=low-2 if low else None,cuts=len(cuts)))


def _star14_result(report):
    """Different valid supports must yield the same responses and domain coverage."""
    return report | {"exclusion":{k:report["exclusion"][k] for k in ("through","covered","domain")}}


def _verify_star12(item,previous,cases,followup):
    case="wf-star-fresh-12-48"
    def rebuild(which):
        pulses={}
        for label,p in previous["pulses"].items():
            role="nominal" if "/nom" in label else "swing"
            ref=followup["solids"][case]["anchors"][role]
            # The two archived observations are the original specification, before acceptance tolerance.
            threshold=ref["zero"]-.9*(ref["zero"]-ref["observed"])
            pulses[label]=dict(chips=p["chips"],threshold=threshold)
        return _verify_star14(dict(item,pulses=pulses),cases,followup,case=case,subset=which)
    return {name:rebuild(name) for name in ("nominal","swing","both")}


def _revision_tests(units,primary,controls,metrics,*,sources=False):
    """Two-sided exact paired test. Enumerate signs over whole studies or networks."""
    from statistics import mean
    rows=[]
    for ctrl in controls:
        for metric in metrics:
            d={c:mean(t[primary][metric]-t[ctrl][metric] for t in items) for c,items in units.items()}
            ratios=[float(x).as_integer_ratio() for x in d.values()]
            u,v=(1e-12).as_integer_ratio()
            base=max(v,*(q for _,q in ratios))
            integer=[a*(base//q) for a,q in ratios]
            threshold=abs(sum(integer))-u*(base//v)
            scores=[0]
            for x in integer:
                scores=[s+v for s in scores for v in (-x,x)]
            p=min(1.,2*sum(s>=threshold for s in scores)/len(scores))
            wins=sum(z>1e-12 for z in d.values())
            losses=sum(z< -1e-12 for z in d.values())
            item=dict(test=ctrl+"."+metric,case_effects=d,p=p,mean=mean(d.values()),wins=wins,
                      ties=len(d)-wins-losses,losses=losses,missing_pairs=0)
            if sources:
                groups={}
                for case,value in d.items():
                    family=case.split("-")[1]
                    groups.setdefault("sarek" if family in ("somatic","germline") else family,[]).append(value)
                if {k:len(v) for k,v in groups.items()}!={"sarek":9,"star":6,"rasflow":1}:
                    raise ValueError("Changed workflow composition")
                item["family_means"]={k:mean(v) for k,v in groups.items()}
                item["family_balanced"]=mean(item["family_means"].values())
                item["leave_one_family_out"]={k:mean(x for other,y in groups.items() if other!=k for x in y)
                                            for k in groups}
            rows.append(item)
    last=0.
    for i,row in enumerate(sorted(rows,key=lambda t:t["p"])):
        last=min(1.,max(last,(len(rows)-i)*row["p"]))
        row.update(holm_p=last,superior=row["mean"]>0 and last<=.05)
    return rows


def _measure_word(word,volume=None):
    n=48 if volume is None else len(volume)
    if len(word)!=n or not set(word)<={"A","B"} or volume is not None and word[0]+word[-1]!="AA":
        raise ValueError("Wrong schedule length, alphabet or controller placement")
    changed=[i for i,b in enumerate(word) if word[i-1]!=b]
    k=len(changed)
    if volume is None and k>24:
        raise ValueError("Exceeded 24 migrations")
    return k,0 if volume is None else sum(volume[i] for i in changed)


def _measure_front(trial,volume=None):
    """Decode the accepted mask-response pairs. Recompute k and charged bytes independently."""
    from base64 import b64decode
    from struct import iter_unpack
    if trial["nfe"]!=4000 or not 0<=trial["max_gap"]<=1e-7 or trial["cpu_ns"]<=0:
        raise ValueError("Non-matching 4K trial")
    n=48 if volume is None else len(volume)
    points=[]
    for u,y in iter_unpack("<Qd" if volume is None else "<Id",b64decode(trial["sky"],validate=True)):
        if u>=1<<n or not 0<y<1e8:
            raise ValueError("Invalid assignment or range")
        word="".join("AB"[(u>>i)&1] for i in range(n))
        k,b=_measure_word(word,volume)
        if any(t<=k and v<=b for t,v,_,_ in points):
            raise ValueError("Dominated skyline point")
        points.append((k,b,y,word))
    if (not points or min(z[0] for z in points)!=0 or len(set(t[3] for t in points))!=len(points)
            or points!=sorted(points,key=lambda t:(t[2],t[0],t[1]))):
        raise ValueError("Missing anchor or unordered skyline")
    return sorted(points)


def _revision_search(data,legacy):
    """Price both the 4K direct front and the original two nominations on the same Q1 grid."""
    from statistics import mean
    arms=("direct","unpriced","one-parent","nsga-direct")
    cases={}
    active=0
    if set(data["solids"])!=set(legacy["solids"]) or len(data["solids"])!=16:
        raise ValueError("Missing held-out execution")
    for case,block in data["solids"].items():
        model=block["grids"]["Q1/swing"]
        target=model["threshold"]+1e-6
        kmin=model["upper"]
        active+=10*(kmin is not None)
        anchor=min(model["zero"])
        old=legacy["solids"][case]
        archive=[(_measure_word(w)[0],w,y,t) for (w,y,_),t in zip(old["projected"],block["replay"],strict=True)]
        rows=cases[case]=[]
        if not model["closed"] or [r["seed"] for r in block["runs"]]!=list(range(7101,7111)):
            raise ValueError("Missing target or paired seed")
        for run,front in zip(block["runs"],old["fronts"]["full"],strict=True):
            points=sorted(archive[i] for i in front[0])
            if points[0][0] or len(set(front[0]))!=len(points) or any(abs(p[3]-target)<=1e-7 for p in points):
                raise ValueError("Invalid two-replay pool")
            best=min(points,key=lambda p:p[2])
            cutoff=points[0][2]-.9*(points[0][2]-best[2])+1e-6
            first=next(p for p in points if p[2]<=cutoff)
            final=first if first[3]<=target else best
            offered=min((p[0] for p in points if p[3]<=target),default=None)
            if offered is not None and (kmin is None or offered<kmin):
                raise ValueError("Archive contradicts the certified bracket")
            row=dict(replay=dict(reach=int(final[3]<=target),minimum=int(final[3]<=target and final[0]==kmin)),
                     pool=dict(reach=int(offered is not None),minimum=int(offered is not None and offered==kmin)))
            if set(run["arms"])!=set(arms):
                raise ValueError("Missing direct search arm")
            for arm,t in run["arms"].items():
                sky=_measure_front(t)
                if (abs(sky[0][2]-anchor)>1e-7 or any(abs(p[2]-target)<=1e-7 for p in sky) or
                        (t["quoted"]>0)!=(arm in ("direct","one-parent")) or
                        (t["crossed"]>0)!=(arm in ("direct","unpriced"))):
                    raise ValueError("Different anchor, unresolved limit or inactive component")
                area=0.
                top=0.
                for j,(k,_,y,w) in enumerate(sky):
                    top=max(top,1.1-y/anchor)
                    stop=1.1 if j+1==len(sky) else sky[j+1][0]/24
                    area+=(stop-k/24)*top
                k,_,y,w=next((p for p in sky if p[2]<=target),(None,)*4)
                if k is not None and (kmin is None or k<kmin):
                    raise ValueError("Skyline contradicts the certified bracket")
                row[arm]=dict(k=k,word=w,y=y,hv=area,reach=int(k is not None),minimum=int(k is not None and k==kmin),
                              time=t["cpu_ns"]*1e-9,quotes=t["quoted"],crossed=t["crossed"])
            rows.append(row)
    metrics=("reach","minimum")
    totals={}
    for arm in (*arms,"replay","pool"):
        records=[z[arm] for tracks in cases.values() for z in tracks]
        totals[arm]={k:sum(r[k] for r in records) for k in metrics}
        if arm in arms:
            totals[arm].update(cpu=sum(r["time"] for r in records),hv=mean(r["hv"] for r in records),
                               quotes=sum(r["quotes"] for r in records),crossed=sum(r["crossed"] for r in records))
    return dict(cases=cases,totals=totals,denominator=160,active=active,
        primary=_revision_tests(cases,"direct",["replay"],metrics,sources=True),
        secondary=_revision_tests(cases,"direct",arms[1:],metrics+("hv",),sources=True))


def _revision_network(data,legacy):
    """Derive the cost frontier and query it in each direction at both response limits."""
    from math import comb
    arms=("joint","count","unpriced","affine","local","nsga2","nsga3d","sample")
    observations={}
    faces={}
    cpu={m:0. for m in arms}
    active={}
    if len(data["networks"])!=3 or set(data["networks"])!=set(legacy["chains"]) or len(legacy["specs"])!=6:
        raise ValueError("Missing application or scenario")
    for case,block in data["networks"].items():
        ops=[legacy["operators"][i] for i in legacy["chains"][case]]
        n=len(ops)
        observations[case]={}
        faces[case]={}
        if set(block["runs"])!=set(legacy["specs"]):
            raise ValueError("Changed FBNet profiles")
        for mode,runs in block["runs"].items():
            volume=[0]+[o[1]*legacy["specs"][mode][2] for o in ops[:-1]]
            model=block["models"]["Q1/"+mode]
            layer=model["layers"]
            if (model["counts"]!=[0 if k%2 else comb(n-1,k) for k in range(n)] or
                    [_measure_word(w,volume)[0] for w,y in layer]!=list(range(0,n,2)) or
                    [r["seed"] for r in runs]!=list(range(7101,7111))):
                raise ValueError("Missing FBNet layer or paired trial")
            faces[case][mode]={}
            observations[case][mode]={}
            zero=layer[0][1]
            minima=min(y for _,y in layer)
            skylines=[]
            for run in runs:
                if set(run["arms"])!=set(arms):
                    raise ValueError("Missing 4K comparator")
                points={}
                for method,trial in run["arms"].items():
                    cpu[method]+=trial["cpu_ns"]*1e-9
                    info=trial.get("activation")
                    if info is not None:
                        calls,priced,changed=info
                        if method!="joint" or not 0<=priced<=calls==2*trial["quoted"] or not 0<=changed<=4000:
                            raise ValueError("Inconsistent byte-order diagnostics")
                        active[case+"/"+mode+"/"+str(run["seed"])]=info
                    sky=_measure_front(trial,volume)
                    if (abs(sky[0][2]-zero)>1e-7 or any(y+1e-7<layer[k//2][1] for k,b,y,w in sky)):
                        raise ValueError("Changed initial word or invalid cost layer")
                    points[method]=sky
                skylines.append(points)
            for key,fraction in (("p90",.90),("p95",.95)):
                target=zero-fraction*(zero-minima)+1e-6
                necessary=[j*2 for j,(_,y) in enumerate(layer) if y<=target]
                ref=[]
                actual=[]
                for word,value in model["feasible"][key]:
                    k,b=_measure_word(word,volume)
                    actual.append(k)
                    if value>target or value+1e-7<layer[k//2][1]:
                        raise ValueError("Unattainable reference cost")
                    if not ref or b<ref[-1][1]:
                        ref.append([k,b])
                if actual!=necessary or not ref:
                    raise ValueError("Incomplete constrained reference")
                faces[case][mode][key]=ref
                trials=observations[case][mode][key]=[]
                for run in skylines:
                    trial={}
                    for method,points in run.items():
                        ok={(k,b) for k,b,y,_ in points if y<=target}
                        if (any(abs(y-target)<=1e-7 for _,_,y,_ in points) or
                                any(not any(t<=k and u<=b for t,u in ref) for k,b in ok)):
                            raise ValueError("Unresolved or contradictory demand")
                        by_count=[min((b for k,b in ok if k<=q),default=None) for q,_ in ref]
                        by_bytes=[min((k for k,b in ok if b<=q),default=None) for _,q in ref]
                        hit=sum((k,b) in ok for k,b in ref)
                        if (hit!=sum(b==by_count[i] for i,(_,b) in enumerate(ref)) or
                                hit!=sum(k==by_bytes[i] for i,(k,_) in enumerate(ref))):
                            raise ValueError("Dual cost queries disagree")
                        k,b=ref[0][0],ref[-1][1]
                        first=any(u==k for u,v in ok)
                        least=any(v==b for u,v in ok)
                        trial[method]=dict(count=int(first),global_bytes=int(least),lex=int(by_count[0]==ref[0][1]),
                            reach=int(bool(ok)),hits=hit,total=len(ref),complete=int(hit==len(ref)),
                            simultaneous=int(first and least),both_at_one=int((k,b) in ok),
                            by_count=by_count,by_bytes=by_bytes)
                    trials.append(trial)
    summaries={}
    costs=("count","lex","global_bytes")
    metrics=costs+("reach","hits","total","complete","simultaneous","both_at_one")
    for mode in (*legacy["specs"],"all"):
        for key in ("p90","p95"):
            units={c:[row for g,runs in sets.items() if mode=="all" or g==mode for row in runs[key]]
                   for c,sets in observations.items()}
            block=summaries[mode+"/"+key]=dict(denominator=sum(map(len,units.values())),
              totals={m:{z:sum(row[m][z] for rows in units.values() for row in rows) for z in metrics} for m in arms})
            if mode=="base" and key=="p95":
                block.update(primary=_revision_tests(units,"joint",["affine"],costs),
                    secondary=_revision_tests(units,"joint",[a for a in arms if a not in ("affine","joint")],costs))
    return dict(cost_pairs=faces,cpu=cpu,activation=active,observations=observations,summaries=summaries)


def _revision_material(data):
    """Preserve condition-wise bounds before the worst-case and paired-factor contrasts."""
    from statistics import mean
    laws={n:[n+"-Q"+q for q in ("0","50","90")] for n in ("n1","n2","n3.53")}
    laws["linear"]=[m+"-service-Q"+q for m in ("norton","norton-kelvin") for q in ("0","50","90")]
    laws["linear"].append("norton-kelvin-service-Q50-K50")
    keys=[k for v in laws.values() for k in v]
    def analyze(values,terms):
        def ratio(label):
            return [max(values[label][k][i]/values["control"][k][2-i] for k in terms) for i in range(3)]
        a,b,y=map(ratio,("strain","temperature","pick"))
        strain=[(a[i]-1+y[i]-b[2-i])/2 for i in range(3)]
        heat=[(b[i]-1+y[i]-a[2-i])/2 for i in range(3)]
        interaction=[y[i]-a[2-i]-b[2-i]+1 for i in range(3)]
        if abs(strain[1]+heat[1]+1-y[1])>1e-11:
            raise ValueError("Lost factorial balance")
        return dict(chosen=y,strain_only=a,temperature_only=b,strain=strain,temperature=heat,interaction=interaction)
    results={}
    for role in ("nominal","swing"):
        items=data["material"][role]
        excluded=sorted((c for c,z in data["solids"].items() if z["grids"]["Q1/"+role]["upper"] is None),
                        key=lambda c:int(c.split("-")[-2]))
        if set(items)!=set(data["solids"])-set(excluded):
            raise ValueError("Unmatched material assignments")
        cases={}
        for c,entry in items.items():
            model=data["solids"][c]["grids"]["Q1/"+role]
            obs=entry["observed"]
            if (entry["candidate"]!=model["feasible"] or _measure_word(entry["reference"])[0] or
                    entry["switches"]!=model["upper"] or abs(obs["pick"]["span"]-model["achieved"])>1e-7 or
                    entry["strain_error"]>1e-6 or max(entry["field_error"])>1e-6):
                raise ValueError("Mismatched assignment or local motion")
            values=entry["work"]
            if (set(values)!={"pick","control","strain","temperature"} or
                    any(set(t)!=set(keys) or any(not 0<lo<=x<=hi for lo,x,hi in t.values()) for t in values.values())):
                raise ValueError("Incomplete work intervals")
            cases[c]={k:v for k,v in entry.items() if k!="work"}
            cases[c].update(groups={k:analyze(values,v) for k,v in laws.items()},
                            conditions={k:analyze(values,[k]) for k in keys})
        summary={}
        for key in [*keys,*laws]:
            parts=summary[key]={}
            records=[z["groups" if key in laws else "conditions"][key] for z in cases.values()]
            for label in records[0]:
                base=int(label in ("chosen","strain_only","temperature_only"))
                bands=[z[label] for z in records]
                parts[label]=dict(mean=mean(z[1] for z in bands),interval=[mean(z[i] for z in bands) for i in (0,2)],
                    lower=sum(z[2]<base for z in bands),higher=sum(z[0]>base for z in bands))
        results[role]=dict(cases=cases,excluded=excluded,summary=summary)
    return results


def _revision_physics(data,legacy):
    """Join single-grid, refinement and joint checks by actual assignment and grid."""
    from collections import Counter
    from itertools import combinations
    from math import comb
    from statistics import median
    groups={}
    shifts=[]
    swapped=[]
    records={}
    waves=data["waves"]
    if len(waves)!=564:
        raise ValueError("Incomplete waveform panel")
    for r in waves:
        layout,word=r["candidate"].split(":")
        c,g=r["case"],r["role"]
        q1,q2=r["q1"],r["q2"]
        n=int(c.rsplit("-",1)[1])
        if (layout!="interior" or g not in ("nominal","swing") or (c,g,word) in records or
                len(word)!=n or n not in (48,56,64) or not set(word)<={"A","B"} or
                sum(b!=word[i-1] for i,b in enumerate(word))!=r["k"] or
                len(q1)!=8 or len(q2)!=8 or min(q1+q2)<=0 or
                r["maximum"]!=q1.index(max(q1)) or not 0<=r["predicted"]<8 or len(r["peak_valley"])!=8 or
                any(not 0<=min(a,b)<max(a,b)<2560 for a,b in r["peak_valley"]) or
                max(r["trace_error"],r["quadratic_error"],r["rms"])>1e-6 or r["rounding_budget"]>1e-7):
            raise ValueError("Waveform identity, peak, corner or error mismatch")
        a,b=max(q1),max(q2)
        groups.setdefault((c,g),[]).append((a,b))
        records[c,g,word]=[a,b]
        shifts.append(100*(1-b/a))
        if q1.index(a)!=q2.index(b):
            swapped.append([c,g,r["position"],q1.index(a),q2.index(b)])
    pairs=ties=same=0
    for rows in groups.values():
        for (a,b),(x,y) in combinations(rows,2):
            pairs+=1
            ties+=max(abs(a-x),abs(b-y))<=1e-6
            same+=(a-x)*(b-y)>0 and min(abs(a-x),abs(b-y))>1e-6
    alignment=dict(pairs=pairs,ties=ties,same=same,changed=swapped,n_lower=sum(y>0 for y in shifts),
                   percentage=[min(shifts),median(shifts),max(shifts)],
                   checks={k:max(t[k] for t in waves) for k in ("trace_error","quadratic_error","rounding_budget","rms")})
    claims={}
    counts=Counter()
    def record(c,label,w,y,limit,accept,which):
        q,g=label.split("/")
        index=int(q[-1])-1
        prior=claims.setdefault((c,g,w),{}).setdefault(index,(y,limit,accept))
        if abs(prior[0]-y)>1e-7 or prior[1:]!=(limit,accept) or (y+1e-7<=limit)!=accept:
            raise ValueError("Different labels for the same native assignment")
        counts[which]+=1
    def bracket(item,w):
        lo,hi=item["lower"],item["upper"]
        ceiling=26 if hi is None else hi
        if (type(lo)!=int or type(ceiling)!=int or lo%2 or ceiling%2 or not 0<=lo<=ceiling<=26 or
                item["closed"]!=(lo==ceiling) or (hi is None)!=(w is None) or
                w is not None and _measure_word(w)[0]!=hi):
            raise ValueError("Malformed physical bracket")
    totals={g:Counter() for g in ("both","refinement")}
    for c,s in data["solids"].items():
        if set(s["grids"])!=set(_star14_grids()) or set(s["common"])!=set(totals):
            raise ValueError("Incomplete order, load or grid")
        limits={}
        for name,z in s["grids"].items():
            role="nominal" if name.endswith("/nominal") else "swing"
            a=legacy["solids"][c]["anchors"][role]
            if z["threshold"]!=a["zero"]-.9*(a["zero"]-a["observed"]) or not z["closed"]:
                raise ValueError("Original absolute threshold or lower bound changed")
            limits[name]=z["threshold"]+1e-6
            w=z["feasible"]
            bracket(z,w)
            if w is not None:
                record(c,name,w,z["achieved"],limits[name],True,"single")
            else:
                y=min(z["zero"])
                record(c,name,"AB"[z["zero"].index(y)]*48,y,limits[name],False,"excluded")
        for key,z in s["common"].items():
            w=z["word"]
            bracket(z,w)
            if "layer" in z:
                k=z["layer"]["k"]
                parts=sorted(z["layer"]["parts"],key=lambda p:p["partition"])
                if len(parts)!=16 or sum(t["cover"] for t in parts)!=2*comb(48,k):
                    raise ValueError("Incomplete partition denominator")
                for j,t in enumerate(parts):
                    ways=[1]+[0]*k
                    for b in range(4):
                        parity=((j>>b)^(j>>((b-1)%4)))&1
                        ways=[sum(ways[m-h]*comb(12,h) for h in range(parity,min(m,12)+1,2)) for m in range(k+1)]
                    if (j!=t["partition"] or ways[k]!=t["cover"] or (t["outcome"]=="empty")!=(ways[k]==0)
                            or z["lower"]>k and t["outcome"] not in ("excluded","empty")):
                        raise ValueError("Partition does not certify its stated layer")
            scope={k for k in limits if key=="both" or not k.endswith("/nominal")}
            totals[key]["open" if not z["closed"] else "excluded" if w is None else "certified"]+=1
            if w is not None:
                if set(z["scores"])!=scope or max(s["grids"][k]["lower"] for k in scope)>z["upper"]:
                    raise ValueError("Contradictory joint witness")
                totals[key]["transfers"]+=z["upper"]
                for name,y in z["scores"].items():
                    record(c,name,w,y,limits[name],True,key)
            elif z["scores"]:
                raise ValueError("Unexpected joint responses")
    result=dict(alignment=alignment,common={k:dict(t) for k,t in totals.items()})
    if "native" in data:
        todo=claims.copy()
        errors=[]
        sources=Counter()
        for p in data["native"]:
            key=p["case"],p["role"],p["word"]
            if key not in todo or len(p["pair"])!=2 or (p["source"]=="history" and p["pair"]!=records[key]):
                raise ValueError("Duplicate or unmatched native verification")
            for index,(y,t,accept) in todo.pop(key).items():
                value=p["pair"][index]
                errors.append(abs(value-y))
                if errors[-1]>1e-7 or (value<=t)!=accept:
                    raise ValueError("Native verification conflicts with the projected response")
            sources[p["source"]]+=1
        if todo:
            raise ValueError("Unverified native assignment")
        result["native"]=dict(unique=len(claims),counts=dict(counts),sources=dict(sources),maximum_error=max(errors))
    return result


def _revision_results(data,legacy):
    """Replay the experimental units. Search and hindsight scoring are independent."""
    search=_revision_search(data,legacy)
    network=_revision_network(data,legacy)
    physics=_revision_physics(data,legacy)
    material=_revision_material(data)
    if "application" in data:
        seen=set()
        worst=0.
        for t in data["application"]:
            case,mode,word=t["case"],t["mode"],t["word"]
            family={"joint":"base","fastfine":"fast"}.get(mode,mode)
            sizes=[0]+[legacy["operators"][i][1]*legacy["specs"][family][2] for i in legacy["chains"][case][:-1]]
            key=(case,mode,word)
            if key in seen or _measure_word(word,sizes)!=(t["k"],t["volume"]):
                raise ValueError("Wrong controller, bytes, or repeated direct solve")
            seen.add(key)
            for q,score in (("Q1",t["score"]),("Q2",t["quadratic"])):
                model=data["networks"][case]["models"][q+"/"+mode]
                if score+1e-7<model["layers"][t["k"]//2][1]:
                    raise ValueError("Direct response conflicts with a layer minimum")
                for candidate,y in model["layers"]+model["feasible"]["p90"]+model["feasible"]["p95"]:
                    if candidate==word:
                        worst=max(worst,abs(y-score))
            worst=max(worst,t["error"],t["error2"])
        if len(seen)!=107 or worst>1e-7:
            raise ValueError("Application response count or residual changed")
        network["direct"]=dict(unique=len(seen),maximum_error=worst)
    return dict(search=search,network=network,physics=physics,material=material)



def load(path):
    raw = (ROOT / path).read_bytes()
    return json.loads(lzma.decompress(raw) if path.endswith(".xz") else raw)


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    revised = (ROOT/"evaluation/revision.json.xz").is_file()
    a.check(len(entries)==36+int(revised), "Different release inventory")
    seen = set()
    for line in entries:
        expected, path = line.split("  ", 1)
        a.check(path not in seen and len(expected)==64, "Invalid manifest")
        seen.add(path)
        source = (ROOT / path).resolve()
        a.check(source.is_file() and source.is_relative_to(ROOT), "Missing artifact: " + path)
        a.check(hashlib.sha256(source.read_bytes()).hexdigest() == expected, "Changed file: " + path)
    a.check(("evaluation/revision.json.xz" in seen)==revised, "Missing revised evidence")


def article_rows(values, mapping):
    """Check each displayed value in reading order, including repeated results."""
    rows = []
    for language in ("en", "zh"):
        spec = mapping[language]
        sections = [keys.split() for keys in spec["sections"]]
        keys = [key for section in sections for key in section]
        a.check(len(sections) == 8 and len(keys) == 356 and len(set(keys)) == 327
                and set(keys) <= values.keys(), "Incomplete text mapping: " + language)
        pairs = [[(key, values[key]) for key in section] for section in sections]
        a.check(a.digest(a.encode(pairs)) == spec["sha256"],
                "Different article sequence or displayed value: " + language)
        for index, section in enumerate(pairs):
            for position, (key, value) in enumerate(section, 1):
                rows.append((language, index or "abstract", position, key, value))
    return rows


def compare(e):
    config = load("benchmarks/calendars.json")
    design = load("benchmarks/protocol.json")
    sources = load("benchmarks/sources.json")
    a.check(set(sources)==set(config) and all(v["url"].startswith("https://") for v in sources.values()),
            "Trace attribution mismatch")
    front = e["extra"]["observations"]["fronts"]
    a.check(len(config) == 50 and len(design["cuts"]) == 28, "Calendar inventory")
    for panel, label in (("development", "main"), ("held", "external")):
        a.check({c for c, item in config.items() if item["panel"] == panel} == set(front[label]),
                "Calendar and trial identities differ")
    for label, n in (("extension", 12), ("stress", 10)):
        scores = e["families"]["pair-" + label + "/solvers"]
        a.check(len(scores[0]["case_effects"]) == n and
                {c for c, item in config.items() if item["panel"] == label} == set(scores[0]["case_effects"]),
                "Scaling panel differs")
    a.check(design["model"]["ports"]["strain_map_per_port"] == e["inputs"]["slopes"],
            "Mechanical projections differ")
    for name, item in config.items():
        t = item["trace"]
        n = len(t["compute_ms"])
        a.check(n == 2 * item["cap"] and len(t["releases_ms"]) == len(t["deadlines_ms"]) == n,
                "Task count: " + name)
        a.check(t["deadlines_ms"][-1] <= t["period_ms"], "Frame overrun")
        if n==48:
            _service_ticks(t)
        for k, (r, c, d) in enumerate(zip(t["releases_ms"], t["compute_ms"], t["deadlines_ms"])):
            a.check(d - r - c - t["setup_slot_ms"] == .75, "Service window slack")
            if k:
                a.check(r >= t["deadlines_ms"][k-1], "Overlapping windows")
    from aggregate import paired, PANELS
    trials = load("evaluation/trajectories.json.xz")
    a.check(set(trials) == set(design["cuts"]), "Unexpected trial roster")
    for panel in PANELS:
        paired(panel,config,design,e,trials)
    out = a.numerals(e)
    artifacts = {language: a.floats(e, language == "zh") for language in ("en", "zh")}
    expected = load("evaluation/targets.json")
    for language, blocks in artifacts.items():
        a.check(blocks.keys() == expected["plates"][language].keys()
                and sum(t.startswith(r"\begin{figure") for t in blocks.values()) == expected["figures"]
                and sum(t.startswith(r"\begin{table") for t in blocks.values()) == expected["tables"],
                "Incomplete figure or table inventory: " + language)
        for key, tex in blocks.items():
            a.check(a.digest(tex.encode()) == expected["plates"][language][key],
                    "Different " + language + " plate: " + key)
    a.check(a.digest(a.encode(out)) == expected["values"], "Different numerical results")
    profiles = a.decision_profiles(e)
    a.check(a.digest(profiles) == expected["profiles"], "Different decision profiles")
    sites = a._audit_sites(e)
    a.check(len(sites["cases"]) == 17 and len(sites["tests"]) == 36 and len(sites["primary"]) == 2,
            "Incomplete cross-source replication")
    a.check(sites["summary"]["n"] == 170 and sites["summary"]["states"] == 4,
            "Missing pairs or unresolved minimum-count outcomes")
    a.check({tuple(sorted(row["at_upper"].items())) for row in sites["completions"]} ==
            {(("Pegasus", p), ("Wien2k", w)) for p in (0, 1) for w in (0, 1)},
            "Incomplete joint minimum-count states")
    a.check(a.digest(a.encode(sites)) == expected["sites"], "Different source-level results")
    return out, artifacts, profiles, sites


def export(folder, evidence, families, values, blocks, profiles, sites, followup):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "numbers.json").write_bytes(a.encode(values) + b"\n")
    (folder / "sites.json").write_bytes(a.encode(sites) + b"\n")
    (folder / "followup.json").write_bytes(a.encode(followup) + b"\n")
    with (folder / "followup-tests.csv").open("w", encoding="utf-8", newline="") as file:
        writer=csv.writer(file)
        fields=("baseline","metric","nfe","mean","p","holm_p","wins","ties","losses")
        writer.writerow(["family","units",*fields])
        for label,rows in followup["tests"].items():
            for r in rows:
                writer.writerow([label,len(r["case_effects"]),*(r[k] for k in fields)])
    (folder / "decision-profiles.pdf").write_bytes(profiles)
    for language, tables in blocks.items():
        out = folder / language
        out.mkdir(exist_ok=True)
        for name, block in tables.items():
            (out / (name + ".tex")).write_bytes(block.encode() + b"\n")
    with (folder / "tests.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["family", "control", "measure", "budget", "mean_effect",
                         "p_holm", "cases", "positive", "tied", "negative"])
        for family, tests in families.items():
            for row in tests:
                writer.writerow([family, row["baseline"], row["metric"], row.get("nfe", ""),
                                 row["mean"], row["holm_p"], len(row["case_effects"]),
                                 row["wins"], row["ties"], row["losses"]])
        for panel, tests in evidence["checks"]["temperature"]["tests"].items():
            for row in tests:
                writer.writerow(["peak-" + panel, row["baseline"], "peak_minus_strain_ue", row["budget"],
                                 row["mean"], row["holm_p"], len(row["case_effects"]), *row["wtl"]])
    with (folder / "fronts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["panel", "case", "method", "seed", "nfe", "transfers", "strain_ue"])
        for panel, cases in evidence["extra"]["observations"]["fronts"].items():
            for case, methods in cases.items():
                for arm, runs in methods.items():
                    for seed, pair in enumerate(runs, 7101):
                        for n, front in zip((4000, 16000), pair, strict=True):
                            for k, strain in front:
                                writer.writerow([panel, case, arm, seed, n, k, strain])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write CSV, JSON, LaTeX fragments and a vector PDF")
    parser.add_argument("--star14", action="store_true", help="Check just the revised STAR 14 joint certificate")
    parser.add_argument("--derive-cuts", action="store_true", help="Separate violated cuts from scratch")
    args = parser.parse_args()
    verify_files()
    packet = load("evaluation/followup.json.xz")
    revision = packet.pop("revision66", None)
    expected = load("evaluation/targets.json")
    a.check((revision is not None) == ("star14" in expected), "Missing revision evidence")
    if revision is not None:
        data = revision["star14"]
        if args.derive_cuts:
            data = dict(data, support=[])
        star = _verify_star14(data, load("benchmarks/calendars.json"), packet)
        a.check(a.digest(a.encode(_star14_result(star))) == expected["star14"],
                "Different joint certificate or responses")
        if args.out:
            args.out.mkdir(parents=True,exist_ok=True)
            (args.out/"star14.json").write_text(json.dumps(star,indent=2,sort_keys=True)+"\n",encoding="utf-8")
        print("Revised STAR 14:",star["outcome"],[star["lower"],star["upper"]],
              "responses",len(star["responses"]),"exclusion",star["exclusion"])
        extra = revision["spatial"]
        extended = dict(extra, pulses=data["pulses"] | extra["additional"])
        wide = _verify_star14(extended,load("benchmarks/calendars.json"),packet,spatial=True)
        a.check(a.digest(a.encode(_star14_result(wide))) == expected["spatial"],
                "Different spatial certificate or responses")
        print("STAR 14 with additional spatial grids:",wide["outcome"],[wide["lower"],wide["upper"]],
              "responses",len(wide["responses"]),"exclusion",wide["exclusion"])
        if args.out:
            (args.out/"star14-spatial.json").write_text(json.dumps(wide,indent=2,sort_keys=True)+"\n",
                                                      encoding="utf-8")
        if args.star14:
            return
        decision=_verify_star12(revision["star12"],data,load("benchmarks/calendars.json"),packet)
        a.check(a.digest(a.encode({k:_star14_result(t) for k,t in decision.items()}))==expected["star12"],
                "STAR 12 minimum or common-assignment premium differs")
        print("STAR 12 separate and shared minima:",{k:(t["lower"],t["upper"]) for k,t in decision.items()})
        if args.out:
            (args.out/"star12.json").write_text(json.dumps(decision,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    elif args.star14 or args.derive_cuts:
        parser.error("This release predates the revised pulse data")
    raw = load("evaluation/observations.json.xz")
    raw["design65"] = packet.pop("design65")
    revision_groups = []
    if "revision" in expected:
        study = load("evaluation/revision.json.xz")
        raw["revision66"] = study.pop("article")
        updated = _revision_results(study,packet)
        a.check(a.digest(a.encode(updated)) == expected["revision"], "Different revised comparisons")
        total = updated["search"]["totals"]
        print("v6.6 integrated shear, workflows reach/minimum:",{k:(v["reach"],v["minimum"]) for k,v in total.items()})
        print("Direct vs two replays, exact two-sided Holm:",
              [q["holm_p"] for q in updated["search"]["primary"]])
        counts = updated["network"]["summaries"]["base/p95"]
        print("FBNet 40 ms, 95%, count / bytes at minimum count / global bytes:",
              {k:(t["count"],t["lex"],t["global_bytes"]) for k,t in counts["totals"].items()})
        revision_groups = [panel[group] for panel in (updated["search"],counts)
                           for group in ("primary","secondary")]
        a.check(sum(map(len,revision_groups)) == 32, "Incomplete v6.6 contrasts")
        print("v6.6 same-assignment checks:",updated["physics"]["common"])
        if args.out:
            args.out.mkdir(parents=True,exist_ok=True)
            (args.out/"revision.json").write_bytes(a.encode(updated) + b"\n")
            with (args.out/"revision-tests.csv").open("w",encoding="utf8",newline="") as handle:
                writer=csv.writer(handle)
                keys=("test","mean","wins","ties","losses","p","holm_p","superior")
                writer.writerow(["panel","family","units",*keys])
                for label,panel in (("workflow",updated["search"]),("base/p95",counts)):
                    for family in ("primary","secondary"):
                        for z in panel[family]:
                            writer.writerow([label,family,len(z["case_effects"]),*(z[k] for k in keys)])
    assessment={}
    e = a.audit(raw,assessment=assessment)
    values, plates, profiles, sites = compare(e)
    rows = article_rows(values, expected["article"])
    print("Revised v6.6: 356 inline values from 327 fields per language.",
          "Kernel bank:", values["pulseHours"], "core-hours.",
          "Proofs:", values["proofMinutes"], "core-minutes per execution.")
    if assessment:
        budgets=assessment["budgets"]
        tiers={key:[v[key] for v in budgets.values() if v[key] is not None] for key in next(iter(budgets.values()))}
        print("v6.6 feasible executions / minimum transfers within each model set:",
              {key:(len(v),sum(v)) for key,v in tiers.items()})
        order=("both10","space16","faces20")
        common=[v for v in budgets.values() if all(v[k] is not None for k in order)]
        print("v6.6 transfers on the same",len(common),"executions:",
              {k:sum(v[k] for v in common) for k in order})
        if args.out:
            (args.out/"constraints.json").write_bytes(a.encode(assessment)+b"\n")
    families = e["families"] | {"sites-frontier": sites["tests"], "sites-decision": sites["primary"]}
    groups = [*families.values(), *e["checks"]["temperature"]["tests"].values()]
    a.check(len(groups) == 30 and sum(map(len, groups)) == 270, "Incomplete test inventory")
    report = _verify_followup(packet,e,sites)
    _align_design65(e["design65"],report,sites)
    a.check(len(report["tests"]) == 12 and sum(map(len,report["tests"].values())) == 238,
            "Incomplete source, ablation and physical checks")
    a.check(a.digest(a.encode(report)) == load("evaluation/targets.json")["followup"],
            "Changed follow-up results")
    if args.out:
        export(args.out, e, families, values, plates, profiles, sites, report)
        with (args.out / "article.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["language", "section", "position", "field", "value"])
            writer.writerows(rows)
    all_groups=groups+list(report["tests"].values())+revision_groups
    print(f"Verified {sum(map(len, all_groups))} tests in {len(all_groups)} families, "
          f"{len(values)} numerical fields and {len(plates['en'])} plates per language.")
    for key, label in (("two-budget", "Development"), ("execution", "Held-out"), ("sites-frontier", "Cross-source")):
        tests = families[key]
        wins = sum(row["superior"] for row in tests)
        print(f"{label} frontier: {wins}/{len(tests)} tests, max adjusted p = {max(r['holm_p'] for r in tests):.9g}")
    summary = sites["summary"]
    def interval(pair):
        lo, hi = pair
        return str(lo) if lo == hi else f"{lo}-{hi}"
    print(f"Original first-window 4K, CyclePareto vs epsilon-HiGHS in {summary['n']} pairs "
          f"over {len(sites['cases'])} sources")
    print("  Target hits {} vs {}. Minimum-count hits {} vs {}."
          .format(*summary["reach"], *map(interval, summary["minimum"])))
    for test in sites["primary"]:
        print(f"  {test['metric']} worst-case two-sided Holm p = {test['holm_p']:.9g}")
    print(f"  {summary['states']} joint states for the true minimum count")
    for state in sites["completions"]:
        limits = [f"{name} {'=' if at else '<'} {sites['cases'][name]['interval'][1]}"
                  for name, at in state["at_upper"].items()]
        print("    " + ", ".join(limits) + f"  |  {state['difference']:+d} minimum-count hits")
    print("Held-out 4K: {externalhits} target hits, {prefixours} minimum-count hits in {cftest} trials."
          .format_map(values))
    print("With a new load: {hotredo} reselected vs {hottarget} nominal-minimum hits on {externalactive} inputs."
          .format_map(values))
    print("Design tables: 274 tests in 13 families, including 36 first-window quality tests above.")
    print("v6.5 follow-up: 238 additional contrasts in 12 families. 17 sources, two windows, 340 paired seeds.")
    for arm in ("full","epsilon-highs","separated","parents","both"):
        row = report["totals"]["paired"][arm]
        print(" ",arm,"4K/16K reach and minimum:",[(t["reach"],t["minimum"]) for t in row])
    print("  Paired 4K decision Holm p:", [r["holm_p"] for r in report["tests"]["paired-decision"]])
    print("  v6.5 original displacement differences, 3-D transfer totals:",{k:z["transfers"] for k,z in report["physical"]["common"].items()})
    for t in report["fbnet"]["tradeoffs"]:
        if t["mode"]=="base" and t["goal"]=="p95":
            print("  v6.5",t["case"],"40 ms 95%, [changes, bytes]:",t["minimum"],"vs",t["traffic"])
    print("  v6.5 reduced work in 14 non-identical comparisons:",
          {k:dict(z["improved"]) for k,z in report["material"].items()})


if __name__ == "__main__":
    main()
