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
            if name=="later":
                q=list(zip(r["compute"],r["idle"],strict=True))
                canonical=min(q[i:]+q[:i] for i in range(len(q)))
                sig=hashlib.sha256(json.dumps(canonical,separators=(",",":")).encode()).hexdigest()
                require(len(q)==48 and sum(r["compute"])==320 and sum(r["idle"])==128 and
                        sig==r["cycle_sha256"] and sig not in cycles and sources[source]["domain"]==r["domain"]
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



def load(path):
    raw = (ROOT / path).read_bytes()
    return json.loads(lzma.decompress(raw) if path.endswith(".xz") else raw)


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    a.check(len(entries)==36, "Different release inventory")
    seen = set()
    for line in entries:
        expected, path = line.split("  ", 1)
        a.check(path not in seen and len(expected)==64, "Invalid manifest")
        seen.add(path)
        source = (ROOT / path).resolve()
        a.check(source.is_file() and source.is_relative_to(ROOT), "Missing artifact: " + path)
        a.check(hashlib.sha256(source.read_bytes()).hexdigest() == expected, "Changed file: " + path)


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
        a.check(len(blocks) == 18 and blocks.keys() == expected["plates"][language].keys()
                and sum(t.startswith(r"\begin{figure") for t in blocks.values()) == 7
                and sum(t.startswith(r"\begin{table") for t in blocks.values()) == 11,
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
    args = parser.parse_args()
    verify_files()
    packet = load("evaluation/followup.json.xz")
    raw = load("evaluation/observations.json.xz")
    raw["design65"] = packet.pop("design65")
    e = a.audit(raw)
    values, plates, profiles, sites = compare(e)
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
    print(f"Verified {sum(map(len, groups))} tests in {len(groups)} families, "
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
    print("Follow-up: 238 additional contrasts in 12 families. 17 sources, two windows, 340 paired seeds.")
    for arm in ("full","epsilon-highs","separated","parents","both"):
        row = report["totals"]["paired"][arm]
        print(" ",arm,"4K/16K reach and minimum:",[(t["reach"],t["minimum"]) for t in row])
    print("  Paired 4K decision Holm p:", [r["holm_p"] for r in report["tests"]["paired-decision"]])
    print("  Joint 3-D transfer totals:",{k:z["transfers"] for k,z in report["physical"]["common"].items()})
    for t in report["fbnet"]["tradeoffs"]:
        if t["mode"]=="base" and t["goal"]=="p95":
            print(" ",t["case"],"40 ms 95%, [changes, bytes]:",t["minimum"],"vs",t["traffic"])
    print("  Reduced work in 14 non-identical comparisons:",
          {k:dict(z["improved"]) for k,z in report["material"].items()})


if __name__ == "__main__":
    main()
