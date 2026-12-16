import hashlib
from functools import lru_cache
from decimal import Decimal, ROUND_HALF_UP
from collections import Counter, defaultdict
from itertools import product
import json
import math
from statistics import mean, median


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(body):
    return hashlib.sha256(body).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def near(x, y, label):
    check(math.isclose(x, y, rel_tol=2e-12, abs_tol=2e-13), f"{label} differs ({x} vs {y})")
GRIDS = ("coarse", "space-fine", "time-fine")
LEAD = "hpc-intrepid-2010-64/half"
SAMPLE = "hpc-intrepid-2009-56"
RANDOM_LOAD_W = {"hpc-intrepid-2010-64":25,"wf-snakemake-rna-12sample-trim-56":27}
LABELS = ("Intrepid 2009","Intrepid 2010","Mira 2014","Mira 2015",
          "Sarek G1","Sarek G2","Sarek S1","Sarek S2",
          "Snakemake N","Snakemake T","VarLociraptor 16","VarLociraptor 2")


def ring_count(candidate):
    bits = candidate.split(":")[1]
    return sum(a!=b for a,b in zip(bits,bits[1:]+bits[:1]))
import re
SITES_LOCK = "52ed83d6a89eb1619ae489b12da4e09e1048303730a1899fe6d03437a7735681"
EXTERNAL = ("epsilon-highs", "anytime-pareto-local-search", "nsga-ii",
            "sms-emoa", "moea-d", "como-catcmawm")
METHODS = ("full", *EXTERNAL)
METHOD = dict(zip(METHODS, ("CyclePareto", "ε-HiGHS", "Anytime PLS", "NSGA-II",
                           "SMS-EMOA", "MOEA/D", "COMO-CatCMAwM"), strict=True))
METRICS = ("final_hv", "hv_auc", "igd_plus")
SWITCHES = ("proof", "initial", "witness", "cache", "projected")
RULES = ("peak_K", "strain_ue", "proxy", "weighted")
SEEDS = range(7101, 7111)
TOL = 1e-12


def signs(values):
    xs = list(values)
    return [sum(x>TOL for x in xs), sum(abs(x)<=TOL for x in xs), sum(x< -TOL for x in xs)]


def audit_family(rows, count, size, *, two_sided=False):
    """Independent exact subset enumeration. No call to the production test."""
    check(len(rows)==count and len({(x.get("nfe"),x["baseline"],x["metric"]) for x in rows})==count,
          "Missing or duplicated comparisons")
    previous = 0.
    for rank, row in enumerate(sorted(rows,key=lambda r:r["p"])):
        x = list(row["case_effects"].values())
        check(len(x)==size and row["missing_pairs"]==0 and all(map(math.isfinite,x)), "Case denominator")
        check(signs(x)==[row[k] for k in ("wins","ties","losses")], "Direction counts")
        near(mean(x),row["mean"],"Mean effect")
        # Binary floating-point inputs have power-of-two denominators.
        fractions = [a.as_integer_ratio() for a in (TOL,*x)]
        common = max(d for _,d in fractions)
        limit,*z = [i*(common//j) for i,j in fractions]
        totals = [0]
        for k in z:
            totals += [s+2*k for s in totals]
        p = sum(s<=limit for s in totals)/len(totals)
        if two_sided:
            p = min(1.,2*min(p,sum(t>=-limit for t in totals)/len(totals)))
        previous = max(previous,min(1.,p*(count-rank)))
        check(row["p"]==p and row["holm_p"]==previous, "Exact sign test or Holm ranking")
        check(row["superior"]==(row["mean"]>0 and previous<.05), "Reported verdict")
    return rows


def get_test(rows, arm, metric, n=None):
    row, = [r for r in rows if r["baseline"]==arm and r["metric"]==metric and r.get("nfe")==n]
    return row


def check_delta(row, case, values):
    near(mean(values),row["case_effects"][case],case+" / "+row["baseline"]+" / "+row["metric"])


def transfer_decisions(sources, *, controls_only=False):
    """Compare deployment targets using unchanged per-run archives at either budget."""
    cohorts={}
    for label in ("main","external"):
        seeds=range(7101,7121 if label=="main" else 7111)
        methods=METHODS
        panels={}
        for c,info in sources[label].items():
            batch={(arm,t):info[arm][t-7101] for arm in methods for t in seeds}
            flat=[z for a in batch.values() for z in a]
            anchor=min(r[0][1] for r in flat)
            if any(r[0][0]!=0 or abs(anchor-r[0][1])>1e-6 for r in flat):
                raise ValueError("Methods lack a comparable constant assignment")
            best=min(r[1][-1][1] for (method,_),r in batch.items() if not controls_only or method!="full")
            if any(z[1][-1][1]>z[0][-1][1]+1e-6 for z in batch.values()):
                raise ValueError("Endpoint does not retain prefix")
            limits={}
            for pct in (75,90,95):
                target=anchor-(anchor-best)*pct/100.
                hits={}
                for arm in methods:
                    for j,n in enumerate((4000,16000)):
                        hits[arm+"/"+str(n)]=[next((k for k,x in batch[arm,t][j] if x<=target+1e-6),None) for t in seeds]
                limits[str(pct)]=dict(target=target,counts=hits)
            panels[c]=dict(zero=anchor,best=best,effect_ue=anchor-best,targets=limits)
        summary={}
        for pct in ("75","90","95"):
            active=[r["targets"][pct]["counts"] for r in panels.values() if r["effect_ue"]>1.e-6]
            keys=list(active[0])
            stats={}
            for k in keys:
                series=[z for a in active for z in a[k]]
                success=[z for z in series if z is not None]
                other=k.partition("/")[2]
                pairs=[(x,y) for a in active for x,y in zip(a["full/"+other],a[k],strict=True)]
                joint=[y-x for x,y in pairs if x is not None and y is not None]
                stats[k]=dict(hits=len(success),median=median(success) if success else None,
                              all_seeds=sum(all(x is not None for x in a[k]) for a in active),
                              both=len(joint),fewer=sum(d>0 for d in joint),more=sum(d<0 for d in joint),
                              delta=mean(joint) if joint else None,only_full=sum(x is not None and y is None for x,y in pairs),
                              only_other=sum(x is None and y is not None for x,y in pairs))
            summary[pct]=dict(active=len(active),no_range=len(panels)-len(active),n=len(active)*len(seeds),stats=stats)
        cohorts[label]=dict(cases=panels,summary=summary)
    return cohorts


def response_robustness(power):
    """Preserve the three-rate bridge, migration of signs and the common Q90 check."""
    data=power["records"]
    results={}
    for n in ("1","2","3.53"):
        z={}
        for c,row in data.items():
            score=row["responses"][n]
            u,t=score["proxy"],score["weighted"]
            z[c]=[u["decision"]-t["decision"],u["ratios"][-1][1]-t["ratios"][-1][1]]
        subset=[v[0] for c,v in z.items() if "-somatic-" in c and "-06-" not in c]
        groups={g:[v[0] for c,v in z.items() if g==("sarek" if c.split("-")[1] in ("somatic","germline") else
                    c.split("-")[1])] for g in ("sarek","rasflow","star")}
        check(sorted(map(len,groups.values()))==[1,6,9] and len(subset)==3,"Power-law diagnostic groups")
        x,y=zip(*z.values(),strict=True)
        results[n]=dict(delta=mean(x),q90=mean(y),wtl=signs(x),q90_wtl=signs(y),
                       without=(math.fsum(x)-math.fsum(subset))/(len(x)-len(subset)),
                       share=math.fsum(subset)/math.fsum(x),
                       by_group={k:mean(u) for k,u in groups.items()})
    return results


def _ordered_solids(extra):
    """Join by execution and physical identity. Layout changes preserve the assignment string."""
    for c,r in sorted(extra["transport"]["records"].items()):
        for point in sorted(r["points"],key=lambda a:a["tag"]):
            t=point["tag"]
            yield c,t,point,"original"
            if t.startswith("edge:"):
                yield c,"interior:"+t[5:],extra["interior"][c][t],"moved"


def _volume_readback(extra,packet):
    """Recover all six paths through T (local probes), S (slips), and Z (normal gap)."""
    from itertools import permutations
    rows=defaultdict(list)
    ident=[(c,t,p[g],pop,g) for c,t,p,pop in _ordered_solids(extra) for g in ("nominal","swing")]
    check(len(ident)==len(packet["values"])==538 and sum(x[-1] for x in packet["values"])==packet["cpu_usec"],
          "All attribution replays and charges")
    for (c,t,m,pop,g),u in zip(ident,packet["values"],strict=True):
        end,f,corners,env,opening,relaxed,w,signed,closure,fee=u
        check(len(corners)==len(f)==8 and min(f)>0 and 0<=min(corners)<=max(corners)<8 and fee>0 and
              m["free"]-1.e-6<=end<=m["robust"]+1.e-6 and env>=f[3]-1.e-6 and 0<=closure<=1e-6 and
              abs(f[7]-m["solid"])<=1.e-6 and abs(signed)<=f[3]+1.e-6 and
              abs(signed+w*(opening-relaxed)-f[7])<=1.e-6,"Reconstruction of same-pair strain")
        marginal=[[],[],[]]
        for perm in permutations(range(3)):
            i=0
            for j in perm:
                nxt=i|(1<<j)
                marginal[j].append(f[nxt]-f[i])
                i=nxt
        terms=[end-m["robust"],m["free"]-end,f[0]-m["free"],*map(mean,marginal)]
        bias=m["solid"]-m["robust"]
        check(abs(math.fsum(terms)-bias)<=1.e-6,"Solid and reduced paths do not close")
        rows[pop+"-"+g].append(dict(c=c,tag=t,k=ring_count(t),bias=bias,terms=terms,free=m["free"],
            solid=m["solid"],reduced=m["robust"],full_inputs=f[3],over=m["solid"]-env,closure=closure,
            direct=f[7]-f[3],opening=opening,relaxed=relaxed,weight=w,held_pair=signed,
            shift=corners[7]!=corners[3],first=corners[3],last=corners[7]))
    groups={}
    for key,group in rows.items():
        check(len(group)==(242 if key.startswith("original") else 27),"Different physical populations")
        groups[key]=dict(count=len(group),terms=[mean(col) for col in zip(*(x["terms"] for x in group),strict=True)],
             mean_bias=mean(x["bias"] for x in group),min_bias=min(x["bias"] for x in group),
             opening_direct=mean(x["direct"] for x in group),changed_corner=sum(x["shift"] for x in group),
             over=sum(x["over"]>1.e-6 for x in group),mean_over=mean(x["over"] for x in group),
             min_over=min(x["over"] for x in group),max_closure=max(x["closure"] for x in group),rows=group)
    return groups


def _peak_results(extra,packet):
    """Re-pair by case, seed and evaluation budget. Mechanical scores are µε, peaks K."""
    fronts=extra["observations"]["fronts"]
    results={}
    count=fee=0
    for panel in ("main","external"):
        cases=packet["data"][panel]
        n=20 if panel=="main" else 10
        check(set(cases)==set(fronts[panel]) and len(cases)==(12 if n==20 else 16),"Temperature cohort")
        check(all(len(r)==n for r in cases.values()),"Thermal pairs")
        info=extra["design"][panel]["cases"]
        obs=results[panel]=[]
        count+=n*len(cases)
        fee+=sum(row[0] for r in cases.values() for row in r)
        for j,budget in enumerate((4000,16000)):
            endpoints=[]
            for c,batch in sorted(cases.items()):
                for i,(cpu,setup,verify,reverse,*pair) in enumerate(batch):
                    a=pair[j]
                    k,temp,y,tag,ns,y0,y1,any_k=a
                    cap=int(c.rsplit("-",1)[1])//2
                    check(0<=k<=cap and ring_count(tag)==k and len(tag.split(":")[1])==2*cap
                          and tag.split(":")[0] in ("edge","interior") and set(tag.split(":")[1])<=set("AB")
                          and 0<min(cpu,setup,verify,ns,y,temp,y0,y1)
                          and pair[1][1]<=pair[0][1]+1e-8 and pair[1][4]>pair[0][4]
                          and (any_k is None or (0<=any_k<=k and any_k%2==0)), "Thermal nomination and accounting")
                    ac=info[c]["effect_ue"]>1e-6
                    target=info[c]["targets"]["90"]["target"]
                    check(y>target+1e-6 or any_k is not None,"Missed thermal nomination")
                    endpoints.append(dict(c=c,seed=7101+i,active=ac,hit=y<=target+1e-6,
                             any=any_k,target=target,score=y,temp=temp,k=k,tag=tag,setup=setup,verify=verify,ns=ns,
                             fee=cpu,post=reverse,matched=[y0,y1]))
            active=[t for t in endpoints if t["active"]]
            info_j=dict(count=len(endpoints),nonflat=len(active),hits=sum(u["hit"] for u in active),
                        any=sum(t["any"] is not None for t in active),profile=endpoints,
                        peak=mean(u["temp"] for u in endpoints),strain=mean(u["score"] for u in endpoints),
                        k=mean(u["k"] for u in endpoints),seconds=median(u["ns"] for u in endpoints)/1e9,comparisons={})
            for a,method in enumerate(("full","anytime-pareto-local-search")):
                tested,=[row for row in packet["tests"][panel] if row["budget"]==budget and row["baseline"]==method]
                delta,mat,heat,truth,paired=defaultdict(list),[],[],[],[]
                for z in endpoints:
                    orig=fronts[panel][z["c"]][method][z["seed"]-7101][j]
                    target=z["target"]
                    t=z["post"][2*a+j]
                    if t is not None:
                        heat.append(t-z["temp"])
                    y=orig[-1][1]
                    truth.append(y)
                    if z["active"]:
                        paired.append(y<=target+1e-6)
                    delta[z["c"]].append(z["score"]-y)
                    mat.append(z["matched"][a]-y)
                check(len(heat)==(0 if n==20 and j==0 else len(endpoints)), "Missing reverse temperatures")
                effect={c:mean(u) for c,u in delta.items()}
                check(effect.keys()==tested["case_effects"].keys(),"Different sets of physical cases")
                for c,t in effect.items():
                    near(t,tested["case_effects"][c],"Thermal paired effect")
                wtl=[sum(t>1e-6 for t in effect.values()),sum(abs(t)<=1e-6 for t in effect.values()),
                     sum(t< -1e-6 for t in effect.values())]
                check(wtl==tested["wtl"],"Thermal sign counts")
                info_j["comparisons"][method]=dict(test=tested,mean_ue=mean(truth),change=mean(mat),
                         hits=sum(paired),heat=mean(heat) if heat else None)
            obs.append(info_j)
        tests=[]
        for r in packet["tests"][panel]:
            w,t,l=signs(r["case_effects"].values())
            tests.append(dict(r,wins=w,ties=t,losses=l,nfe=r["budget"],metric="peak"))
        audit_family(tests,4,len(cases),two_sided=True)
    check(fee==packet["bill"] and count==400 and len(packet["nodes"])==1,"Peak settlement changed")
    return results
FRAME_RELEASE=(0,8,28,38,49,58,82,91,98,104,115,129,137,145,153,163,183,189,198,205,216,225,236,245,260,270,293,304,317,329,343,354,365,372,386,407,414,420,430,440,452,463,473,493,501,520,529,540,550,560,571,578,584,599,609,629)
FRAME_COMPUTE=(3,9,6,7,5,11,5,3,2,7,5,3,3,3,4,9,2,5,3,7,5,7,5,6,4,10,7,9,8,10,7,7,3,2,9,3,2,6,6,8,7,6,9,3,8,5,7,6,6,7,3,2,5,4,9,7)


def _frame_measures():
    n=len(FRAME_COMPUTE)
    gaps=[s2-s-d-4 for s,d,s2 in zip(FRAME_RELEASE,FRAME_COMPUTE,FRAME_RELEASE[1:]+(640,),strict=True)]
    check(n==56 and min(gaps)>=0 and sum(FRAME_COMPUTE)==320 and FRAME_RELEASE[0]==0,
          "Overlapping windows or incomplete frame")
    return dict(slotTotal=n//4,padTotal=n*3//4,gapTotal=sum(gaps)//4,
                firstDone=.25*(1+FRAME_COMPUTE[0]),nextRelease=.25*FRAME_RELEASE[1],
                secondBegin=.25*(1+FRAME_RELEASE[1]),secondDone=.25*(1+FRAME_RELEASE[1]+FRAME_COMPUTE[1]))


def _reduction_fraction(e):
    """Attainment integrated over all target fractions, not a further significance family."""
    x=e["extra"]
    rows=[]
    for panel,n,seeds in (("main",11,20),("external",14,10)):
        info=x["design"][panel]["cases"]
        data=x["observations"]["fronts"][panel]
        active=[c for c in sorted(data) if info[c]["effect_ue"]>1.e-6]
        check(len(active)==n,"All nonflat calendars")
        for method in METHODS:
            shares=[]
            for c in active:
                base=info[c]["zero"]
                best=min(p[-1][1] for batch in data[c].values() for _,p in batch)
                near(base-best,info[c]["effect_ue"],"Seven methods, all seeds at 16K")
                check(len(data[c][method])==seeds,"Incomplete 4K prefix")
                for prefix,_ in data[c][method]:
                    share=(base-min(t[1] for t in prefix))/(base-best)
                    check(-1.e-7<=share<=1+1.e-7,"4K terminal strain outside the common span")
                    shares.append(100*min(1.,max(share,0.)))
            rows.append((panel,method,len(shares),min(shares),mean(shares)))
    return rows


def _archive_gap(study):
    """Locate capacity lost to archive membership separately from the two-check policy."""
    rows=study["swing"]
    check(len(rows)==14 and all(v["passed"] and v["minimum"]<=v["first_own"]<=v["last"]
                               for v in rows.values()),"Inconsistent solid feasible sets")
    pool=sum(v["minimum"] for v in rows.values())
    own=sum(v["first_own"] for v in rows.values())
    total=sum(v["last"] for v in rows.values())
    return dict(ownHindsight=own,selectionGap=total-own,storageGap=own-pool,overallGap=total-pool,
                ownHit=sum(v["last"]==v["first_own"] for v in rows.values()))


def _site_test(arm,metric,nfe,values,paired=False):
    """One test unit per source. Decision contrasts are integer counts out of ten."""
    factors=[x for x in values.values() if x]
    sums=[0]
    for x in factors:
        sums+=[s+2*x for s in sums]
    if paired:
        observed=sum(factors)
        p=sum(abs(observed-s)>=abs(observed) for s in sums)/len(sums)
        values={k:v/10 for k,v in values.items()}
    else:
        p=sum(s<=1e-12 for s in sums)/len(sums)
    wins=sum(q>1e-12 for q in values.values())
    losses=sum(q< -1e-12 for q in values.values())
    return dict(baseline=arm,metric=metric,nfe=nfe,p=p,mean=mean(values.values()),
                case_effects=values,wins=wins,losses=losses,ties=len(values)-wins-losses)


def _site_adjust(tests):
    last=0.
    for i,row in enumerate(sorted(tests,key=lambda t:t["p"])):
        last=min(1.,max(last,row["p"]*(len(tests)-i)))
        row.update(holm_p=last,superior=row["mean"]>0 and last<.05)
    return tests


def _site_width(front,bounds,scale,best):
    # Intersect each step with the price for every smaller count. Pointwise
    # half-ring exclusions at the 90% target never enter this calculation.
    incumbent=scale
    cert=0.
    for h in range(1,len(bounds)):
        nxt=max(best,min(y for k,y in front if k<=h*2))
        cert+=max(0.,min(incumbent,min(bounds[:h])-1e-6)-nxt)
        incumbent=nxt
    span=scale-best
    return [cert/span,max(0.,scale-incumbent-cert)/span,(incumbent-best)/span]


def _site_case(x):
    pairs=list(zip(x["compute"],x["idle"],strict=True))
    transfer,guard=1,3
    dense=[d>transfer+guard+gap for d,gap in pairs]
    check(sum(d+gap+transfer+guard for d,gap in pairs)==640 and len(pairs)==48 and sum(x["compute"])==320 and sum(x["idle"])==128
          and min(x["compute"])>=2 and min(x["idle"])>=0 and x["idle"][-1]==0
          and digest(encode(min(pairs[i:]+pairs[:i] for i in range(48))))==x["cycle_sha256"],
          "Calendar timing mismatch")
    a=x["arms"]
    scale=x["scale"]
    bounds=x["bounds"]
    check(set(a)==set(METHODS) and all(len(r)==10 for r in a.values())
          and [q[0] for q in x["inputs"]]==list(SEEDS) and len(bounds)==13
          and abs(bounds[0]-scale)<1e-6 and len(x["four"])==2,"Missing source, seed or bound")
    end={}
    for panel in a.values():
        for cost,lo,hi in panel:
            check(cost>0 and 0<lo[0]<=hi[0],"Search clock")
            for k,y in hi[2]:
                end[k]=min(end.get(k,math.inf),y)
    ref=[]
    for k,y in sorted(end.items()):
        if not ref or y<ref[-1][1]:
            ref.append([k,y])
    target=scale-.9*(scale-ref[-1][1])
    threshold=target+1e-6
    first=[{},{}]
    scores=[{},{}]
    for j in (0,1):
        for arm in METHODS:
            hits=[]
            stats=[]
            for run in a[arm]:
                _,auc,front=run[j+1]
                last,area,prev=1.1,0.,-1
                for k,y in front:
                    check(prev<k<=24 and k%2==0 and 0<y<=scale*last+1e-9 and
                          bounds[k//2]<=y+1.1e-6,"Impossible layer or order")
                    area+=(last-y/scale)*(1.1-k/24)
                    last,prev=y/scale,k
                distance=mean(min(math.hypot(max(0,(y-z)/scale),max(0,(k-h)/24))
                                  for k,y in front) for h,z in ref)
                stats.append([area,auc,distance])
                hits.append(min((k for k,y in front if y<=threshold),default=None))
            first[j][arm]=hits
            scores[j][arm]=[mean(col) for col in zip(*stats,strict=True)]
    observed=min(k for at in first for rows in at.values() for k in rows if k is not None)
    feasible=[*bounds[:2],min(layout[4] for layout in x["four"])]
    upper=min([observed,*(2*i for i,y in enumerate(feasible) if y<=threshold)])
    excluded=defaultdict(set)
    for k,layout,labels,number,removed,full,_ in x["partitions"]:
        labels0={(layout,i) for i in labels}
        check(k in (6,8,10) and k<upper and layout in ("interior","edge")
              and (labels in ([0],[1]) if k==10 else labels==[0,1])
              and 0<=full<=number==removed==math.comb(48,k)*len(labels)
              and not excluded[k].intersection(labels0),"Missing or repeated exclusion")
        excluded[k].update(labels0)
    low=min(k for k in range(0,upper+1,2) if bounds[k//2]<=threshold and len(excluded[k])<4)
    check(bounds[upper//2]<=threshold and not excluded[upper],"Inconsistent budget endpoints")
    other=scale-.9*(scale-min(y for arm in METHODS[2:] for run in a[arm] for _,y in run[2][2]))
    independent=[sum(min(y for _,y in run[1][2])<=other+1e-6 for run in a[arm]) for arm in METHODS[:2]]
    widths={}
    if scale-ref[-1][1]>1e-6:
        for arm in METHODS[:2]:
            samples=[_site_width(run[1][2],bounds,scale,ref[-1][1]) for run in a[arm]]
            widths[arm]=[mean(c) for c in zip(*samples,strict=True)]
    return dict(domain=x["domain"],widths=widths,other_five=independent,dense_runs=sum(flag and not dense[i-1] for i,flag in enumerate(dense)),
                scale=scale,target=target,interval=[low,upper],reference=ref,first=first,scores=scores)


def _site_totals(cases,arm,j=0):
    reach=at_lower=at_upper=0
    for row in cases.values():
        lo,hi=row["interval"]
        hit=row["first"][j][arm]
        reach+=sum(k is not None for k in hit)
        at_lower+=hit.count(hi) if lo==hi else 0
        at_upper+=hit.count(hi)
    return [reach,[at_lower,at_upper]]


def _site_decisions(cases):
    # An open U contributes hits at U if U is minimal, otherwise all methods
    # have zero hits. One shared state per source, even for deletion checks.
    opened=sorted(s for s,r in cases.items() if r["interval"][0]<r["interval"][1])
    check(len(opened)<=2,"Unexpected open certificates")
    reach,minimum={},{}
    for s,r in cases.items():
        x,y=(r["first"][0][a] for a in METHODS[:2])
        reach[s]=y.count(None)-x.count(None)
        k=r["interval"][1]
        minimum[s]=x.count(k)-y.count(k)
    results=[]
    for flags in product((0,1),repeat=len(opened)):
        mask=dict(zip(opened,flags,strict=True))
        counts={s:n*mask.get(s,1) for s,n in minimum.items()}
        tests=_site_adjust([_site_test(METHODS[1],"reach",4000,reach,True),
                            _site_test(METHODS[1],"minimum",4000,counts,True)])
        results.append(dict(at_upper=mask,tests=tests,difference=sum(counts.values())))
    differences=[t["difference"] for t in results]
    worst={m:max(t["tests"][i]["holm_p"] for t in results) for i,m in enumerate(("reach","minimum"))}
    return results,dict(sources=len(cases),reach_difference=sum(reach.values()),
                        minimum_difference_bounds=[min(differences),max(differences)],holm_upper=worst)


def _audit_sites(e):
    return _site_statistics(encode(e["sites"]))


@lru_cache(maxsize=2)
def _site_statistics(payload):
    packet=json.loads(payload)
    sources=packet["sources"]
    check(digest(payload)==SITES_LOCK and len(sources)==17 and
          len({x["cycle_sha256"] for x in sources.values()})==17 and
          len({x["source_sha256"] for x in sources.values()})==17,"Cross-source inputs or observations changed")
    cases={s:_site_case(row) for s,row in sources.items()}
    domains=Counter(r["domain"] for r in cases.values())
    check(domains==dict(hpc=9,grid=4,cloud=2,workflow=2),"Source grouping")
    tests=[]
    for j,budget in enumerate((4000,16000)):
        for op in EXTERNAL:
            for i,metric in enumerate(METRICS):
                effects={s:(-1 if i==2 else 1)*(q["scores"][j]["full"][i]-q["scores"][j][op][i])
                         for s,q in cases.items()}
                tests.append(_site_test(op,metric,budget,effects))
    _site_adjust(tests)
    states,limits=_site_decisions(cases)
    worst=min(states,key=lambda x:x["difference"])["tests"]
    check(all(t["holm_p"]==limits["holm_upper"][t["metric"]] for t in worst),
          "Different adverse states for the two decision endpoints")
    influence=dict(omit_source={s:_site_decisions({c:r for c,r in cases.items() if c!=s})[1] for s in cases},
                   omit_domain={d:_site_decisions({c:r for c,r in cases.items() if r["domain"]!=d})[1] for d in domains})
    averages={}
    for arm in METHODS:
        runs=[run for x in sources.values() for run in x["arms"][arm]]
        averages[arm]=dict(metrics=[[mean(r["scores"][j][arm][i] for r in cases.values()) for i in range(3)]
                                    for j in (0,1)],paid_usec=sum(r[0] for r in runs),
                           median_cpu_s=[median(r[j][0] for r in runs)/1e9 for j in (1,2)],
                           hits=[_site_totals(cases,arm,j) for j in (0,1)])
    plan=[averages[a]["hits"][0] for a in METHODS[:2]]
    proof_paid=sum(x["proof_usec"]+sum(r[-1] for r in x["partitions"]) for x in sources.values())
    total=sum(r["paid_usec"] for r in averages.values())+proof_paid
    spans={a:[mean(r["widths"][a][i] for r in cases.values() if r["widths"]) for i in range(3)]
           for a in METHODS[:2]}
    even=[mean(mean(row["case_effects"][s] for s,r in cases.items() if r["domain"]==d)
               for d in domains) for row in worst]
    other=[sum(t["other_five"][i] for t in cases.values()) for i in (0,1)]
    summary=dict(n=len(cases)*len(SEEDS),states=len(states),reach=[h[0] for h in plan],
                 widths=spans,domain_balanced=even,other_five=other,
                 minimum=[h[1] for h in plan],**limits)
    return dict(cases=cases,tests=tests,primary=worst,completions=states,summary=summary,
                influence=influence,averages=averages,domains=dict(domains),total_usec=total,proof_usec=proof_paid)


def _order66(rows):
    """Reduced and solid strain, compared only within the same execution."""
    import itertools
    total=ties=agree=0
    for u,v in itertools.combinations(rows,2):
        if u[:2]!=v[:2]:
            continue
        d,e=u[3]-v[3],u[5]-v[5]
        total+=1
        if min(abs(d),abs(e))<=1e-6:
            ties+=1
        else:
            agree+=int(d*e>0)
    return dict(n=len(rows),pairs=total,ties=ties,agree=agree,
        mae=mean(abs(t[3]-t[5]) for t in rows),
        rho=_spearman([t[3] for t in rows],[t[5] for t in rows]))


def _match66(x):
    """Group archived frontier words by power profile and random words by execution."""
    labels=sorted({s[0] for s in x["bridge"] if s[0] not in x["joint"]})
    check(len(labels)==2,"Fixed-count random controls")
    out={g:_order66([t for t in x["bridge"] if t[0] in x["joint"] and t[1]==g])
         for g in ("nominal","swing")}
    for name in labels:
        seq=[t for t in x["bridge"] if t[0]==name]
        check(len(seq)==40 and all(_switch66(t[2])==24 for t in seq),"Random fixed layer")
        out[name]=_order66(seq)
    return out


def _switch66(w):
    check(w and not set(w)-set("AB"),"Nonbinary cyclic assignment")
    return sum(t!=w[j-1] for j,t in enumerate(w))


def _cube66(x,g):
    table=x["cube"][g]
    ref={(c,w):s for c,t,w,_,_,s,*rest in x["bridge"] if t==g and c in x["joint"]}
    deltas=[]
    changed=0
    for c,group in table["rows"].items():
        for word,y,indices,d,d0,free in group:
            check(len(y)==len(indices)==8 and abs(ref.pop((c,word))-y[7])<1e-7 and
                  abs(free+(d-d0)*table["coefficient"]-y[7])<1e-7, "Unmatched opening response")
            effects=[sum((2 if m in (0,7-bit) else 1)*(y[m+bit]-y[m])/6
                         for m in range(8) if not (m&bit)) for bit in (1,2,4)]
            near(sum(effects),y[7]-y[0],"Order-averaged strain decomposition")
            deltas.append(effects+[y[7]-y[3]])
            changed+=int(indices[3]!=indices[7])
    check(not ref and len(deltas)==242,"Complete substitution cube")
    return dict(zip(("temperature","inplane","opening","last"),map(mean,zip(*deltas))))|dict(changed=changed)


def _site66(x,i):
    c,=[c for c in x["joint"] if c.endswith("-%02d-48"%i)]
    return c


def _response66(x,c,g,t):
    a=x["geometry"][c][g]
    word=x["joint"][c]["both"]["word"]
    check(a["choices"]["common"]==word,"Wrong assignment for sensitivity analysis")
    return a["records"][t][a["words"].index(word)][0]


def _passes66(x,t):
    a,b=(set(c for c in x["shifts"] if
             _response66(x,c,g,t)<=x["bounds"]["Q1/"+g][c]["limit"]) for g in ("nominal","swing"))
    return [len(a),len(b),len(a&b)]


def _claim66(x,c,grid):
    label,g=grid.split("/")
    if label in ("planes","box"):
        label="Q1"
    return x["bounds"][label+("/nominal" if g.startswith("nom") else "/swing")][c]["limit"]


def _audit_search66(x):
    s=x["search"]
    seq=[r for z in s["cases"].values() for r in z]
    check(s["denominator"]==len(seq)==160 and s["active"]==140 and
          set(s["cases"])==set(x["archive"])==set(x["joint"]),"4K paired population")
    for m,row in s["totals"].items():
        for f in ("minimum","reach","quotes","crossed"):
            if f in row:
                check(sum(r[m][f] for r in seq)==row[f],"Recount "+m+" "+f)
        if "hv" in row:
            near(mean(r[m]["hv"] for r in seq),row["hv"],"Sampled direct area")
    decomposition=[0]*4
    for c,rows in s["cases"].items():
        archive=x["archive"][c]
        ref=x["bounds"]["Q1/swing"][c]
        check(archive["target"]==ref["threshold"] and archive["kmin"]==ref["upper"]
              and len(rows)==10,"Inconsistent direct and saved decisions")
        for t,r in zip(rows,archive["offers"]["full"],strict=True):
            check((t["replay"]["minimum"],t["pool"]["minimum"],t["replay"]["reach"],t["pool"]["reach"])==
                  (r["minimum"],r["exact_available"],r["two"],r["covered"]),"Archive decision identities")
            for m in ("direct","one-parent","unpriced","nsga-direct"):
                u=t[m]
                check(u["reach"]==int(u["k"] is not None) and
                      u["minimum"]==int(u["k"] is not None and u["k"]==ref["upper"]) and
                      (not u["reach"] or u["k"]>=ref["lower"]),"Search or proof disagreement")
            if archive["kmin"] is not None:
                i=0 if r["minimum"] else 1 if r["exact_available"] else 2 if t["direct"]["minimum"] else 3
                check(i>=2 or t["direct"]["minimum"],"Lost archived minimum")
                decomposition[i]+=1
    fb=x["fb"]["study"]["summaries"]["base/p95"]
    groups=[(s,"primary",2,16),(s,"secondary",9,16),(fb,"primary",3,3),(fb,"secondary",18,3)]
    for source,key,count,n in groups:
        rows=[r|dict(zip(("baseline","metric"),r["test"].split("."))) for r in source[key]]
        audit_family(rows,count,n,two_sided=True)
        if n==16:
            for t in rows:
                m,b=t["metric"],t["baseline"]
                for c,a in s["cases"].items():
                    near(mean(z["direct"][m]-z[b][m] for z in a),t["case_effects"][c],"Case effect")
    for q in ("p90","p95"):
        grids=x["fb"]["study"]["summaries"]
        subs=[a for k,a in grids.items() if k.endswith("/"+q) and not k.startswith("all/")]
        check(len(subs)==6 and all(r["denominator"]==30 for r in subs),"Six link and workload settings")
        for m,row in grids["all/"+q]["totals"].items():
            check(all(sum(v["totals"][m][k] for v in subs)==y for k,y in row.items()),"FBNet conditions")
    return decomposition


def _edges66(x):
    """Does changing the prescribed patch boundary require changing the assignment?"""
    old,failed,shared={},set(),{}
    for c,t in x["spatial"]["cases"].items():
        if not t["word"]:
            continue
        old[c]=t["upper"]
        direct=x["boundary"][c]
        safe=all(r["spans"][label][0]+1e-7*r["target"]/min(d["target"] for d in direct.values())<=r["target"]
                 for r in direct.values() for label in ("planes","box"))
        if safe:
            shared[c]=t["upper"]
            continue
        failed.add(c)
        item=x["enclosed"][c]
        check(item["closed"] and item["lower"]==item["upper"]==_switch66(item["word"])>=t["upper"]
              and item["word"]!=t["word"] and 0<=item["error"]<=1e-7,"Boundary minimum")
        grids=set(t["scores"])|{q+"/"+g for q in ("planes","box") for g in ("nomthird","third")}
        check(len(grids)==20 and set(item["scores"])==grids and len(item["direct"])==8,"Boundary grid set")
        limits={label:_claim66(x,c,label) for label in grids}
        for label,y in item["scores"].items():
            q,g=label.split("/")
            z=item["direct"][g]
            a=z[("Q1","Q2","planes","box").index(q)]
            if q in ("planes","box"):
                check(len(z)==7 and all(0<=r<=lim for r,lim in zip(z[4:],(1.e-6,1.e-8,1.e-7),strict=True)),
                      "Independent displacement interpolation")
            check(abs(a-y)<=1e-7 and a<=limits[label] and y+1e-7*limits[label]/min(limits.values())<=limits[label],
                  "Reassigned word, common guard or interpolation")
        shared[c]=item["upper"]
    check(set(x["enclosed"])==failed and set(shared)==set(old),"Boundary comparison denominator")
    return dict(before=old,after=shared,changes=sorted(failed),
                increases=sorted(c for c in failed if old[c]!=shared[c]))


def _coverage66(parts,k,end,lower):
    """Recount cyclic words at each exact budget, independently of the solver reports."""
    def count(blocks,j):
        size=48//blocks
        # On an arc with fixed end labels only the parity of the switch subset is fixed.
        v=[1]+[0]*end
        for a in range(blocks):
            bit=(j>>a ^ j>>((a-1)%blocks))&1
            v=[sum(math.comb(size,b)*v[t-b] for b in range(bit,min(size,t)+1,2))
               for t in range(end+1)]
        return sum(v[k:end+1:2])
    check(0<k<=end<=24 and k%2==end%2==0 and len(parts)==16 and
          {t["partition"] for t in parts}==set(range(16)),"Cyclic switch partition labels")
    for t in parts:
        p=t["partition"]
        check(t["cover"]==count(4,p),"Wrong size of quarter-arc domain")
        kids=t.get("children",[t])
        if "children" in t:
            expected={sum((((p>>a&1)<<1)+(h>>a&1))<<(2*a) for a in range(4)) for h in range(16)}
            check(t["outcome"]=="open" and len(kids)==16 and {r["partition"] for r in kids}==expected
                  and all(r["cover"]==count(8,r["partition"]) for r in kids)
                  and sum(r["cover"] for r in kids)==t["cover"],"Incomplete refinement or overlap")
        check(all(r["outcome"] in ("excluded","empty") or
                  r["outcome"]=="feasible" and r.get("hit",k)>=lower for r in kids),
              "Unclosed lower subdomain")
    check(sum(t["cover"] for t in parts)==sum(2*math.comb(48,b) for b in range(k,end+1,2)),
          "Incomplete exact-count cover")


def _audit_revision66(x,d):
    from itertools import combinations
    from statistics import median
    sets=x["joint"]
    check(len(sets)==16 and len(x["bounds"])==10 and set(sets)==set(x["spatial"]["cases"]),
          "Mismatched solid execution panel")
    for field,rows in x["bounds"].items():
        order,g=field.split("/")
        check(set(rows)==set(sets),"Omitted execution or grid")
        for c,u in rows.items():
            ref=d["bound"]["results"][g][c]
            check(u["threshold"]==ref["threshold"] and u["limit"]==ref["limit"]
                  and u["limit"]==u["threshold"]+1.e-6,"Absolute target changed")
            if order=="Q1":
                check((ref["feasible"],ref["upper"])==(u["old_word"],u["old_upper"]),
                      "Prior transfer comparison changed")
            check(u["closed"] and u["fit_bound"]+u["reduction_error"]<1.e-7,"Single layer guard")
            if u["upper"] is None:
                check(u["lower"]==26 and not u["feasible"],"Unbounded single layer")
            else:
                check(u["lower"]==u["upper"]==_switch66(u["feasible"]) and
                      u["achieved"]+1.e-7<=u["limit"],"Individual certified candidate")
    for c,plans in sets.items():
        wide=x["spatial"]["cases"][c]
        a,b=plans["refinement"],plans["both"]
        check(a["lower"]<=b["lower"]<=wide["lower"] and
              x["bounds"]["Q1/nominal"][c]["lower"]<=b["lower"],"Nested feasibility")
        for plan,n in ((a,8),(b,10),(wide,16)):
            check(plan["closed"],"Unresolved common budget")
            if "partition" in plan:
                k=plan["lower"] if any(t["outcome"]=="feasible" for t in plan["partition"]) else plan["lower"]-2
                _coverage66(plan["partition"],k,k,plan["lower"])
            if plan.get("layers"):
                start=plan["original"]["lower"]
                for group in plan["layers"]:
                    check(group["k"]==start<=plan["lower"],"Gap in budget exclusion chain")
                    high=group.get("through",start)
                    _coverage66(group["parts"],start,high,plan["lower"])
                    start=high+2
                check(start>=plan["lower"],"Missing last excluded layer")
            if not plan["word"]:
                check(plan["lower"]==26 and plan["upper"] is None,"Incomplete empty set")
                continue
            check(plan["lower"]==plan["upper"]==_switch66(plan["word"]) and
                  len(plan["scores"])==n,"Transfer count or response denominator")
            lim={k:_claim66(x,c,k) for k in plan["scores"]}
            m=min(lim.values())
            for label,y in plan["scores"].items():
                check(y*m/lim[label]+1e-7<=m,"Missing common safety margin")
                if n==16:
                    model,grid=label.split("/")
                    direct=plan["direct"][grid][int(model[-1])-1]
                    check(abs(direct-y)<1e-7 and direct<=lim[label],"Spatial response replay")
    check(set(x["boundary"])==set(sets),"Incomplete finest-pitch boundary comparison")
    for case,pair in x["boundary"].items():
        wide=x["spatial"]["cases"][case]
        check(set(pair)=={"nominal","swing"},"Missing boundary role")
        for role,item in pair.items():
            up=wide["word"]
            field="Q1/"+("nomthird" if role=="nominal" else "third")
            check(item["target"]==_claim66(x,case,field) and item["certified"]==bool(up)
                  and set(item["spans"])==set(item["energy"])=={"original","objective","planes","box"},
                  "Boundary modes or absolute threshold")
            if up:
                check(item["word"]==up and abs(item["spans"]["objective"][0]-wide["scores"][field])<=1.e-7,
                      "Mismatched direct and reduced boundary schedule")
            else:
                check(item["word"]==(sets[case]["both"]["word"] or x["bounds"]["Q1/"+role][case]["old_word"]),
                      "Empty-set reference word")
            ratios=[item["face_rigid_ue"]/1.e-6,item["direct_um"]/1.e-8,item["primal"]/1.e-7]
            check(0<=min(ratios) and max(ratios)==item["tolerance_fraction"]<=1,
                  "Boundary residual normalized by its own unit-specific tolerance")
    obs=x["alignment"]
    grouped={}
    percentages=[]
    changed=0
    peaks=x["extrema"]
    check(len(peaks)==len(x["bridge"])==564,"Wave pairs")
    for row,(phase,e1,e2,q2) in zip(x["bridge"],peaks,strict=True):
        c,g,w,reduced,old,a,b,c1,pred,ties,loss=row
        check(a>b and c1==pred and loss<1e-7 and len(phase)==8 and
              all(0<=t<2560 for z in phase for t in z) and len(w) in (48,56,64),
              "Corner, clock, local order or maximizer")
        changed+=int(q2!=c1)
        percentages.append(100*(1-b/a))
        grouped.setdefault((c,g),[]).append((a,b))
    ties=agree=0
    for block in grouped.values():
        for (a,b),(c,e) in combinations(block,2):
            if max(abs(a-c),abs(b-e))<=1e-6:
                ties+=1
            elif min(abs(a-c),abs(b-e))>1e-6 and (a-c)*(b-e)>0:
                agree+=1
            else:
                raise ValueError("Ambiguous Q1 and Q2 comparison")
    check((ties,agree,ties+agree,changed)==(obs["ties"],obs["same"],obs["pairs"],len(obs["changed"])) and
          obs["n_lower"]==len(percentages) and obs["percentage"]==[min(percentages),median(percentages),max(percentages)]
          and max(y[1] for y in peaks)==obs["checks"]["trace_error"]
          and max(y[2] for y in peaks)==obs["checks"]["quadratic_error"],"Paired order analysis")
    for g,work in x["material"].items():
        check(set(work["cases"])==set(x["shifts"]),"Missing work pair")
        for c,rec in work["cases"].items():
            q=x["bounds"]["Q1/"+g][c]
            check(rec["candidate"]==q["feasible"] and
                  rec["reference"]=="AB"[q["zero"].index(min(q["zero"]))]*48,
                  "Work pair differs from the certified schedule or its best constant")
            near(sum(rec["cross"])-1,rec["rates"]["n1-Q90"],"Matched corner and time decomposition")
        for key in ("linear","n1","n2","n3.53"):
            summary=work["summary"][key]
            near(1.+summary["strain"]["mean"]+summary["temperature"]["mean"],
                 summary["chosen"]["mean"],"Two-factor split")
            seq=[r["groups"][key]["chosen"] for r in work["cases"].values()]
            near(mean(t[1] for t in seq),summary["chosen"]["mean"],"Chosen ratio")
            check(sum(t[-1]<1 for t in seq)==summary["chosen"]["lower"] and
                  sum(t[0]>1 for t in seq)==summary["chosen"]["higher"],"Resolved directions")
    h=x["headroom"]
    check(len(h["pairs"])==25 and len(h["records"])==28,"Solid design pairs")
    for row in h["records"].values():
        grid=row["grids"]["time-fine"]
        check(len(grid["corners"])==8 and row["strain"]==grid["ranges"]["objective"]==max(grid["corners"])
              and row["peak"]==grid["peak"],"Mismatch between corner panel and solid design")
    for label,row in h["pairs"].items():
        a,b=[h["records"][row[k]] for k in ("control","candidate")]
        check(a["role"]==b["role"]==row["role"] and row["peak_delta"]==b["peak"]-a["peak"] and
              set(row["ratios"])==set(a["work"])==set(b["work"]) and len(row["ratios"])==13,
              "Different matched material conditions")
        for key,intv in row["ratios"].items():
            low,high=a["work"][key][:2]
            check(0<low<=high and intv==[b["work"][key][0]/high,b["work"][key][1]/low],
                  "Different solid work interval")
        for law,seq in row["gains"].items():
            check(set(seq)=={"coarse","space-fine","time-fine"} and all(
                  gain==a["grids"][grid]["ranges"][law]-b["grids"][grid]["ranges"][law]
                  for grid,gain in seq.items()),"Mismatched strain improvements")
    check(len(x["hard"])==34 and len([t for t in x["hard"] if t["minimum"]>=12])==5,"Window denominator")
    edges=_edges66(x)
    tiers={}
    for c,t in sets.items():
        plan=x["spatial"]["cases"][c]
        a,b=t["refinement"],t["both"]
        end=x["enclosed"].get(c,plan)
        levels=[a["upper"],b["upper"],plan["upper"],edges["after"].get(c)]
        check(all((k if k is not None else 26)==w["lower"] for k,w in zip(levels,(a,b,plan,end),strict=True)),
              "Common-constraint endpoint or exclusion changed")
        tiers[c]=dict(zip(("swing8","both10","space16","faces20"),levels,strict=True))
    return dict(matches=_match66(x),boundary=edges,budgets=tiers,response_terms={g:_cube66(x,g) for g in ("nominal","swing")},
                reach_components=_audit_search66(x),same_schedule=len(sets),
                spatial={k:_passes66(x,k) for k in ("base","middle-grid","fine-grid","lean","rich")},
                families=4,tests=32)


def _guards65(d):
    """Conservative scales for the discrete certificate, in microstrain.
    Separate impulse representation, support arithmetic and FE agreement."""
    from fractions import Fraction as R
    from math import ceil
    envelope=[]
    for role,rows in d["bound"]["results"].items():
        # A positive all-A load plus BOTH edge directions. Activities on B
        # replace the A contribution. Summing both edge directions is safe.
        mass=ceil(max(z["fit_bound"] for z in rows.values())/3.2e-13+1.e-6)
        # A Chebyshev basis function has magnitude <=1 on its segment.
        maximum=R(max(h[role] for h in d["pulse_l1"].values()),2**47)
        # Bound absolute coefficient sums before and after converting edges.
        # Base, two sides of each replaceable computation and the two directed
        # powers contribute at most 3 times the above load (see supplement).
        scale=ceil(3*mass*maximum)
        # Allow 112 binary64 operations along a support path. This scale is used
        # as an arithmetic allowance, not as a solver or continuum error.
        unit=R(1,2**53)
        gamma=R(112)*unit/(1-R(112)*unit)
        row_error=2*gamma*(scale+ceil(max(t["limit"] for t in rows.values()))+1)
        coding=R(32,10**14)*mass
        check(coding+row_error<R(1,10**7), "Insufficient numerical allowance")
        envelope.append((role,mass,float(maximum),scale,float(coding),float(row_error)))
    return sorted(envelope)


def _verify_support65(d):
    p=d["accounting"]
    check(sum(r["positions"] for r in p["partitions"].values())==392 and
          sum(m["partitions"] for wave in p["second"].values() for m in wave.values())==288 and
          sum(m["paid_cpu_usec"] for wave in p["second"].values() for m in wave.values())==p["master2"],
          "Partition charges")
    for i,control in p["failed_repairs"].items():
        for err in control["old"]["faults"]:
            x=err["tests"]
            check(x["repeat"]["failure"] and x["more_nodes"]["failure"] and not x["unpresolved"]["failure"],
                  "Diagnostic identity")
    check(len(_guards65(d))==5,"Physical response scales")
    grid=d["bound"]["results"]
    for c,t in d["joint"]["cases"].items():
        for role,r in t["both"]["scores"].items():
            check(r+1.e-7<=grid[role][c]["limit"], "Shared design failed in native units")
    for g,rows in grid.items():
        for c,u in rows.items():
            v=d["bounds2"][g][c]
            if u["upper"] is not None:
                check(v["original"]+1.e-7<=u["limit"] and v["fixed"]<=u["upper"],"Q2 witness")
            check(abs(u["threshold"]-(u["anchor"]-.9*(u["anchor"]-u["observed"])))<1.e-9,
                  "Archive target")
    for c,scenarios in d["stages"].items():
        for s,z in scenarios.items():
            m=z["profile"]
            check(m["n"]==len(d["operators"][c]) and m["slack_ms"]>=0 and
                  abs(m["compute_ms"]+m["reserved_ms"]+m["slack_ms"]-m["frame"])<1.e-8
                  and abs(m["full_traffic"]/(m["gbps"]*1e6)-m["reserved_ms"])<1.e-10,"Frame conservation")
            check(z["domain"]==2**(m["n"]-2) and len(z["work"])==2 and
                  all(u["discarded"]+u["scored"]==z["domain"] for u in z["work"]), "Missing pinned assignments")
    for z in d["traffic"]["rows"]:
        arms=d["stages"][z["case"]]
        pair=("base","joint") if z["mode"]=="base" else ("fast","fastfine")
        per=[arms[mode][order]["table"][z["goal"]] for mode in pair for order in ("Q1","Q2")]
        k=z["minimum_k"]
        check(max(a[1] for a in per)==k and max(a[3] for a in per)==z["upper"] and
              max(a[2] if a[1]==k else a[3] for a in per)==z["bytes_at_k_witness"],
              "Fixed-count and unrestricted byte objectives disagree")
        check(sorted(a[0] for a in per)==sorted(z["limits"]),"Changed recovery target")
    for c,t in d["app"]["cases"].items():
        for n in ("4000","16000"):
            for s in t.values():
                for arm in s["arms"].values():
                    u=arm[n]
                    check(all(0<=u[key+"_joint"]<=u[key+"_min"]<=u[key+"_hit"]<=10 and
                      0<=u[key+"_bytes"]<=u[key+"_hit"] for key in ("p90","p95")),"Frame criterion nesting")


def _audit_design65(d):
    panels = [p["decisions"] for p in d["panels"]]
    check(len(panels)==2 and len(panels[0])==17 and panels[0].keys()==panels[1].keys(), "source identities")
    groups=[]
    def verify(rows, effects, title, *, directed=False):
        from bisect import bisect_right, bisect_left
        stats=[]
        for r in rows:
            delta=effects(r)
            check(abs(mean(delta)-r["mean"]) < 1.e-11, (title, r, mean(delta)))
            # Sum of the paired differences changes by twice a subset sum.
            # Enumerate two halves and count every pairing (including ties).
            def subsets(v):
                parts=[0.]
                for x in v:
                    parts += [t+2*x for t in parts]
                return sorted(parts)
            left,right=subsets(delta[::2]),subsets(delta[1::2])
            eps=1.e-12
            z=sum(delta)
            count=sum(bisect_right(right,eps-x) for x in left)
            if not directed:
                if abs(z)<=eps:
                    count=len(left)*len(right)
                else:
                    count=sum(bisect_right(right,z-abs(z)+eps-x)+len(right)-
                              bisect_left(right,z+abs(z)-eps-x) for x in left)
            val=count/(len(left)*len(right))
            if "p" in r:
                check(abs(val-r["p"]) < 1.e-12, (title, r, val))
            stats.append((val,r))
        h=0.
        for i,(p,r) in enumerate(sorted(stats,key=lambda t:t[0])):
            h=min(1.,max(h,(len(stats)-i)*p))
            check(abs(h-r["holm_p"]) < 1.e-12, (title,r,h))
        groups.append([title,len(stats),h])
    def hits(e,arm,j,k):
        xs=e["counts"][j][arm]
        return sum(t is not None and (k=="reach" or t==e["k"]) for t in xs)
    def effects(r,pp,quality,arm=None):
        a=r.get("baseline","epsilon-highs")
        j=int(r.get("nfe")==16000 or r.get("cutoff")=="at_16k")
        key=r["metric"]
        def diff(e):
            if quality:
                i=("final_hv","hv_auc","igd_plus").index(key)
                v=e["scores"]["full"][j][i] if arm is None else e["factors"][arm][str(r["nfe"])][key]
                return (v-e["scores"][a][j][i])*(-1 if i==2 else 1)
            return (hits(e,"full",j,key)-hits(e,a,j,key))/10
        return [mean(diff(p[c]) for p in pp) for c in pp[0]]
    for mode,part,pp in zip(("early","later","paired"),[*d["panels"],d],[[panels[0]],[panels[1]],panels],strict=True):
        f=part["paired"] if mode=="paired" else part["tests"]
        check(len(f)==36 and len(part["primary"])==2,"incomplete contrasts")
        verify(f,lambda r: effects(r,pp,True),mode+" frontier",directed=True)
        verify(part["primary"],lambda r: effects(r,pp,False),mode+" decisions")
    verify(d["posthoc"],lambda r:effects(r,panels,False),"all controls")
    def diff_factor(r):
        a,n,q=r["test"].split(".")
        mul=(-1 if q=="igd_plus" else 0.1 if q in ("reach","minimum") else 1)
        def at(dr):
            return mul*(dr["observe"][n][q]-dr[a][n][q])
        return [mean(at(p[c]["factors"]) for p in panels) for c in panels[0]]
    t=d["factors"]
    verify(t["quality"],diff_factor,"independent removals")
    verify([dict(test=test,mean=r["mean"][0],holm_p=r["holm_p"][0]) for test,r in t["decisions"].items()],diff_factor,"removal hits")
    for arm,stats in t["controls"].items():
        verify(stats,lambda r:effects(r,panels,True,arm),arm+" vs controls",directed=True)
    def stored(r):
        n=str(r["nfe"])
        return [(c[n]["full"]["two"]-c[n][r["baseline"]]["two"])/10 for c in d["stored"]["cases"].values()]
    verify(d["stored"]["tests"],stored,"two replays")
    check([a[1] for a in groups]==[36,2,36,2,36,2,24,12,4,36,36,36,12],"statistical scopes")
    for panel in panels:
        for e in panel.values():
            for i,n in enumerate(("4000","16000")):
                values=e["counts"][i]
                check(len(values)==7 and all(len(y)==10 for y in values.values()),"paired cells")
                check(all(k is None or e["k"]<=k<=24 and k%2==0 for y in values.values() for k in y),"lower bound")
                for metric in ("reach","minimum"):
                    for arm in e["factors"].values():
                        at=arm[n]
                        check(sum(at["flags"][metric])==at[metric] and len(at["flags"][metric])==10,"factor counts")
                    check(hits(e,"full",i,metric)==e["factors"]["observe"][n][metric],"control anchoring")
    wave=d["wave"]["groups"].values()
    check(sum(w["count"] for w in wave)==d["wave"]["positions"]==564,"schedule checks")
    for w in wave:
        check(w["corners"]==w["count"]*8 and w["samples"]==2560*w["corners"] and
              w["corner"]==w["peak_indices"]==w["valley_indices"]==0,"sample or extrema mismatch")
    def transfers(word):
        return sum(x!=word[i-1] for i,x in enumerate(word))
    matches={(u["case"],u["role"],u["word"]):u for u in d["direct"]["rows"]}
    for u in d["direct"]["rows"]:
        check(u["k"]==transfers(u["word"]) and u["accepted"]==(u["slack"]>=1.e-7)==("excluded" not in u["checks"]),"field replay")
    for model,rows in d["bound"]["results"].items():
        check(len(rows)==16,"physical panel")
        for c,r in rows.items():
            if r["upper"] is None:
                check(r["lower"]==26 and r["feasible"] is None,"unattainable")
            else:
                direct=matches[c,model,r["feasible"]]
                check(r["lower"]==r["upper"]==direct["k"] and r["achieved"]+1.e-7<=r["limit"]
                    and abs(direct["strain"]-r["achieved"])<1.e-7,"physical closure")
    for label,rows in d["bridge"]["rows"].items():
        for c,x in rows.items():
            if x["outcome"]=="excluded":
                check(x["lower"]==26 and x["upper"] is None,"shared infeasibility")
                continue
            check(transfers(x["word"])==x["lower"]==x["upper"] and len(x["slack"])==(5 if label=="both" else 4),
                  "shared minimum")
            for z,slack in x["slack"].items():
                check(min(slack.values())>=1.e-7 and abs(matches[c,z,x["word"]]["slack"]-slack["linear"])<1.e-7,"shared margins")
    for r in d["traffic"]["rows"]:
        ops=d["operators"][r["case"]]
        for key,k,b in (("word","k","upper"),("minimum_k_word","minimum_k","bytes_at_k_witness")):
            word=r[key]
            check(len(word)==len(ops) and word[0]==word[-1]=="A" and transfers(word)==r[k],"frame handoffs")
            check(2*sum(ops[i-1][1] for i,y in enumerate(word) if y!=word[i-1])==r[b],"frame traffic")
        check(r["lower"]==r["upper"]==max(r["models"]) and r["minimum_k_volume_closed"] and
            r["bytes_at_k_lower"]==r["bytes_at_k_witness"] and all(x<=y+1.e-6 for x,y in zip(r["strains"],r["limits"],strict=True)),
            "traffic lower bounds")
    for grid in d["work"].values():
        for v in grid.values():
            for key,a in v.items():
                if isinstance(a,dict):
                    check(abs(a["chosen"][1]-a["strain_only"][1]-a["temperature_only"][1]+1.-a["interaction"][1])<1.e-8,
                          "material substitution")
    _verify_support65(d)
    return groups


def _by_site65(d,which=(0,1)):
    return [v for i in which for v in d["panels"][i]["decisions"].values()]


def _total65(d,a,j,metric,which=(0,1)):
    return sum(y is not None and (metric=="reach" or y==q["k"]) for q in _by_site65(d,which) for y in q["counts"][j][a])


def _arm65(d,a,j,k):
    return sum(v["arms"][a][str(4000 if j==0 else 16000)][k] for u in d["app"]["cases"].values() for v in [u["base"]])


def _values66(e,put):
    x=e["revision66"]
    c12,c14,c16=(_site66(x,j) for j in (12,14,16))
    joint=x["joint"]
    base=x["bounds"]["Q1/swing"]
    a=x["shifts"][c12]
    check(a["k"]==joint[c12]["refinement"]["upper"] and a["swing"]>a["limit"],
          "Two-mode illustration no longer separates the decisions")
    put("jointCount",sum(o["both"]["upper"] is not None for o in joint.values()))
    put("jointNone",sum(o["both"]["upper"] is None for o in joint.values()))
    put("caseN",a["k"])
    put("caseMiss",a["swing"]-a["limit"],".2f")
    put("caseBoth",joint[c12]["both"]["upper"])
    pop=sum(t["cover"] for t in joint[c12]["both"]["partition"])
    check(pop==2*math.comb(48,a["k"]),"Joint switch layer cardinality")
    put("omitWords",pop,",d")
    put("byMode",sum(max(v["k"],joint[c]["refinement"]["upper"]) for c,v in x["shifts"].items()))
    put("together",sum(joint[c]["both"]["upper"] for c in x["shifts"]))
    metrics=x["irr"]["metrics"]
    put("turnNm",abs(metrics["rotx"]["legacy_um"][1])*1000,".2f")
    check(max(q["error_um"] for q in metrics.values())*1000<1.e-10,"Unresolved rigid shift")
    stats=x["alignment"]
    put("histA",stats["checks"]["trace_error"]*1.e10,".2f")
    put("histB",stats["checks"]["quadratic_error"]*1.e10,".2f")
    put("errorCode",math.ceil(max(b["fit_bound"]+b["reduction_error"]
           for m in x["bounds"].values() for b in m.values())*1.e10)/100,".2f")
    m=_match66(x)
    for prefix,key in (("ri","hpc-intrepid-2010-64"),("rs","wf-snakemake-rna-12sample-trim-56")):
        put(prefix+"AgreeNew",m[key]["agree"])
        put(prefix+"RhoNew",m[key]["rho"],".4f")
        put(prefix+"ErrNew",m[key]["mae"],".1f")
    put("turnLow",_cube66(x,"nominal")["changed"])
    put("turnHigh",_cube66(x,"swing")["changed"])
    put("sameOrder",stats["same"],",d")
    put("minPct",stats["percentage"][0],".3f")
    put("maxPct",stats["percentage"][-1],".3f")
    q=x["probe"][c14]["swing"]
    put("oldTilt",q["comparison"]["extrema"]["original"]["J"],".2f")
    put("newTilt",q["J"],".2f")
    put("oldNominal",x["bounds"]["Q1/nominal"][c14]["old_upper"])
    put("newNominal",x["bounds"]["Q1/nominal"][c14]["upper"])
    rows={c:[(_switch66(b[2]),b[5],b[2]) for b in x["bridge"] if b[1]=="swing" and b[0]==c]
          for c in x["shifts"]}
    orig={c:min(t for t in trials if t[1]<=base[c]["limit"]) for c,trials in rows.items()}
    put("nArchive",sum(k for k,y,w in orig.values()))
    put("nSwing",sum(base[c]["upper"] for c in orig))
    put("bestAtEight",min(y for k,y,w in rows[c16] if k<=8),".2f")
    put("limitAtEight",base[c16]["threshold"],".3f")
    put("optAtEight",base[c16]["achieved"],".3f")
    check(orig[c16][0]==10 and base[c16]["upper"]==8,"STAR 16 budget")
    t,=[r for r in x["cube"]["swing"]["rows"][c16] if r[0]==orig[c16][2]]
    put("freeNew",t[1][3],".2f")
    put("conNew",t[1][7],".2f")
    put("pairNew",t[5],".2f")
    put("addNew",t[1][7]-t[5],".2f")
    alt=x["secondary"]["cases"]
    for tag,label in (("ladA","l8"),("ladB","l5"),("ladD","l9")):
        put(tag,sum(alt[c][label+"-swing"]["k"] for c in orig))
    for label,key in (("abs5","d5-swing"),("abs10","d0-swing")):
        put(label,sum(b[key]["k"] is not None for b in alt.values()))
    check(all(alt[c]["c9-swing"]["k"]==base[c]["upper"] for c in orig),"Cold certification")
    s=x["search"]
    y=s["totals"]
    first,saved,new,miss=_audit_search66(x)
    put("wfFeasible",len(orig))
    put("wfTrials",s["active"])
    put("wfActive",len(orig))
    put("wfMin",y["direct"]["minimum"])
    put("directRatio",y["direct"]["cpu"]/y["nsga-direct"]["cpu"],".2f")
    put("wfOld",y["replay"]["minimum"])
    put("added",saved+new)
    put("hidden",saved)
    put("missing",new)
    by_family=Counter()
    for c,tracks in s["cases"].items():
        family="STAR" if "-star-" in c else "RASflow" if "-rasflow-" in c else "Sarek"
        by_family[family]+=sum(t["direct"]["minimum"]-t["replay"]["minimum"] for t in tracks)
    check(sum(by_family.values())==saved+new and by_family["RASflow"]==0,"Replay improvements by source")
    put("gainSarek",by_family["Sarek"])
    put("gainSTAR",by_family["STAR"])
    paid=x["accounting"]["settlement"]
    for name,n,groups in (("kernelsCost",24,("pulse66",)),
                          ("certCost",240,("bound66","quad66","joint66","close66","split66","last66")),
                          ("guidedCost",160,("directfirst66","direct66"))):
        check(sum(paid[g][0] for g in groups)==n,"Receipt denominator "+name)
        seconds=sum(paid[g][1] for g in groups)*1e-6
        put(name,seconds,",.0f")
        if name=="kernelsCost":
            put("pulseHours",seconds/3600,".2f")
        elif name=="certCost":
            put("proofMinutes",seconds/len(x["joint"])/60,".1f")
    put("partMinutes",x["joint"][_site66(x,12)]["both"]["partition_paid_cpu_usec"]/60e6,".2f")
    put("baseMinRaw",next(t["p"] for t in s["secondary"] if t["test"]=="nsga-direct.minimum"),".4f")
    put("jointMiss",miss)
    put("savedHits",y["replay"]["reach"])
    put("directHits",y["direct"]["reach"])
    put("pMinNew",s["primary"][1]["holm_p"],".4f")
    put("pReachNew",s["primary"][0]["holm_p"],".2f")
    put("directBaseMin",y["nsga-direct"]["minimum"])
    put("pBaseMin",next(t["holm_p"] for t in s["secondary"] if t["test"]=="nsga-direct.minimum"),".2f")
    put("pBaseHv",next(t["holm_p"] for t in s["secondary"] if t["test"]=="nsga-direct.hv"),".4f")
    sub=[t for t in x["hard"] if t["minimum"]>=12]
    put("toughN",sum(len(t["4000"]["max_k"]) for t in sub))
    for name,k,end in (("toughReach","4000","reach"),("toughHit","4000","minimum"),
                       ("toughLater","16000","reach"),("toughEnd","16000","minimum")):
        put(name,sum(t[k][end] for t in sub))
    rb={t["test"]:t for t in s["secondary"]}
    put("reachTies",s["primary"][0]["ties"])
    put("baseWins",rb["nsga-direct.minimum"]["wins"])
    put("baseTies",rb["nsga-direct.minimum"]["ties"])
    put("directHV",rb["nsga-direct.hv"]["mean"],".5f")
    put("baseSecs",y["nsga-direct"]["cpu"]/s["denominator"],".2f")
    put("directSecs",y["direct"]["cpu"]/s["denominator"],".2f")
    check(rb["nsga-direct.hv"]["holm_p"]==s["primary"][1]["holm_p"],"Two adjusted probabilities in abstract")
    lean=[_response66(x,c,"swing","lean")-_response66(x,c,"swing","base") for c in x["shifts"]]
    put("leanLo",min(lean),".1f")
    put("leanHi",max(lean),".1f")
    d=e["design65"]
    panels=d["panels"]
    put("twinRatio",sum(p["paid"]["epsilon-highs"]["cpu_usec"] for p in panels)/
                    sum(p["paid"]["full"]["cpu_usec"] for p in panels),".1f")
    put("offMin",sum(r["factors"]["parents"]["4000"]["minimum"] for r in _by_site65(d)))
    difficult=[panels[t["window"]-1]["decisions"][t["source"]] for t in sub]
    check(len(sub)==5 and all(u["k"]==v["minimum"] for u,v in zip(difficult,sub))
          and all(c!=u["k"] for u in difficult for method in METHODS[1:] for group in u["counts"]
                  for c in group[method]),"Minimum hits on high-transfer windows")
    put("hardBest",max(sum(c is not None for u in difficult for c in u["counts"][1][m]) for m in METHODS[1:]))
    fb=x["fb"]
    for c,t in fb["primary"].items():
        report=t["base"]["choices"]["p95"]
        start,end=report["minimum_k"],report["minimum_bytes"]
        prefix="tx"+c[6].upper()
        for name,row,col,fmt in (("From",start,"switches","d"),("To",end,"switches","d"),
                                 ("Bytes",start,"bytes",",d"),("Low",end,"bytes",",d")):
            put(prefix+name,row[col],fmt)
        put(prefix+"Pct",100*(1-end["bytes"]/start["bytes"]),".1f")
    info=fb["study"]["summaries"]
    f=info["base/p95"]
    dur=info["all/p95"]
    put("bTrials",f["denominator"])
    put("allTrialsNew",dur["denominator"])
    for name,arm,metric in (("oldBytes","affine","global_bytes"),("noBytesK","count","count"),
                            ("noBytes","count","global_bytes"),("bytesNew","joint","global_bytes")):
        put(name,f["totals"][arm][metric])
    check(f["totals"]["joint"]["count"]==f["denominator"] and
          f["totals"]["joint"]["both_at_one"]==0,"Cost endpoints conflated")
    put("byteP",next(t["holm_p"] for t in f["primary"] if t["test"]=="affine.global_bytes"),".2f")
    put("allKNew",dur["totals"]["joint"]["count"])
    put("allBNew",dur["totals"]["joint"]["global_bytes"])
    put("allLex",dur["totals"]["joint"]["lex"])
    put("triNSGA",f["totals"]["nsga3d"]["global_bytes"])
    for tag,t in (("fRelative","relative"),("fFixed","fixed")):
        put(tag,sum(p["target"]==t and p["upper"] is not None for p in fb["common"]))
    h=x["headroom"]["pairs"]
    joint_cases=[a for k,a in h.items() if k.startswith("joint/")]
    check(len(joint_cases)==12 and all(a["coincident"] for a in joint_cases),"Joint layout or time alignment")
    strain=[a for k,a in h.items() if k.startswith("strain/")]
    for part,block in (("pure",strain),("joint",joint_cases)):
        for field,label in (("objective","Best"),("planes","Planes"),("box","Box")):
            gains=[q for a in block for q in a["gains"][field].values()]
            put(part+label+"New",sum(g>0 for g in gains))
            put(part+label+"Min",min(gains),".2f")
    for case,part,tag in (("wf-snakemake-rna-12sample-trim-56","half","snakeA"),
                          ("wf-snakemake-rna-12sample-trim-56","one","snakeB")):
        put(tag,min(h["strain/"+case+"/"+part]["gains"]["objective"].values()),".2f")
    title="hpc-intrepid-2010-64/half"
    put("newW",mean(h["strain/"+title]["ratios"]["norton-kelvin-service-Q90"]), ".3f")
    put("newGain",h["joint/"+title]["gains"]["objective"]["time-fine"],".2f")
    put("switchGain",h["strain/"+title]["gains"]["objective"]["time-fine"],".1f")
    for lab,kind in (("StrainOnly","strain"),("Coupled","joint")):
        pool=[p for k,p in h.items() if k.startswith(kind+"/") and p["role"]=="swing"]
        check(len(pool)==12,"Six workload and two headroom pairs")
        for suffix,start in (("L","norton"),("Q","n2-"),("P","n3.53-")):
            peaks=[max(pair[1] for name,pair in p["ratios"].items() if name.startswith(start)) for p in pool]
            put(lab+suffix,sum(y<1 for y in peaks))
            put(lab+suffix+"Ratio",max(peaks),".3f")
    resp=x["material"]["swing"]
    put("nomDown",x["material"]["nominal"]["summary"]["linear"]["chosen"]["lower"])
    put("highDown",resp["summary"]["linear"]["chosen"]["lower"])
    put("highUp",resp["summary"]["linear"]["chosen"]["higher"])
    rev=[t for t in resp["cases"].values() if t["groups"]["linear"]["chosen"][0]>1]
    for tag,k in (("workA","n1-Q0"),("workB","n1-Q50"),("workC","n1-Q90"),
                  ("workD","n2-Q90"),("workE","n3.53-Q90")):
        put(tag,mean(t["rates"][k] for t in rev),".3f")
    for tag,k in (("expD","n2-Q90"),("expE","n3.53-Q90")):
        check(all(t["rates"][k]<1<t["rates"]["n1-Q90"] for t in rev),"Direction at high activation")
        put(tag,100*(1-mean(t["rates"][k] for t in rev)),".1f")
    check(all(any(name in c for name in ("-somatic-","-germline-")) for c,t in resp["cases"].items()
              if t["groups"]["linear"]["chosen"][0]>1),"Sources of work reversals")
    for i,tag in enumerate(("workStrain","workHeat","workCross")):
        put(tag,mean(t["cross"][i] for t in rev),".3f")
    for name,variant,idx in (("midNom","middle-grid",0),("fineNom","fine-grid",0),
                        ("midHot","middle-grid",1),("fineHot","fine-grid",1),
                        ("fineBoth","fine-grid",2),("loFill","lean",2),("hiFill","rich",2)):
        put(name,_passes66(x,variant)[idx])
    sp=x["spatial"]["cases"]
    put("wideN",sum(t["upper"] is not None for t in sp.values()))
    outcome=_edges66(x)
    put("edgeAgain",len(outcome["changes"]))
    put("edgeRise",len(outcome["increases"]))
    put("edgeK",sum(outcome["after"].values()))
    shared=sum(joint[c]["both"]["upper"] for c in outcome["before"])
    put("intersectionK",shared)
    for i,key in ((7,"omitSomatic"),(15,"omitStar")):
        c=_site66(x,i)
        check(c not in outcome["before"] and sp[c]["closed"] and sp[c]["lower"]==26,
              "A lost schedule or an excluded execution?")
        put(key,joint[c]["both"]["upper"])
    put("wideStar",sp[c14]["upper"])
    put("wideK",sum(t["upper"] or 0 for t in sp.values()))
    put("nFree",len(x["shifts"]))
    put("thinOver",_response66(x,c14,"swing","fine-grid")-base[c14]["threshold"],".2f")


def _values65(d,put):
    decisions=d["primary"]
    panels=d["panels"]
    groups=d["wave"]["groups"]
    for k,name in (("nominal","Nom"),("swing","Hot"),("random","Random")):
        put("vol"+name,groups[k]["count"])
    put("volTrials",sum(q["count"] for q in groups.values()))
    put("volSamples",sum(q["samples"] for q in groups.values()),",d")
    for tag,key in (("Hist","waveform"),("Amp","amplitude"),("Float","low_precision")):
        put("vol"+tag,max(q[key] for q in groups.values())*(1e5 if key=="low_precision" else 1e10),".3f")
    res=d["bound"]["results"]
    out=[r for rows in res.values() for r in rows.values()]
    put("volTargets",len(out))
    put("volYes",sum(r["upper"] is not None for r in out))
    put("volNo",sum(r["upper"] is None for r in out))
    put("volCost",d["bound"]["paid_cpu_usec"]/1.e6,",.1f")
    put("volCoding",max(m[4] for m in _guards65(d))*1e8,".3f")
    put("volFirstCost",sum(v["paid_cpu_usec"] for v in d["accounting"]["partitions"].values())/1e6,",.0f")
    put("volSecondCost",d["accounting"]["master2"]/1e6,",.0f")
    put("volQuery",sum(q["unique"] for q in out))
    for key,tag in (("nominal","Normal"),("swing","Swing")):
        put("vol"+tag,sum(q["upper"] for q in res[key].values()))
        put("vol"+tag+"Old",sum(q["archived_upper"] for q in res[key].values()))
    put("volBetter",sum(q["upper"]<q["archived_upper"] for q in res["swing"].values()))
    for role,tag in (("both","All"),("refinement","Grid")):
        u=d["joint"]["summary"][role]
        for field,suffix in (("total_k","Total"),("reached","OK"),("infeasible","No")):
            put("all"+tag+suffix,u[field])
    both=d["bridge"]["rows"]["both"]
    for n in (12,13,14,16):
        c=f"wf-star-fresh-{n}-48"
        for g,p in (("nominal","N"),("swing","S")):
            put(f"bin{n}"+p,res[g][c]["upper"])
            put(f"bin{n}"+p+"T",res[g][c]["threshold"],".3f")
        put(f"bin{n}U",both[c]["upper"])
        put(f"bin{n}Old",res["swing"][c]["archived_upper"])
        put(f"bin{n}Actual",res["swing"][c]["achieved"],".3f")
    put("volQdown",sum(q["upper"] is not None and d["bounds2"][g][c]["fixed"]<q["upper"] for g,rs in res.items() for c,q in rs.items()))
    put("volQmatch",sum(q["upper"] is not None and d["bounds2"][g][c]["relative"]==q["upper"] for g,rs in res.items() for c,q in rs.items()))
    for field,tag in (("linear","Lin"),("quadratic","Quad")):
        put("volSlack"+tag,min(t[field] for r in both.values() for t in r.get("slack",{}).values()),".4f")
    put("volChecks",d["direct"]["checks"])
    put("volDesigns",d["direct"]["unique"])
    put("volQchecks",d["bridge"]["grid_checks"])
    put("volStripMiss",sum(u["absolute_miss"] for u in d["reduced"].values()))
    put("volStripUnder",sum(u["by_rule"]["absolute"]["under_budget"] for u in d["reduced"].values()))
    for pct in ("80","85","90","95"):
        put("tier"+pct,sum(case[pct]["upper"] for case in d["levels"].values()))
    for goal in ("drop05","drop10","fixed90"):
        sub=d["cold"]["summary"][goal]
        put(goal+"yes",sub["feasible"])
        put(goal+"no",sub["infeasible"])
        put(goal+"cost",sub["paid_cpu_usec"]/1.e6,",.1f")
        if goal=="fixed90":
            continue
        for label,a in (("A","full"),("H","epsilon-highs")):
            put(goal+label,d["cold"]["hits"][goal]["4000"][a]["minimum"])
    for n in (4000,16000):
        for a,m in (("full","A"),("epsilon-highs","H"),("anytime-pareto-local-search","P")):
            for f,t in (("two","Hit"),("minimum","Min"),("absent_exact","Absent"),("missed_exact","Omit")):
                put(f"replay{n}"+m+t,sum(x[str(n)][a][f] for x in d["stored"]["cases"].values()))
        put(f"replay{n}N",sum(z["holm_p"]<.05 for z in d["stored"]["tests"] if z["nfe"]==n))
    put("replayP",next(z["holm_p"] for z in d["stored"]["tests"] if z["nfe"]==4000 and z["baseline"]=="anytime-pareto-local-search" and z["metric"]=="met"),".3f")
    put("twinSources",len(panels[0]["decisions"]))
    put("twinSlots",len(_by_site65(d)))
    put("twinRuns",sum(p["paid"]["full"]["runs"] for p in panels))
    omitted=d["sensitivity"]["omit_domain"]["hpc"]
    put("hpcLeft",omitted["sources"])
    put("hpReach",omitted["reach_difference"])
    check(len(set(omitted["minimum_difference_bounds"]))==1,"Open non-HPC minimum")
    put("hpMinimum",omitted["minimum_difference_bounds"][0])
    for j,metric in enumerate(("reach","minimum")):
        tag=("Hit","Min")[j]
        put("twin"+tag+"P",decisions[j]["holm_p"],".6f")
        for m,a in (("A","full"),("H","epsilon-highs"),("G","nsga-ii")):
            for key,x in (("One",(0,)),("Two",(1,)),("",(0,1))):
                put("twin"+key+tag+m,_total65(d,a,0,metric,x))
            put("end"+tag+m,_total65(d,a,1,metric))
        put("nonHPC"+tag,d["sensitivity"]["omit_domain"]["hpc"]["holm_upper"][metric],".4f")
        put("omit"+tag,max(v["holm_upper"][metric] for v in d["sensitivity"]["omit_source"].values()),".6f")
    for name,x in (("Qual",d["paired"]),("Post",d["posthoc"])):
        put("twin"+name+"N",sum(r["holm_p"]<.05 and r["mean"]>0 for r in x))
        put("twin"+name+"P",max(r["holm_p"] for r in x),".6f")
    for tag,key in (("A","full"),("H","epsilon-highs")):
        put("twinBill"+tag,sum(p["paid"][key]["cpu_usec"] for p in panels)/1.e6,",.0f")
    for k,item in d["global_test"].items():
        for name,col,fmt in (("Cert","closed","d"),("Nfe","evaluations",",d"),("Time","paid_cpu_usec",",.0f"),("Tight","tightness",".3f")):
            put("exact"+k+name,item[col]/1.e6 if name=="Time" else item[col],fmt)
    put("lateWien",next(iter(d["supplementary_witnesses"].values()))["nfe"],",d")
    f=d["factors"]
    put("factorRuns",f["trajectories"],",d")
    put("factorEqual",f["originals_matching"],",d")
    for arm in ("parents","separated"):
        put("pass"+arm,sum(r["test"].startswith(arm) and r["holm_p"]<.05 and r["mean"]>0 for r in f["quality"]))
        for q in ("reach","minimum"):
            flags=[(yes,no) for c in _by_site65(d) for yes,no in zip(c["factors"]["observe"]["4000"]["flags"][q],c["factors"][arm]["4000"]["flags"][q],strict=True)]
            put("solo"+arm+q+"Yes",flags.count((True,False)))
            put("solo"+arm+q+"No",flags.count((False,True)))
        put("cost"+arm,mean(c["factors"]["observe"]["4000"]["cpu_s"]-c["factors"][arm]["4000"]["cpu_s"] for c in _by_site65(d)),".3f")
    put("factorP",f["decisions"]["parents.4000.minimum"]["holm_p"][0],".1f")
    over=[u["factors"]["observe"] for u in _by_site65(d)]
    check(len(over)==34 and all(r["4000"]["overflow"]==r["16000"]["overflow"] and
              r["4000"]["overflow_updates"]==r["16000"]["overflow_updates"] for r in over),
          "Overflow timing on both windows")
    put("overflowN",sum(r["16000"]["overflow"] for r in over),",d")
    for key,name in (("separated","Tries"),("separated_updates","Changes"),("overflow_updates","Extra")):
        put("factor"+name,sum(v["factors"]["observe"]["4000"][key] for v in _by_site65(d)),",d")
    for op in ("parents","opening"):
        put("starOp"+op,sum(q["observe"]["first_by_operation"].get(op,0) for k,q in f["exposure"].items() if "star" in k))
    for tag,op in (("NoParents","parents"),("Contiguous","separated")):
        put("starWithout"+tag,sum(q[op]["reach"] for k,q in f["exposure"].items() if "star" in k))
    for tag,a in (("A","affine"),("L","local"),("N","nsga2"),("S","sample")):
        for j in (0,1):
            for key in ("hit","min","joint"):
                put(f"chain{tag}{j}{key}",_arm65(d,a,j,"p95_"+key))
    put("chainAll",d["app"]["all_settings"]["arms"]["affine"]["4000"]["p95_min"])
    put("chainOps",len({o[0] for c in d["operators"].values() for o in c}))
    for j in (2,3):
        put("chainPayload"+str(j),2*d["operators"]["fbnet-b-imagenet"][j-1][1],",d")
    put("chainFixed",d["package"]["by_target"]["fixed"]["closed"])
    put("chainProof",d["traffic"]["closed"])
    for grid,label in (("nominal","Norm"),("swing","Swing")):
        for key,tag in (("linear","L"),("n2","N"),("n3.53","H")):
            put("flow"+label+tag,sum(r[key][2]<1 for r in d["work"][grid].values()))
    inc=[x for x in d["work"]["swing"].values() if x["linear"][0]>1]
    put("flowUp",len(inc))
    for key,tag in (("chosen","Comb"),("temperature_only","Temp"),("strain_only","Strain"),("interaction","Joint")):
        put("flow"+tag,mean(r["n1-Q90"][key][1] for r in inc),".4f")
    for key,tag in (("n1-Q0","Constant"),("n1-Q50","Medium"),("n2-Q90","Quad"),("n3.53-Q90","Power")):
        put("flow"+tag,mean(r[key]["chosen"][1] for r in inc),".4f")


def _strip65(p,word,x,y,w,h):
    """One equal-width cell per service, colored by execution site."""
    for i,b in enumerate(word):
        l=x+w*i/len(word)
        u=x+w*(i+1)/len(word)
        col="sky!14" if b=="A" else "sea"
        p.lines.append(fr"\fill[{col}] ({l:.3f},{y-h:.3f}) rectangle ({u:.3f},{y+h:.3f});")
        p.line(l,y-h,l,y+h,"white",.26)


def _joint66(d,zh):
    p=Plot(zh,"8.1",9.4)
    tx=p.word
    c=_site66(d,12)
    nominal,swing=[d["bounds"]["Q1/"+model][c] for model in ("nominal","swing")]
    common=d["joint"][c]["both"]
    swing=d["joint"][c]["refinement"]|dict(threshold=swing["threshold"])
    spec=(tx("Nominal","名义工况"),tx("High swing","高摆幅"),tx("Shared","共用排程"))
    p.text(.02,3.77,tx(r"\textbf{STAR 12}   /   48 services",r"\textbf{STAR 12}   /   48 个服务窗"),"west")
    for x,t,col in ((5.26,"A","sky!14"),(6.51,"B","sea")):
        p.lines.append(fr"\fill[{col}] ({x},3.665) rectangle ({x+.22},3.875);")
        p.text(x+.33,3.77,t,"west")
    p.text(8.21,3.77,r"$k^\star$")
    x,w=1.76,5.94
    for i,r in enumerate((nominal,swing,common)):
        y=3.24-.52*i
        _strip65(p,r.get("feasible",r.get("word")),x,y,w,.158)
        p.text(.02,y,spec[i],"west","ink" if i!=2 else "sea")
        p.text(8.21,y,r"\textbf{"+str(r["upper"])+"}",color="ink" if i!=2 else "sea")
    for i in (1,8,16,24,32,40,48):
        l=x+(i-.5)*w/48
        p.line(l,1.98,l,1.91,"ink")
        p.text(l,1.73,str(i))
    p.line(.02,1.44,8.38,1.44)
    p.text(.02,1.11,tx(r"Shared range / limit ($\ue$)",r"共用排程应变范围 / 限值（$\ue$）"),"west")
    p.text(4.75,1.11,spec[0])
    p.text(7.2,1.11,spec[1])
    p.text(.02,.64,tx("Direct 3-D replay","三维直接回放"),"west","sea")
    for i,(k,r) in enumerate((("nominal",nominal),("swing",swing))):
        f=next(u[5] for u in d["bridge"] if u[0]==c and u[1]==k and u[2]==common["word"])
        p.text(4.75+2.45*i,.64,fr"\textbf{{{f:.2f}}} / {r['threshold']:.2f}",color="sea")
    return p.finish("jointdesign",tx(
        r"A shared assignment needs one extra round trip. Cells mark dies in service order. The three rows meet two nominal tests, eight high-swing tests and all ten, respectively. Values below use the base grid and linear patch elements.",
        r"共用分配多需一次往返。各格按服务顺序标出芯粒。三行依次满足名义两项、高摆幅八项和全部十项，数值按基本网格与局部一次单元列示。"))


def _network66(d,xdata,zh):
    p=Plot(zh,"8.0",9.2)
    tx=p.word
    name="fbnet-b-imagenet"
    u=xdata["fb"]["primary"][name]["base"]["choices"]["p95"]
    q,b=u["minimum_k"],u["minimum_bytes"]
    r=dict(case=name,minimum_k_word=q["word"],minimum_k=q["switches"],bytes_at_k_witness=q["bytes"],
           word=b["word"],k=b["switches"],upper=b["bytes"])
    ops=d["operators"][r["case"]]
    n=len(ops)
    x,w=.9,7.32
    p.text(.0,5.25,tx(r"\textbf{FBNet-B}   /   payload per boundary (kB)",r"\textbf{FBNet-B}   /   各算子边界输出张量（kB）"),"west")
    f=p.grid(x,2.96,w,1.84,(0,430),(0,200,400))
    for i in range(1,n):
        z=x+i*w/n
        height=2*ops[i-1][1]/1000
        p.line(z,f(0),z,f(height),"grayline",3.2)
        p.line(z-.056,f(height),z+.056,f(height),"ink",1.)
    for i in (2,3,7,11,15,19,23):
        p.text(x+i*w/n,2.68,str(i))
    for ii,(field,m,b,descr,col) in enumerate((("minimum_k_word","minimum_k","bytes_at_k_witness",tx("Fewest handoffs","换芯次数最少"),"rust"),
                                            ("word","k","upper",tx("Fewest bytes","传输字节最少"),"sea"))):
        y=1.66-1.19*ii
        p.text(0,y+.43,descr,"west",col)
        p.text(8.26,y+.43,fr"{r[m]}  /  \textbf{{{r[b]:,} B}}","east",col)
        _strip65(p,r[field],x,y,w,.137)
        for i in range(1,n):
            if r[field][i]!=r[field][i-1]:
                z=x+i*w/n
                p.line(z,y-.16,z,y+.175,col,.83)
                p.mark(z,y-.236,col,ii,.062)
                p.mark(z,f(2*ops[i-1][1]/1000)+.055+ii*.127,col,ii,.057)
    return p.finish("network",tx(
        r"FBNet-B at 40 ms and 95\% recovery. Bar heights give payloads (1 kB = 1,000 bytes). Offset circles and squares identify transfers. Delaying the first transfer by one stage avoids a large tensor.",
        r"FBNet-B 在 40 ms 和 95\% 降幅目标下的两种选择。柱高表示张量大小（1 kB = 1,000 字节）。错开的圆点和方块标明传输边界。首个边界后移一级，避开了大张量。"))


def _grid66(d,x,zh):
    tx=lambda a,b:b if zh else a
    rows=[[tx("Profile","工况"),tx("Pitch","间距"),r"$h$",tx("Pass","通过"),r"$\sum k^\star$",tx("Pass","通过"),r"$\sum k^\star$"],
           r"\midrule"]
    rows[:0]=[r" & & & \multicolumn{2}{c}{Q1} & \multicolumn{2}{c}{Q2}\\",
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}"]
    for g in ("nominal","swing","time","space","joint"):
        _,dx,dt=d["grids"][g]
        line=[tx("Nominal","名义") if g=="nominal" else tx("Swing","高摆幅"),f"{dx:g}",f"{dt:g}"]
        for order in ("Q1","Q2"):
            a=[r["upper"] for r in x["bounds"][order+"/"+g].values() if r["upper"] is not None]
            line.extend([str(len(a)),str(sum(a))])
        rows.append(line)
    rows.append(r"\midrule")
    for field,label in (("refinement",tx("Swing, eight checks","高摆幅八项")),
                        ("both",tx("Both loads, ten checks","两工况十项")),
                        ("spatial",tx("Both loads, sixteen checks","两工况十六项")),
                        ("enclosed",tx("Add face constraints (20)","增设位移边界二十项"))):
        if field in ("spatial","enclosed"):
            plans=x["spatial"]["cases"]
            if field=="enclosed":
                plans=plans | x["enclosed"]
        else:
            plans={k:r[field] for k,r in x["joint"].items()}
        ks=[v["upper"] for v in plans.values() if v["upper"] is not None]
        rows.append([r"\multicolumn{3}{l}{"+label+"}",r"\multicolumn{2}{c}{"+str(len(ks))+"/16}",
                     r"\multicolumn{2}{c}{"+r"$\sum k^\star="+str(sum(ks))+"$}"])
    return table("grids",tx("Minimum handoffs under fixed 3-D strain limits","固定三维应变限值下的最低换芯预算"),
                 "lrrrrrr",rows,tx(
        r"Pitch (mm), step $h$ (ms). Sums cover feasible cases. The 16 checks add Q1 and Q2 at nominal $(0.340,0.0625)$, $(0.2833,0.0625)$ and swing $(0.2833,0.25)$. At each load's finest pitch, trilinear transfer to both ends or all faces of a Q1 patch brings the total to 20.",
        r"全局间距（mm）与步长（ms）。仅对可行案求和。十六项在十项基础上增加名义 $(0.340,0.0625)$、$(0.2833,0.0625)$ 和高摆幅 $(0.2833,0.25)$ 的 Q1、Q2。在各载荷最细网格上将全局位移三线性插值至 Q1 补丁两端面或全部六面，合计二十项。"),tabsep=2.0)


def _direct_table66(x,zh):
    tx=lambda a,b:b if zh else a
    data=x["search"]
    seq=data["totals"]
    rows=[[tx("4K search","4K 搜索"),tx("Pass","达标"),r"$k^\star$","HV",r"$p_{\rm HV}$",tx("CPU (s)","CPU (s)")],
          r"\midrule"]
    for k,desc in (("direct",tx("3-D guided","三维引导")),("unpriced",tx("No pricing","关闭定价")),
                   ("one-parent",tx("One parent","单亲")),("nsga-direct","NSGA-II")):
        t=seq[k]
        p=next((r["holm_p"] for r in data["secondary"] if r["test"]==k+".hv"),None)
        fields=[desc,str(t["reach"]),str(t["minimum"]),f"{t['hv']:.5f}",
                "--" if p is None else f"{p:.4f}",f"{t['cpu']/data['denominator']:.2f}"]
        rows.append([r"\textbf{"+q+"}" for q in fields] if k=="direct" else fields)
    return table("guided",tx("Direct search on the same 3-D kernel","同一三维响应核上的直接搜索"),
            "lrrrrr",rows,tx(
        r"Pass and minimum count ($k^\star$) out of 140 feasible trials. HV and mean search CPU time cover all 160 trials. Two-sided paired tests use 16 executions, with Holm adjustment across three controls and three outcomes (pass, minimum and HV).",
        r"达标和命中最低次数（$k^\star$）按 140 个可行位置计，HV 和平均搜索 CPU 时间计入全部 160 次。以 16 条轨迹配对做双侧检验，三对照与三指标（达标、最低、HV）共九项作 Holm 校正。"),tabsep=1.9)


def _two_windows65(d,zh):
    tx=lambda a,b:b if zh else a
    head=tx("Method","方法")
    rows=[r" & \multicolumn{5}{c}{4K} & \multicolumn{5}{c}{16K} & "+tx("Total","合计")+r" \\",
          r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
          [head,*([r"HV$\uparrow$",r"AUC$\uparrow$",r"$D^+\!\downarrow$",tx("Hit","达标"),tx("Min","最低")]*2),tx("core-s","核秒")],r"\midrule"]
    for a in METHODS:
        row=[tex_method(a)]
        for j in (0,1):
            values=[mean(v["scores"][a][j][i] for v in _by_site65(d)) for i in range(3)]
            scores=[f"{values[0]:.5f}",f"{values[1]:.5f}",f"{1000*values[2]:.3f}"]
            scores+= [str(_total65(d,a,j,metric)) for metric in ("reach","minimum")]
            row+=[r"\textbf{"+s+"}" if a=="full" else s for s in scores]
        row.append(f"{sum(v['paid'][a]['cpu_usec'] for v in d['panels'])/1.e6:,.0f}")
        rows.append(row)
    return table("twowindows",tx("Frontier quality and budget decisions for two disjoint windows per source",
        "每个来源两个不重叠窗口的前沿质量与预算决策"),"lrrrrrrrrrrr",rows,tx(
        r"Hit and Min count target attainment and attainment at the certified minimum, respectively. Bold marks the best means or counts. $D^+=10^3$ IGD$^+$. Quality averages over ten seeds, then windows, then 17 sources. 4K is a prefix. Costs sum 340 full runs, each including setup and verification.",
        r"达标与最低分别统计达到目标、在已证最低档达到目标的次数。粗体为最优均值或次数。$D^+=10^3$ IGD$^+$。先平均十个种子，再平均两窗，最后对 17 个来源等权。4K 为 16K 的前缀。费用为 340 次整轨合计，含建核与复核。"),wide=True,tabsep=3.2)


def _factor65(d,zh):
    tx=lambda a,b:b if zh else a
    rows=[r" & \multicolumn{2}{c}{4K} & \multicolumn{2}{c}{16K} \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
          [tx("Search","搜索"),*([tx("Hit/Min","达标/最低"),"AUC"]*2)],r"\midrule"]
    for a,l in zip(("observe","separated","parents","both"),tx(("Full","Contiguous","Parents off","Both off"),("完整","仅连续","无父代","两者均关")),strict=True):
        row=[l]
        for c in ("4000","16000"):
            v=[p["factors"][a][c] for p in _by_site65(d)]
            row+=[str(sum(i["reach"] for i in v))+"/"+str(sum(i["minimum"] for i in v)),f"{mean(i['hv_auc'] for i in v):.6f}"]
        rows.append(row)
    return table("factor",tx("Separating window shape from recombination","窗口形状与父代重组的独立作用"),"lrrrr",rows,tx(
        r"Same 340 runs and targets as the two-window study. Contiguous replaces separated edits with contiguous edits. Disabling parents also disables the overflow step.",
        r"沿用双窗 340 个位置和原目标。仅连续将分离编辑改为连续编辑。关闭父代时一并关闭依赖父代的溢出检查。"),tabsep=1.8)


def _frame66(x,zh):
    tx=lambda a,b:b if zh else a
    s=x["fb"]["study"]["summaries"]
    line1=tx("40 ms","40 ms")
    line2=tx("Six settings","六种配置")
    flat=[(c,m) for c,profiles in x["fb"]["primary"].items()
          for m,r in profiles.items() if m+"/p95" in s and r["choices"]["p95"]["kmin"]==0]
    check(flat==[("fbnet-c-imagenet","fast")],"All-A endpoint changed in the six profiles")
    rows=[r"&\multicolumn{3}{c}{"+line1+r" $(n=30)$} &\multicolumn{3}{c}{"+line2+r" $(n=180)$}\\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
          [tx("4K search","4K 搜索"),*([r"$k$",r"$k,b$",r"$b$"]*2)],r"\midrule"]
    for k,label in (("joint",tx("Joint pricing","联合定价")),("count",tx("No byte cue","关闭字节")),
                    ("unpriced",tx("No pricing","关闭定价")),("affine",tx("Strain order","应变排序")),
                    ("local",tx("Local order","局部顺序")),("nsga2",r"NSGA-II $(J,k)$"),
                    ("nsga3d",r"NSGA-II $(J,k,b)$"),("sample",tx("Uniform","均匀抽样"))):
        row=[label]+[str(s[v+"/p95"]["totals"][k][metric]) for v in ("base","all")
                     for metric in ("count","lex","global_bytes")]
        rows.append([r"\textbf{"+q+"}" for q in row] if k=="joint" else row)
    return table("frame",tx(r"Transfer and payload targets at 95\% strain recovery",
                            r"95\% 应变降幅下的换芯与流量目标"),"lrrrrrr",rows,tx(
        r"Minimum count ($k$), least bytes at that count ($k,b$), or least bytes overall ($b$). Tests pair three chain means over ten seeds. Of 18 chain--setting pairs including the reference, only C at 20 ms has all-A optimal.",
        r"$k$、$k,b$ 和 $b$ 分别统计命中最低次数、该档最少字节和全局最少字节的次数。按三条链配对，各取十种子均值。含基本配置的 18 个组合中，仅 C 在 20 ms 下全 A 最优。"),tabsep=1.5)
COUPON_RESULT = "bac05fe3a5a10651fb13fe08332573b93603f2863673a656ef524a8d85c261f2"


def validate_loop(loop):
    check(digest(encode(loop))==COUPON_RESULT and loop["heldout_strain_range_label"]==0.015,
          "Different held-out specimen")
    trace = loop["observed_samples"]
    check(len(trace)==65 and all(len(row)==3 for row in trace), "Coupon branches")
    x,up,down=zip(*trace)
    observed=loop["observed"]
    near(max(up+down),observed["positive_peak_MPa"],"Coupon maximum")
    near(min(up+down),observed["negative_peak_MPa"],"Coupon minimum")
    width = [a-b for a,b in zip(up,down)]
    near(500*math.fsum((b-a)*(p+q) for a,b,p,q in zip(x,x[1:],width,width[1:])),
         observed["work_kJ_m3"],"Coupon loop area")
    check(set(loop["models"])=={"steady","steady-plus-primary"}, "Material models")
    for info in loop["models"].values():
        check(info["fit_steps"]==384 and info["holdout_steps"]==768 and info["converged"],"Refinement")
        errors=[(a-b)**2 for obs,pred in zip(trace,info["samples"],strict=True)
                for a,b in zip(obs[1:],pred,strict=True)]
        near(math.sqrt(mean(errors)),info["trace_RMSE_MPa"],"Held-out loop RMSE")
        for name in observed:
            near(info["predicted"][name]-observed[name], info["signed_error"][name],"Coupon deviation")


def placements(inputs):
    rows = inputs["physical_pairs"]
    changed = {k for k,r in rows.items() if r["candidate"].split(":")[0]!=r["control"].split(":")[0]}
    edge="wf-varlociraptor-16scatter-64/half"
    check(len(rows)==13 and changed=={edge} and rows[edge]["candidate"].startswith("edge:")
          and all(r["control"].startswith("interior:") for r in rows.values()),"Matched die placements")
    joint=inputs["joint"]
    check(len(joint)==12 and all(r["control"].startswith("interior:") and
          r["schedule"].startswith("interior:") and r["schedule"]==r["evidence"]["candidate"]
          for r in joint.values()),"Joint selection must keep the interior layout")
    return len(rows)-len(changed),len(changed),len(joint)


class Plot:
    """An inline TikZ plate. All geometry is in centimetres, all text remains selectable."""
    def __init__(self, zh, font="8.4",leading=9.6):
        self.zh = zh
        self.lines = [r"\begin{figure}[!t]\centering",
                      r"\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={inner sep=0pt,font=\sffamily\fontsize{%s}{%s}\selectfont}]"%(font,leading),
                      r"\definecolor{ink}{HTML}{172F49}\definecolor{sea}{HTML}{00695F}\definecolor{rust}{HTML}{AF421A}",
                      r"\definecolor{gold}{HTML}{855C12}\definecolor{sky}{HTML}{225D9B}\definecolor{grayline}{HTML}{C6D1D9}",
                      r"\definecolor{plum}{HTML}{784475}"]

    def word(self,en,zh):
        return zh if self.zh else en

    def text(self,x,y,content,anchor="center",color="ink"):
        self.lines.append(fr"\node[anchor={anchor},text={color}] at ({x:.3f},{y:.3f}) {{{content}}};")

    def line(self,x,y,u,v,color="grayline",width=.4):
        self.lines.append(fr"\draw[{color},line width={width}pt] ({x:.3f},{y:.3f}) -- ({u:.3f},{v:.3f});")

    def mark(self,x,y,color,shape=0,r=.047):
        if shape == 1:
            path = f"({x-r:.3f},{y-r:.3f}) rectangle ({x+r:.3f},{y+r:.3f})"
        elif shape == 2:
            path = f"({x:.3f},{y+r*1.35:.3f}) -- ({x-r*1.3:.3f},{y-r:.3f}) -- ({x+r*1.3:.3f},{y-r:.3f}) -- cycle"
        else:
            path = f"({x:.3f},{y:.3f}) circle ({r:.3f})"
        self.lines.append(fr"\fill[{color}] {path};")

    def grid(self,x,y,w,h,limits,ticks,*,fmt="g"):
        def ordinate(value):
            lo,hi = limits
            check(lo <= value <= hi, f"Point outside chart range {value}")
            return y+(value-lo)*h/(hi-lo)
        for t in ticks:
            v = ordinate(t)
            self.line(x,v,x+w,v,"ink" if t==0 else "grayline",.55 if t==0 else .36)
            self.text(x-.12,v,format(t,fmt),"east")
        return ordinate

    def wide(self,label,caption):
        return self.finish(label,caption).replace("{figure}","{figure*}")

    def finish(self,label,caption):
        return "\n".join([*self.lines,r"\end{tikzpicture}",r"\caption{"+caption+r"}\label{fig:"+label+"}",r"\end{figure}"])


def package_plot(data,zh):
    p=Plot(zh)
    macro=data["response"]["physics"]["wluf-two-layouts"]
    section=macro["section"]
    check(section["post_stack_um"]==[10,7,2,5] and section["die_thickness_um"]==50 and
          section["section_pitch_um"]==30 and section["post_diameter_um"]==20,"Local geometry")
    check(data["response"]["boundaries"]==[[0,0]]+[[r,q] for r in (.175,.35,.525,.7,.85,1)
          for q in (-.25,0,.5,1)],"Mechanical envelope")
    tx=p.word
    # Cross section, a thin in-plane patch and the two independent inputs to the local solve.
    p.lines += [r"\draw[fill=ink!9,draw=ink] (.05,4.66) rectangle (5.12,5.08);",
                r"\draw[fill=sky!13,draw=ink] (.26,5.49) rectangle (2.39,5.95);",
                r"\draw[fill=sky!13,draw=ink] (2.78,5.49) rectangle (4.91,5.95);"]
    for n in range(2):
        for j in range(6):
            x=.42+2.52*n+.325*j
            col="rust" if n==1 and j==5 else "ink!68"
            p.lines.append(fr"\fill[{col}] ({x:.3f},5.08) rectangle ({x+.16:.3f},5.49);")
            p.line(x,5.285,x+.16,5.285,"white",1.15)
    p.text(1.325,5.72,tx("Die A","芯粒 A"))
    p.text(3.845,5.72,tx("Die B","芯粒 B"))
    p.text(2.585,4.87,tx("Silicon carrier","硅载板"))
    p.lines.extend([r"\draw[rust,densely dashed] (4.81,5.56) -- (5.97,6.05) (4.81,5) -- (5.97,4.53);",
                    r"\draw[rust,line width=.72pt] (4.48,5) rectangle (4.81,5.56);",
                    r"\draw[draw=ink!60,fill=grayline!18] (5.97,4.53) rectangle (7.49,6.05);"])
    for j in range(3):
        for i in range(3):
            p.mark(6.23+.5*i,4.79+.5*j,"rust" if i+j==4 else "ink",0,.122)
    p.lines.append(r"\draw[rust,line width=.8pt] (7.23,5.79) circle (.19);")
    p.text(7.94,5.54,r"$3\!\times\!3$")
    p.text(7.94,5.13,tx("patch","局部"))
    # Opposed arrows identify tangential and normal relative motion.
    p.line(.49,6.18,1.63,6.18,"ink,<->",.68)
    p.text(1.78,6.18,tx("Slip","滑移"),"west")
    p.line(2.585,5.11,2.585,5.46,"rust,<->",.7)
    p.line(2.585,5.46,2.585,6.18,"rust,densely dotted",.5)
    p.line(2.585,6.18,3.29,6.18,"rust",.5)
    p.text(3.41,6.18,tx("Opening","法向开口"),"west","rust")
    for j,(title,mechanism,opening) in enumerate((
        (tx("Reduced","降阶模型"),tx("Two strips","双向条带"),tx(r"Spring closure $(r,q)$",r"弹簧平衡 $(r,q)$")),
        (tx("3-D solid","三维实体"),tx("Integrated shear","剪切积分"),tx(r"Normal opening $\delta_z$",r"实算开口 $\delta_z$")))):
        mid=2.07+4.26*j
        color="ink" if not j else "sea"
        p.line(mid-1.98,4.25,mid+1.98,4.25,color,.86)
        p.text(mid,3.95,r"\textbf{"+title+"}",color=color)
        p.text(mid,3.5,mechanism+(r" $\to s_x,s_y$" if j else r" $\to\delta_x,\delta_y$"))
        p.text(mid,3.07,opening)
        p.line(mid,2.80,mid,2.55,color,.6)
        p.line(mid,2.55,4.2,2.55,color,.6)
    p.line(4.2,2.55,4.2,2.16,"ink,->",.68)
    p.text(4.2,1.92,tx(r"Shared patch $\to$ outer-joint solder strain",
                         r"同一局部模型 $\to$ 外角焊点法向应变"))
    p.line(.12,1.62,8.24,1.62)
    p.text(4.2,1.36,tx(r"Range at each corner $\to$ worst range $J_\ell$",
                          r"各角点的峰谷差 $\to$ 最大应变范围 $J_\ell$"))
    return p.finish("physical",tx(
        r"The two models share a solder patch. Strips predict tangential slip, whereas the solid supplies integrated shear and normal opening. The inset locates the outer joint.",
        r"两条路径共用焊点局部模型。条带预测切向滑移，实体提供积分剪切和法向开口。右上为外角焊点位置示意。"))


def intro_plot(data,zh,headroom,alternative):
    p=Plot(zh,"8.25",9.5)
    e=data["matched"]["pairs"][LEAD]
    volume=headroom["pairs"]
    first,second=[volume[k+"/"+LEAD] for k in ("strain","joint")]
    check(first["control"]==second["control"],"Different leading solid controls")
    ctrl,low,joint=[headroom["records"][k] for k in
                    (first["control"],first["candidate"],second["candidate"])]
    check([r["candidate"] for r in (ctrl,low,joint)]==
          [e["control"],e["candidate"],alternative["schedule"]],"Different lead schedules")
    t=dict(control_peak_K=ctrl["peak"],peak_K=low["peak"],
           control_ue=ctrl["grids"]["time-fine"]["corners"],policy_ue=low["grids"]["time-fine"]["corners"],
           gain_ue=first["gains"]["objective"]["time-fine"])
    tx=p.word
    p.text(.01,5.29,tx(r"\textbf{Assignment of 64 windows}",r"\textbf{64 个服务窗的芯粒分配}"),"west")
    for n,c in enumerate("AB"):
        p.mark(5.58+n*.77,5.29,("sky!14","sea")[n],1,.085)
        p.text(5.75+n*.77,5.29,c,"west")
    p.text(7.81,5.29,"$k$")
    strings=[e["control"],e["candidate"],alternative["schedule"]]
    check([ring_count(s) for s in strings]==[30,30,32] and all(s.startswith("interior:") for s in strings),
          "Intrepid choices")
    for i,word in enumerate(strings):
        y=4.88-i*.385
        p.text(.04,y,("$x_T$","$x_S$","$x_D$")[i],"west",("rust","sea","sky")[i])
        for j,bit in enumerate(word.split(":")[1]):
            x=.69+.104*j
            color="sky!14" if bit=="A" else "sea"
            p.lines.append(fr"\fill[{color}] ({x:.3f},{y-.126:.3f}) rectangle ({x+.100:.3f},{y+.126:.3f});")
        p.text(7.81,y,str(ring_count(word)))
    p.lines.append(r"\fill[sky!5] (4.35,.22) rectangle (7.98,3.10);")
    y=p.grid(.79,.87,7.18,2.23,(650,816),(650,700,750,800))
    p.text(.01,3.56,tx(r"Normal range ($\ue$)",r"法向应变范围（$\ue$）"),"west")
    for j,key in enumerate(("control_peak_K","peak_K")):
        x=3.91+2.16*j
        p.mark(x,3.56,("rust","sea")[j],j,.062)
        p.text(x+.15,3.56,("$x_T$","$x_S$")[j]+f" {t[key]:.3f} K","west")
    for j,(a,b) in enumerate(zip(t["control_ue"],t["policy_ue"],strict=True)):
        x=1.15+j*.914
        p.line(x,y(a),x,y(b),"ink!44",1.4)
        p.mark(x,y(a),"rust",0,.059)
        p.mark(x,y(b),"sea",1,.049)
        p.text(x,.61,str(j+1))
        if j in (6,2):
            v=a if j==6 else b
            col="rust" if j==6 else "sea"
            p.lines.append(fr"\draw[{col},line width=.72pt] ({x:.3f},{y(v):.3f}) circle (.106);")
            p.text(x,y(v)+.266,r"\textbf{"+f"{v:.1f}"+"}",color=col)
    p.text(2.55,.27,tx("Corners on A","芯粒 A 角点"))
    p.text(6.20,.27,tx("Corners on B","芯粒 B 角点"))
    p.line(4.35,.14,4.35,3.09,"ink!30,densely dashed",.4)
    p.line(.02,.02,8.03,.02)
    for j,(name,gain,ratio) in enumerate((
            ("S",t["gain_ue"],r"$[%.5f,%.5f]$"%tuple(volume["strain/"+LEAD]["ratios"]["norton-kelvin-service-Q90"])),
            ("D",second["gains"]["objective"]["time-fine"],
             r"$[%.5f,%.5f]$"%tuple(volume["joint/"+LEAD]["ratios"]["norton-kelvin-service-Q90"])))):
        v=-.68-j*.39
        if not j:
            for xpos,label in zip((.02,1.91,3.40,6.37),tx([r"vs. $x_T$",r"$\Delta k$",r"$\Delta J$ ($\ue$)",r"Work ratio"],
                   [r"相对 $x_T$",r"$\Delta k$",r"$\Delta J$（$\ue$）","耗散比"])):
                p.text(xpos,-.25,label,"west" if xpos==.02 else "center")
        col=("sea","sky")[j]
        p.text(.16,v,"$x_"+name+"$","west",col)
        p.text(1.91,v,"$+2$" if j else "$0$",color=col)
        p.text(3.40,v,f"$-{gain:.1f}$",color=col)
        p.text(6.37,v,ratio,color=col)
    check([t[k].index(max(t[k]))+1 for k in ("control_ue","policy_ue")]==[7,3],"Intrepid extremal corners")
    return p.finish("lead",tx(
        r"Intrepid 2010, 640 ms. Service adds 25 W for 320 ms in total, with 1.0714 W idle per die. Circles mark the critical corners of $x_T$ and $x_S$ (SW, NW, SE, NE per die). All use the time-refined solid and Norton--Kelvin flow at 90 kJ/mol.",
        r"Intrepid 2010 的 640 ms 周期。每片空闲功率为 1.0714 W，服务附加 25 W，累计 320 ms。圆圈标出 $x_T$、$x_S$ 的控制角点，每片依次为西南、西北、东南、东北。三条排程均用时间加密的实体模型及 90 kJ/mol 的 Norton--Kelvin 本构。"))


def signal_plot(data,zh):
    p=Plot(zh,"8.35",9.5)
    rows=data["signals"]
    a,b=rows[0][2:4]
    x=lambda k:1.03+7.14*k/640
    for n,(_,site,i,j,mag,_,signal) in enumerate(rows):
        off=3.09 if n==0 else .61
        color=("rust","sea")[n]
        y=p.grid(1.03,off,7.14,1.76,(50,112),(60,80,100))
        p.lines.append(fr"\node[rotate=90,text=ink] at (.115,{off+.88:.3f}) {{$\ue$}};")
        heading=("$x_1$","$x_2$")[n]+p.word("  corner ","  角点 ")+str(site)
        p.text(.03,off+2.07,heading,"west",color)
        p.text(4.22,off+2.07,fr"${.25*i:g}\to{.25*j:g}$ ms")
        p.text(8.2,off+2.07,fr"\textbf{{{mag:.3f}}} $\ue$","east",color)
        for tick in (a,b):
            p.line(x(tick),off,x(tick),off+1.74,"rust!58,densely dashed",.52)
        if n:
            # Keep both old instants and the original channel visible on the second schedule.
            old=[v/1e5 for v in data["old_corner"]]
            check(len(old)==len(signal)==640 and abs(abs(old[a]-old[b])-rows[0][5])<=1.01e-5
                  and max(old)-min(old)<mag,"Transferred corner or extreme changed")
            trail=" ".join(f"({x(k):.4f},{y(v):.4f})" for k,v in enumerate(old))
            p.lines.append(fr"\draw[rust!84,line width=.55pt,dash pattern=on 1.9pt off 1pt,line join=round] plot coordinates {{{trail}}};")
        points=" ".join(f"({x(k):.4f},{y(v):.4f})" for k,v in enumerate(signal))
        p.lines.append(fr"\draw[{color},line width=.62pt,line join=round] plot coordinates {{{points}}};")
        if n:
            for k in (a,b):
                p.mark(x(k),y(old[k]),"white",1,.087)
                p.mark(x(k),y(old[k]),"rust",1,.061)
        for k in (i,j):
            p.mark(x(k),y(signal[k]),"white",0,.103)
            p.mark(x(k),y(signal[k]),color,0,.077)
    for tick in range(0,161,40):
        p.text(x(4*tick),.39,str(tick))
    p.text(4.4,-.005,p.word("Time in frame (ms)","帧内时刻 (ms)"))
    return p.finish("wave",p.word(
        r"Normal strain on Intrepid 2009, interior layout. Circles mark the peak and valley of each critical history. At the old instants on $x_2$, corner 6 (dashed, squares) spans $@@row@@\,\ue$, a lower bound on the range now set by corner 4.",
        r"Intrepid 2009 内侧布局的法向应变。圆点标出控制角点的峰与谷。竖线为原极值时刻，$x_2$ 在角点 6（虚线，方块）的对应差值为 $@@row@@\,\ue$，是新控制角点 4 给出的范围的下界。").replace("@@row@@",f"{rows[0][5]:.3f}"))


def tex_method(k):
    return METHOD[k].replace("ε",r"$\epsilon$")


def progress_figure(e,zh):
    p=Plot(zh,"8.45",9.5)
    txt=p.word
    main=e["fixed"]
    p.text(.04,5.34,txt(r"\textbf{(a) Mean HV, 12 development calendars}",
                        r"\textbf{(a) 12 条开发轨迹的平均超体积}"),"west")
    x=lambda t:.87+(t-.5)*6.22/15.5
    p.lines.append(fr"\fill[sky!6] ({x(.5):.3f},.81) rectangle ({x(4):.3f},4.91);")
    y=p.grid(.87,.81,6.22,4.10,(.185,.25),(.19,.20,.21,.22,.23,.24,.25),fmt=".2f")
    p.line(x(4),.81,x(4),4.91,"ink!72,densely dashed",.62)
    styles=(("sea","solid"),("rust","solid"),("ink","densely dashed"),("sky","solid"),
            ("plum","densely dashed"),("gold","dash dot"),("black!63","densely dotted"))
    for j,k in reversed(list(enumerate(METHODS))):
        color,line=styles[j]
        data=main["curve"][k]
        check(len(data)==32,"Expected all 500-evaluation samples")
        path=" ".join(f"({x((i+1)/2):.3f},{y(v):.3f})" for i,v in enumerate(data))
        p.lines.append(fr"\draw[{color},{line},line width={1.15 if j<2 else .86}pt,line join=round] plot coordinates {{{path}}};")
        for i in (0,7,15,23,31):
            p.mark(x((i+1)/2),y(data[i]),color,j%3,.062)
    p.lines.append(fr"\draw[sea,line width=.7pt] ({x(4):.3f},{y(main['curve']['full'][7]):.3f}) circle (.121);")
    for k in (.5,2,4,6,8,10,12,14,16):
        p.text(x(k),.52,r"\textbf{"+str(k)+"}" if k in (4,16) else str(k))
    p.text(4.02,.075,txt(r"Unique evaluations ($10^3$)",r"不同排程的评价次数（千次）"))
    p.text(7.65,5.34,txt(r"\textbf{(b) Held-out runs meeting the 90\% target by 4K}",
                        r"\textbf{(b) 留出组在 4K 内取得观测降幅九成的运行次数}"),"west")
    cases=e["extra"]["design"]["external"]["cases"]
    active=[c for c,r in cases.items() if r["effect_ue"]>1.e-6]
    star=sorted(c for c in active if "-star-" in c)
    rest=[c for c in active if c not in star]
    check(len(star)==6 and len(rest)==8 and all("-germline-" in c or "-somatic-" in c for c in rest),"Plot cohorts")
    def series(case,arm):
        return cases[case]["targets"]["90"]["counts"][arm+"/4000"]
    groups=[[c] for c in star]+[star,rest]
    xs=[11.61+i*.635 for i in range(6)]+[15.69,16.96]
    p.text(7.65,4.64,txt("Method","搜索方法"),"west")
    p.text((xs[0]+xs[5])/2,4.93,txt("STAR (10 per ID)","STAR（每条 10 次）"))
    for i,c in enumerate(star):
        p.text(xs[i],4.56,c.split("-")[-2])
    for i,title in enumerate(["STAR","Sarek"],6):
        p.text(xs[i],4.93,title)
        p.text(xs[i],4.56,r"$n="+str(len(groups[i])*10)+"$")
    for j,k in enumerate(METHODS):
        v=4.12-.465*j
        color,line=styles[j]
        p.line(7.65,v,8.09,v,color+","+line,1.16)
        p.mark(7.87,v,color,j%3,.066)
        p.text(8.2,v,tex_method(k),"west",color)
        for i,group in enumerate(groups):
            u=xs[i]
            size=10*len(group)
            hit=sum(y is not None for c in group for y in series(c,k))
            shade=round(4+94*hit/size)
            hw=.293 if i<6 else .57
            p.lines.append(fr"\fill[sea!{shade}] ({u-hw:.3f},{v-.207:.3f}) rectangle ({u+hw:.3f},{v+.207:.3f});")
            p.text(u,v,r"\textbf{"+str(hit)+"}" if i>=6 or hit==size else str(hit),
                   color="white" if shade>=60 else "ink")
    p.line(7.65,1.025,17.53,1.025,"ink!60")
    p.text(7.66,.713,txt("CyclePareto $k$ at 4K","本法 4K 最低达标 $k$"),"west")
    p.text(7.66,.254,txt(r"Certified minimum $k^\star$",r"已证最低次数 $k^\star$"),"west")
    hh=_audit_followups(e)
    for i,group in enumerate(groups):
        u=xs[i]
        found={z for c in group for z in series(c,"full")}
        check(None not in found and (len(found)==1 or i>=6),"Qualifying cap spread")
        minimum={hh[c]["k"] for c in group}
        def interval(s):
            return str(min(s)) if len(s)==1 else f"{min(s)}--{max(s)}"
        differs=found!=minimum and i<6
        if differs:
            p.lines.append(fr"\fill[rust!12] ({u-.294:.3f},.04) rectangle ({u+.294:.3f},.947);")
        p.text(u,.713,interval(found),color="rust" if differs else "ink")
        p.text(u,.254,interval(minimum),color="sea" if differs else "ink")
    return p.wide("trajectory",txt(
        r"(a) HV every 500 evaluations. The ring marks 4K. (b) Hits and fractions by column. Only STAR 13 exceeds the minimum at 4K. Family totals report the range of handoff counts.",
        r"前沿质量与达标情况。（a）每 500 次评价取样，圈出本法 4K 位置。（b）数字为达标数，深浅按各列比例标示。只有 STAR 13 的 4K 最低达标档高于已证最低档。最右两列按来源汇总，末两行列出换芯数范围。"))


def cap_figure(e,zh):
    p=Plot(zh,"8.25",9.25)
    txt=p.word
    z=e["extra"]["cuts"]
    p.text(0,6.58,txt(r"\textbf{(a) Unseen assignments at a fixed count}",r"\textbf{(a) 固定换芯次数下的独立检测点}"),"west")
    x=lambda i: .76+i*1.78
    y=p.grid(.76,3.94,7.12,1.97,(0,1),(0,.5,1))
    for j,(name,col,style) in enumerate(zip(txt(["Bound / score","Top 20 recall","Screened"],
             ["下界/真值","前 20 召回率","排除比例"]),("sea","rust","ink"),("solid","densely dashed","dotted"))):
        s=(.72,3.33,6.07)[j]
        p.mark(s,6.16,col,j,.06)
        p.text(s+.15,6.16,name,"west",col)
        for i,stats in enumerate(z["curve"]):
            if i:
                p.line(x(i-1),y(z["curve"][i-1][j]),x(i),y(stats[j]),col+","+style,1.0)
            p.mark(x(i),y(stats[j]),col,j,.064)
    p.line(.76,y(20/128),7.88,y(20/128),"grayline,dashed",.55)
    p.text(7.84,y(20/128)+.21,txt("Random","随机"),"east")
    for i,size in enumerate(z["sizes"]):
        p.text(x(i),3.70,str(size))
    p.text(4.26,3.35,txt("Retained affine cuts","保留的仿射割数"))
    m=handoff_example(e["extra"])
    p.text(0,2.91,txt(r"\textbf{(b) Snakemake strain by cap} ($\ue$)",
                       r"\textbf{(b) 不同换芯上限下的 Snakemake 应变幅}（$\ue$）"),"west")
    xx=lambda i: .84+i*1.76
    yy=lambda v:.77+(v-25)*.52
    lo,hi=yy(m["U"][3]),yy(m["L"][2])
    p.lines.append(fr"\fill[sea!10] (.76,{lo:.3f}) rectangle (7.92,{hi:.3f});")
    for v in range(25,29):
        p.line(.76,yy(v),7.92,yy(v),"grayline",.35)
        p.text(.61,yy(v),str(v),"east")
    p.line(.76,yy(m["limit"]),7.92,yy(m["limit"]),"rust,densely dashed",.78)
    p.text(1.09,yy(m["limit"])+.185,txt("Limit ","限值 ")+f'{m["limit"]:.2f}',"west","rust")
    p.text(3.22,(lo+hi)/2+.09,txt(r"\textbf{Six required}",r"\textbf{至少六次}"),color="sea")
    for i,v in enumerate(m["U"]):
        u=xx(i)
        if i:
            p.line(u,yy(m["U"][i-1]),u,yy(v),"ink",1.03)
        p.line(u,yy(v),xx(i+1),yy(v),"ink",1.03)
        p.mark(u,yy(v),"sea" if i==3 else "ink",2 if i==3 else 0,.075)
        p.text(u+.74,yy(v)+.191 if i!=3 else yy(v)-.209,(r"$U_6=$" if i==3 else "")+f"{v:.2f}")
        p.text(u,.326,str(i*2))
    p.text(4.34,-.045,txt("Transfer cap per period","每周期换芯上限"))
    # The thin bracket spans budgets still possible after independent count-wise pricing.
    hh=_audit_followups(e)
    p.text(9.03,6.55,txt(r"\textbf{(c) Held-out budgets at the 90\% target}",
                          r"\textbf{(c) 留出组取得九成降幅所需的换芯预算}"),"west")
    x=lambda n:9.91+.477*(n-1)
    y=p.grid(9.65,1.47,7.73,4.17,(0,12),range(0,13,2))
    for n in (9.5,10.5):
        p.line(x(n),1.30,x(n),5.81,"grayline,densely dashed")
    for i,label in ((5,"Sarek"),(10,"R"),(13.5,"STAR")):
        p.text(x(i),6.06,r'\textbf{'+label+'}')
    # The database and the portable JSON enumerate executions in different orders.
    # Fix the drawing order as well as the abscissas so both renderers emit the same plate.
    for case,d in sorted(hh.items()):
        i=int(case.split("-")[-2])
        k=d["k"]
        u=max(d["uses"]["full"][0])
        check(k<=u and all(v==u for v in d["uses"]["full"][0]),"Variable first 4K hit")
        pivot=x(i)
        p.text(pivot,1.13,f"{i:02d}")
        if d["entry"]<k:
            p.line(pivot,y(d["entry"]),pivot,y(k),"ink",.96)
            p.mark(pivot,y(d["entry"]),"ink",1,.053)
        if u!=k:
            p.line(pivot,y(k),pivot,y(u),"rust,dashed",.95)
            p.mark(pivot,y(u),"rust",2,.086)
            p.text(pivot+.24,y(u)+.157,fr"$k={u}$","west","rust")
        p.mark(pivot,y(k),"sea",0,.095)
    for i,(en,zhname,col,shape) in enumerate((
            ("Proved minimum","已证最低","sea",0),("Before join","拼接前下端","ink",1),
            ("4K if higher","4K 超出时","rust",2))):
        u=[9.02,12.13,15.14][i]
        p.mark(u,.77,col,shape,.067)
        p.text(u+.16,.77,txt(en,zhname),"west",col)
    p.text(13.38,.195,txt("Handoffs by execution (R = RASflow)","各条轨迹所需换芯数（R 为 RASflow）"))
    return p.wide("caps",txt(
        r"Pricing and certification. (a) On 128 held-back assignments per count and layout, a bound more than $10^{-7}\,\ue$ above the 16K incumbent screens a schedule. Gray marks chance recall. (b) Below the last dot and at or above the triangle, six transfers are necessary and sufficient. (c) On five STAR traces the square gives the first count left open by pricing. Splitting the ring eliminates every count below the dot. The 4K choice coincides with the dot except on STAR 13.",
        r"从定价到最低预算。（a）每个正换芯档与布局另测 128 条。下界高于 16K 最佳值 $10^{-7}\,\ue$ 以上即排除。灰线为随机召回率。（b）圆点为已闭合的最优值，三角形表示可行上界。色带内最少须换芯六次。（c）五条 STAR 上方块表示定价后尚未排除的最低档。分半核验排除了圆点以下各档。除 STAR 13 外，4K 选择均落在圆点上。"))


def table(label,caption,columns,rows,note="",*,wide=False,tabsep=3.3):
    env = "table*" if wide else "table"
    body = [r if isinstance(r,str) else " & ".join(r)+r" \\" for r in rows]
    return "\n".join([r"\begin{"+env+r"}[!t]\centering",r"\caption{"+caption+r"}\label{tab:"+label+"}",
        fr"\footnotesize\setlength{{\tabcolsep}}{{{tabsep}pt}}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+columns+r"@{}}",
        r"\toprule",*body,r"\bottomrule\end{tabular*}",
        r"\par\smallskip\begin{minipage}{.997\linewidth}\raggedright\footnotesize "+note+r"\end{minipage}" if note else "",
        r"\end{"+env+"}"])


def rules_table(d,zh):
    section = d["layout"]
    u,s,t = (section[k] for k in ("pilot_assumptions","section","trace"))
    check(s["post_stack_materials"]==["Cu","Ni","Ni3Sn4","SnAg"],"Joint stack")
    tx = lambda a,b:b if zh else a
    model=d["models"]
    steady,kv=(model["models"][k] for k in ("steady","steady-plus-primary"))
    rows = [
        (tx("Quantity","物理量"),tx("Value","取值")),r"\midrule",
        (tx("Carrier","载板"),fr"${u['carrier_mm'][0]:g}\times {u['carrier_mm'][1]:g}$ mm, ${s['carrier_thickness_um']}\,\mu$m"),
        (tx("Die side and thickness","芯粒边长与厚度"),fr"${s['die_width_mm']}$ mm, ${s['die_thickness_um']}\,\mu$m"),
        (tx("Local diameter / pitch","局部柱径 / 节距"),fr"${s['post_diameter_um']}/{s['section_pitch_um']}\,\mu$m"),
        (r"Cu/Ni/Ni$_3$Sn$_4$/SnAg",r"$"+"/".join(map(str,s["post_stack_um"]))+r"\,\mu$m"),
        (tx("Underfill","底填料"),fr"${s['underfill_young_GPa']}$ GPa, $\nu_{{\rm P}}={s['underfill_poisson']}$"),
        (tx("Sink and conductance","冷端与换热系数"),fr"${u['bottom_sink_K']}$ K, ${u['bottom_h_W_m2K']}$ W/(m$^2$ K)"),
        (tx("Idle / added service","待机 / 服务增量"),fr"${t['idle_W_per_chip']}/{t['compute_extra_W']}$ W"),
        (tx("Transfer time / energy","换芯时长 / 能耗"),fr"${t['setup_slot_ms']}$ ms, ${t['setup_energy_mJ']}$ mJ"),
        (tx("Effective fraction / fill $k_f$","等效柱占比 / 底填 $k_f$"),fr"${100*u['effective_post_area_fraction']:.1f}\%$, ${u['underfill_thermal_conductivity_W_mK']}$ W/(m K)"),
        (tx("Post conductivities","柱材料导热率"),"/".join(map(str,u["post_thermal_conductivity_W_mK"]))+" W/(m K)"),
        r"\midrule",
        (tx("Work model","耗散模型"),tx("Norton / Norton + Kelvin","Norton / 加 Kelvin")),
        (r"$E_m$ (GPa)",f"{steady['modulus_MPa']/1000:.3f} / {kv['modulus_MPa']/1000:.3f}"),
        (r"$a(T_r)$ (s$^{-1}$)", " / ".join("%.5f"%(x["Norton_rate_ref_per_s"]*x["modulus_MPa"]/model["Norton_reference_stress_MPa"]) for x in (steady,kv))),
        (r"$J_K$ (GPa$^{-1}$)",f"--- / {1000*kv['Kelvin_compliance_per_MPa']:.5f}"),
        (r"$1/\kappa(T_r)$ (s)",f"--- / {kv['Kelvin_tau_s']:.4f}")]
    return table("model",tx("Package, nominal power and constitutive parameters","封装、名义功率与本构参数"),"ll",rows)


def signed(text):
    """Use the mathematical minus sign in a text-mode table."""
    return ("$-$"+text[1:]) if text.startswith("-") else text


def nfe_table(e,zh):
    tx=lambda a,b:b if zh else a
    main=e["fixed"]
    q=main["q"]
    h=e["extra"]["held"]
    cap=tx("Frontier quality on development workloads and held-out executions",
           "开发负载与留出执行的前沿质量")
    blocks=[r"HV$\uparrow$",r"AUC$\uparrow$",r"$D^+\!\downarrow$"]
    labels=tx(("Development","Held out"),("开发","留出"))
    titles=[lab+" --- "+count for lab in labels for count in ("4K","16K")]
    rows=[[tx("Method","方法"),*(r"\multicolumn{3}{c}{"+k+"}" for k in titles)],
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
          ["",*(4*blocks)],r"\midrule"]
    for k in METHODS:
        row=[tex_method(k)]
        for external in (False,True):
            for n in (4000,16000):
                for m in METRICS:
                    obs=({a:h["means"][str(n)][a][m] for a in METHODS} if external else q["means"][n][m])
                    val=obs[k]
                    best=(min if m=="igd_plus" else max)(obs.values())
                    view=f"{1000*val:.3f}" if m=="igd_plus" else f"{val:.5f}"
                    row.append(r"\textbf{"+view+"}" if val==best else view)
        rows.append(row)
        if k=="full":rows.append(r"\midrule")
    p=max(t["holm_p"] for t in e["families"]["two-budget"])
    s=math.ceil(p*1e5)/1e5
    notes=tx(r"Bold marks the best mean. $D^+=10^3$ IGD$^+$. The development panel (12 workloads, 20 seeds) has no workload-mean loss across 36 contrasts (Holm $p\le "+f"{s:.5f}"+r"$). The 16 held-out executions (ten seeds) form a separate family with a pooled reference per execution.",
             r"粗体为最优均值。$D^+=10^3$ IGD$^+$。开发组 12 案、每案 20 种子，36 项同预算对照均无逐案均值落后（Holm $p\le "+f"{s:.5f}"+r"$）。16 条留出执行各用十个种子与各自的合并参考前沿，单独检验。")
    return table("nfe",cap,r"lrrr@{\hspace{10pt}}rrr@{\hspace{10pt}}rrr@{\hspace{10pt}}rrr",
                 rows,notes,wide=True,tabsep=1.6)


def ablation_table(e,zh):
    tx=lambda a,b:b if zh else a
    ab=e["families"]["price-ablation"]
    labels=tx(["Low-layer proof","Initial descent","Cut ranking","Reuse cache","Projection"],
              ["低层证书","起点下降","割排序","复用缓存","顶点投影"])
    rows=[[tx("Removed","关闭项"),r"$\Delta$AUC",r"$\Delta D^+$",tx("Time (s)","节时（秒）")],r"\midrule"]
    for arm,label in zip(SWITCHES,labels,strict=True):
        out=[label]
        for m in ("hv_auc","igd_plus","method_cpu_ns"):
            test=get_test(ab,arm,m)
            val=test["mean"]*(1e-9 if m=="method_cpu_ns" else 1e3)
            entry=signed(f"{val:.3f}") if val else "0"
            out.append(r"\textbf{"+entry+"}" if test["superior"] else entry)
        rows.append(out)
        probs=[get_test(ab,arm,m)["holm_p"] for m in ("hv_auc","igd_plus","method_cpu_ns")]
        rows.append(["",*["---" if arm in ("cache","projected") and i<2 else
                          "("+(f"{p:.4f}".lstrip("0") if p<1 else "1")+")" for i,p in enumerate(probs)]])
    return table("ablation",tx("Effect of restoring one component at 16K","16K 下单项恢复带来的收益"),
        "lrrr",rows,tx(
        r"12 development cases $\times$ 10 seed pairs per removal. Positive favors inclusion. Quality in $10^{-3}$. Bold marks Holm $p<.05$ over 15 tests. Dashes denote identical order and quality.",
        r"十二个开发案每案十个配对种子。正值表示保留有利，质量以 $10^{-3}$ 计。粗体为 15 项 Holm 校正 $p<.05$，破折号表示同序同质。"),tabsep=2.3)


def scale_table(e,zh):
    tx=lambda a,b:b if zh else a
    rows=[[tx("Control","对照"),r"\multicolumn{3}{c}{"+tx("Extension","扩展组")+"}",
           r"\multicolumn{3}{c}{"+tx("Stress","压力组")+"}"],r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           ["",*(["15 s","30 s",r"$\Delta f$"]*2)],r"\midrule"]
    for arm,label in [("scip-waveform-cuts","SCIP"),("cp-sat-lns","CP-SAT"),("branch",tx("Branch","仅分支")),
                      ("blocks",tx("No blocks","无块翻转")),("rank_cache",tx("No cache","无排序缓存")),
                      ("projected",tx("No proj.","无投影"))]:
        typ="solvers" if arm in ("scip-waveform-cuts","cp-sat-lns") else "branch" if arm=="branch" else "ablation"
        if arm in ("branch","blocks"):
            rows.append(r"\midrule")
        row=[label]
        for suite in ("extension","stress"):
            tests=e["families"]["pair-"+suite+"/"+typ]
            for time in (15,30,"rate"):
                if time=="rate" and typ!="ablation":
                    row.append("---")
                    continue
                test=get_test(tests,arm,"resolved_per_cpu_s" if time=="rate" else f"strain_at_{time}_cpu_s_ue")
                val=signed(format(test["mean"],",.0f" if time=="rate" else ".3f"))
                row.append(r"\textbf{"+val+"}" if test["superior"] else val)
        rows.append(row)
    return table("scale",tx("CycleOpt on 96 to 192 windows","96 至 192 个服务窗下的 CycleOpt"),
         "lrrrrrr",rows,tx(r"Control minus CycleOpt strain ($\ue$) and added evaluations per CPU second ($\Delta f$). The 12 extension and ten stress executions use ten seeds each. Bold denotes Holm $p<.05$ in the four external, two branch or nine ablation tests per suite.",
         r"应变降幅为对照减 CycleOpt（$\ue$），$\Delta f$ 为每 CPU 秒新增实评。扩展组 12 条，压力组十条，各十种子。各组的四项外部、两项分支与九项消融分别作 Holm 校正，粗体表示 $p<.05$。"),tabsep=1.3)


def rule_table(e,zh):
    tx=lambda a,b:b if zh else a
    rank=e["extra"]["rank"]
    rows=[[tx("Screen","提名"),tx("Use","接收"),r"$\bar\rho_{\mathrm{L}}$",r"$r_K$",r"$\bar\rho_{2}$",r"$\bar\rho_{3.53}$",r"$r_{3.53}$"],r"\midrule"]
    for rule,label in zip((*RULES[:-1],"Q50","Q90","weighted"),tx(["Peak","Strain",r"$Q=0$",r"$Q=50$",r"$Q=90$","Three rates"],
             ["峰温","应变",r"$Q=0$",r"$Q=50$",r"$Q=90$","三权重"]),strict=True):
        ratios=rank["summary"]["seven"][rule]
        if rule=="weighted":
            rows.append(r"\midrule")
        row=[label,str(ratios["accepted"])+"/16",f"{ratios['decision']:.4f}",
            signed(f"{rank['rank']['kelvin'][rule]['rho']:.3f}"),
            f"{e['extra']['power']['summary']['2'][rule]['mean_ratio']:.4f}" if rule in RULES else "---",
            f"{rank['summary']['power'][rule]['decision']:.4f}",signed(f"{rank['rank']['power'][rule]['rho']:.3f}")]
        rows.append(row)
    return table("rules",tx("Schedule changes from the 24-transfer AABB reference","以换芯 24 次的 AABB 排程为参照时的选型结果"),"lrrrrrr",rows,tx(
        r"One pool per execution. Use and $\bar\rho_{\rm L}$ cover seven linear conditions, $\bar\rho_\nu$ three Norton rates. Retaining AABB gives one. Spearman $r_K,r_{3.53}$ use 50 independent draws for four Kelvin conditions and exponent 3.53. Single-rate checks use the two endpoint exponents.",
        r"每条执行共用一池。接收数与 $\bar\rho_{\rm L}$ 对应七个线性条件，$\bar\rho_\nu$ 对应三种 Norton 速率。保留 AABB 记 1。每案另抽 50 条，按四个 Kelvin 条件与指数 3.53 计算 $r_K,r_{3.53}$。单速率只核对两端指数。"),tabsep=1.1)


def temperature_table(e,zh):
    """Each optimizer nominates its own endpoint. The score is common after nomination."""
    tx=lambda a,b:b if zh else a
    data=_peak_results(e["extra"],e["checks"]["temperature"])
    rows=[[tx("Panel","组别"),"NFE",r"$J_T$",r"$J_P$",r"$J_C$",r"$\Delta T_C$",tx("Hits (T/P/C)","达标 T/P/C")],r"\midrule"]
    for panel,label in (("main",tx("Dev.","开发")),("external",tx("Held","留出"))):
        if panel=="external":
            rows.append(r"\midrule")
        for j,r in enumerate(data[panel]):
            h=r["comparisons"]
            cp,pls=h["full"],h["anytime-pareto-local-search"]
            rows.append([label if not j else "","16K" if j else "4K",f"{r['strain']:.2f}",
                      f"{pls['mean_ue']:.2f}",f"{cp['mean_ue']:.2f}",
                      f"{cp['heat']:+.2f}" if cp["heat"] is not None else "---",
                      f"{r['hits']}/{pls['hits']}/{cp['hits']}"])
    note=tx(r"T/P/C denote peak PLS, strain PLS and CyclePareto. Mean $J$ ($\ue$) and C minus T (K) include flat inputs. Hits use 220 and 140 nonflat trials. In development, peak differences are available at 16K only.",
            r"T、P 为峰温和应变 PLS，C 为 CyclePareto。终点应变（$\ue$）与峰温差 C 减 T（K）均含平坦时序，开发组仅在 16K 统计峰温差。达标数按有降幅的 220 与 140 次运行统计。")
    return table("peak",tx(r"Choosing by peak temperature under $K=n/2$",
                r"上限 $K=n/2$ 时按峰温选型的代价"),"lrrrrrr",rows,note,tabsep=1.2)


def _terms66(x,g):
    a=_cube66(x,g)
    pairs=[s-l for c,t,w,l,o,s,*rest in x["bridge"] if t==g and c in x["joint"]]
    a["gap"]=mean(pairs)
    a["match"]=a["gap"]-sum(a[k] for k in ("temperature","inplane","opening"))
    return a


def displacement_table(e,zh):
    tx=lambda a,b:b if zh else a
    rr=[_terms66(e["revision66"],g) for g in ("nominal","swing")]
    rows=[[tx("Change in range","应变范围变化"),tx("Nominal","名义"),tx("High swing","高摆幅")],r"\midrule"]
    for key,name in (("match",tx("Matched strips","对齐条带")),
                     ("temperature",tx("Local temperatures","局部温度")),
                     ("inplane",tx("Tangential displacement","切向变形")),
                     ("opening",tx("Normal opening","法向开口"))):
        rows.append([name,*["$"+f"{v[key]:+.3f}"+"$" for v in rr]])
    rows.extend([r"\midrule",[tx("Solid minus reduced","实体减降阶"),
                     *[r"$\mathbf{"+f"{v['gap']:+.3f}"+"}$" for v in rr]]])
    return table("opening",tx("Origin of the gap between solid and reduced strain",
                     "实体与降阶应变偏差的来源"),"lrr",rows,tx(
        r"Mean $\ue$ over the same 242 assignments per load. The first step matches time samples, frees normal reaction and drives the strips with solid temperatures. The remaining three changes average all six orders of substitution.",
        r"同一组 242 条排程在各工况下的均值（$\ue$）。先对齐时样、放开法向反力，改用实体温场驱动条带。其余三项对六种替换顺序取平均。"),tabsep=2.5)


def _site_values(e,put):
    q=_audit_sites(e)
    r=q["summary"]
    m=q["averages"]
    reach,low=r["reach"],r["minimum"]
    hits,least=q["primary"]
    check(low[1][0]==low[1][1] and hits["losses"]==0 and len(q["tests"])==36
          and all(t["superior"] for t in q["tests"]),"Change in source-level comparisons")
    put("srcN",r["sources"])
    put("srcTrials",r["n"])
    put("srcReach",reach[0])
    put("srcBase",reach[1])
    put("srcMin",low[0][0])
    put("srcUp",low[0][1])
    put("srcAlt",low[1][0])
    put("srcFull",len(q["tests"]))
    put("srcMax",max(t["holm_p"] for t in q["tests"]),".6f")
    put("srcReachP",hits["holm_p"],".7f")
    put("srcMinP",least["holm_p"],".7f")
    put("srcWins",hits["wins"])
    put("srcGain",r["reach_difference"])
    put("srcStates",r["states"])
    put("srcClosed",sum(t["interval"][0]==t["interval"][1] for t in q["cases"].values()))
    for domain,n in q["domains"].items():
        put("src"+domain,n)
    single=q["influence"]["omit_source"].values()
    for k in ("reach","minimum"):
        put("del"+k,max(t["holm_upper"][k] for t in single),".6f")
    for k,tag in zip(METHODS[:2],("Ours","High"),strict=True):
        put("srcFee"+tag,m[k]["paid_usec"]/1e6,",.2f")
        put("srcWidth"+tag,100*r["widths"][k][0],".2f")
    top=max(EXTERNAL,key=lambda k:m[k]["metrics"][1][0])
    rival=max(EXTERNAL,key=lambda k:m[k]["hits"][0][0])
    check(top==METHODS[1] and rival=="nsga-ii" and
          m["full"]["metrics"][0][0]>m[top]["metrics"][1][0],"Cross-source comparator order changed")
    put("srcOther",m[rival]["hits"][0][0])
    put("srcHV",m["full"]["metrics"][0][0],".6f")
    put("srcRef",m[top]["metrics"][1][0],".6f")
    runs={s:x["overflow"] for s,x in e["sites"]["sources"].items()}
    put("srcSplit",sum(x["activated"] for x in runs.values()))
    check(all(x["updates"]==0 for x in runs.values()),"Unexpected overflow gain")
    extended={c:t for c,t in q["cases"].items() if t["interval"][0]>=6}
    put("srcMany",len(extended))
    put("srcManyRun",len(extended)*len(SEEDS))
    for a,key in zip(METHODS[:2],("srcManyCP","srcManyEH"),strict=True):
        put(key,_site_totals(extended,a)[0])
    av=q["cases"]["AuverGrid"]
    put("auverK",av["interval"][0])
    check(av["interval"][0]==av["interval"][1],"Open AuverGrid budget")
    for j,t in enumerate(("Early","End")):
        put("auver"+t,av["first"][j]["full"].count(av["interval"][0]))
    paid=e["extra"]["held"]["paid"]
    put("heldFour",paid["full"]["median_cpu_s"][0],".2f")
    put("heldFast",min(paid[k]["median_cpu_s"][1] for k in EXTERNAL),".1f")
    put("heldSlow",max(paid[k]["median_cpu_s"][1] for k in EXTERNAL),".1f")
    check(paid["full"]["cpu_usec"]<min(paid[k]["cpu_usec"] for k in EXTERNAL),"Billing order")
    comparisons=e["families"]["execution"]
    defeats={(x["baseline"],x["metric"],x["nfe"]):x["losses"] for x in comparisons if x["losses"]}
    check(defeats=={(a,t,n):1 for a,mets,n in ((METHODS[2],("final_hv","igd_plus"),4000),
          (METHODS[3],("final_hv","igd_plus"),16000),(METHODS[4],("igd_plus",),16000)) for t in mets},
          "Changed held-out exceptions")
    put("oneLoss",max(defeats.values()))
    lo,hi=e["targeted"]["solid"]["pairs"]["strain/"+LEAD]["ratios"]["norton-kelvin-service-Q90"]
    check(round(lo,3)==round(hi,3),"Joint work ratio rounding changed")
    put("solidK",.5*(lo+hi),".3f")
    put("strSat",get_test(e["families"]["pair-stress/solvers"],"cp-sat-lns","strain_at_30_cpu_s_ue")["mean"],".2f")


def floats(e,zh):
    # The portable reader can replay all the vector plates without the research modules.
    inputs = e["inputs"]
    d = dict(response={"boundaries":inputs["boundaries"],"physics":{"wluf-two-layouts":inputs["layout"]}},
             matched={"pairs":inputs["physical_pairs"]},signals=inputs["signals"],
             old_corner=e["checks"]["review"]["old_corner"])
    design=e["design65"]
    revised=e["revision66"]
    return {"jointdesign":_joint66(revised,zh),
            "lead":intro_plot(d,zh,revised["headroom"],inputs["joint"][LEAD]),
            "physical":package_plot(d,zh),"wave":signal_plot(d,zh),
            "trajectory":progress_figure(e,zh),"caps":cap_figure(e,zh),"network":_network66(design,revised,zh),
            "model":rules_table(inputs,zh),"opening":displacement_table(e,zh),"grids":_grid66(design,revised,zh),
            "guided":_direct_table66(revised,zh),
            "twowindows":_two_windows65(design,zh),"nfe":nfe_table(e,zh),
            "peak":temperature_table(e,zh),"ablation":ablation_table(e,zh),"factor":_factor65(design,zh),
            "scale":scale_table(e,zh),"frame":_frame66(revised,zh),
            "rules":rule_table(e,zh)}


def family_gains(e,arm):
    """Descriptive per-source contrasts. Keep the prospective execution-level test unchanged."""
    work=e["work"]
    gain=get_test(e["families"]["unseen"],arm,"upper")["case_effects"]
    by_source=[mean(x for c,x in gain.items() if work["records"][c]["group"]==group)
               for group in ("Sarek","star","rasflow")]
    return [*by_source,mean(by_source)]


def upper_ratio(obs,q):
    # Compare the two laws at one Norton activation, keeping Kelvin activation at zero.
    return max(obs["conditions"][law+"-service-Q"+str(q)][1] for law in ("norton","norton-kelvin"))


def proposal_gain(work,rule):
    return mean(row["methods"][rule]["six_gain_ue"] for row in work["records"].values())


def response_feasible(obs):
    return obs["six_gain_ue"]>0 and min(obs["six_absolute_K"],obs["six_paired_K"])>=0


def response_gain(work,rule):
    """Credit the strain reduction after temperature and strain screening alone."""
    return mean(t["six_gain_ue"] if response_feasible(t) else 0.
                for row in work["records"].values() for t in [row["methods"][rule]])


def work_diagnostic(work):
    """Descriptive decomposition on the same executions and nominees as the original tests."""
    runs=[z["methods"] for z in work["records"].values()]
    common=[z["proxy"] for z in runs]
    check(all(upper_ratio(x,0)<1 and response_feasible(x) for x in common),
          "Constant-rate feasibility and control comparison")
    rejected=[z for z in runs if not z["proxy"]["passed"]]
    for z in rejected:
        x=z["proxy"]
        check(x["interval"][0]>1 and x["condition"].endswith("-Q90")
              and upper_ratio(x,90)==x["interval"][1], "Limiting activation energy")
    only=sum(max(t[1] for k,t in z["proxy"]["conditions"].items() if not k.endswith("-Q90"))<1
             for z in rejected)
    selected=sum(z["weighted"]["passed"] for z in rejected)
    kept=sum(z["weighted"]["passed"] and z["proxy"]["passed"] for z in runs)
    check(kept+selected==work["summary"]["weighted"]["accepted"],"Outcomes by original decision")
    return len(rejected),only,selected,kept


def transfer_proofs(x):
    """Certify a minimum transfer budget only when all smaller caps miss a fixed target."""
    out={}
    for c,line in x["design"]["main"]["cases"].items():
        if line["effect_ue"]<=1.e-6:
            continue
        target=line["targets"]["90"]
        counts=target["counts"]["full/4000"]
        k=max(counts)
        check(k>0 and k%2==0,"Positive feasible count required")
        lower=x["cuts"]["records"][c]["certified"][k//2-1]
        out[c]=lower>target["target"]+1.e-6
        if out[c]:
            check(len(set(counts))==1,"Smaller feasible transfer count")
    return out


def placement_study(x,*,live=None):
    """Reconstruct the same-word comparison from the archived controls and the 27 missing replays."""
    rows=x["interior"]
    old=x["transport"]["records"]
    expected={(c,p["tag"]) for c,r in old.items() for p in r["points"] if p["tag"].startswith("edge:")}
    check({(c,tag) for c,extras in rows.items() for tag in extras}==expected and len(expected)==27
          and len(rows)==9 and all(rows.values()),"Changed placement population")
    inside={}
    fee=0
    for c,m in old.items():
        ps=[]
        for p in m["points"]:
            if p["tag"].startswith("edge:"):
                extra=rows[c][p["tag"]]
                check(set(extra)=={"nominal","swing"},"Missing physical mate")
                for g,y in extra.items():
                    near(p[g]["energy"],y["energy"],"Replaying an unchanged assignment")
                    check(isinstance(y["fee"],int) and y["fee"]>0 and
                          all(math.isfinite(y[k]) and y[k]>0 for k in ("peak","Tred","free","robust","solid"))
                          and y["free"]<=y["robust"]+1.e-7,"Invalid interior response")
                    fee+=y["fee"]
                new=extra["swing"]
                check(len(new["midpoint"])==3 and min(new["midpoint"])>0 and
                      new["responses"].keys()==p["swing"]["responses"].keys() and
                      all(0<a<=b and 0<=e<math.inf for a,b,e in new["responses"].values()),
                      "Interior flow conditions")
                p=p|extra|dict(tag="interior:"+p["tag"][5:])
            ps.append(p)
        check(len({q["tag"] for q in ps if q["tag"].startswith("interior:") and ring_count(q["tag"])==q["k"]})==len(ps),
              "Repeated or non-interior assignment")
        inside[c]=dict(points=ps)
    def selections(c,a,mode):
        ps=inside[c]["points"]
        z,=[q["swing"] for q in ps if q["k"]==0]
        def valid(q):
            return (a in q["owners"] and q["k"]>0 and q["swing"]["Tred"]<=z["Tred"]+.5
                    and q["swing"]["robust"]<z["robust"]-1.e-6)
        if mode=="fixed":
            i=old[c]["work"][a]["index"]
        else:
            choices=[(max(u/v for u,v in zip(q["swing"]["midpoint"],z["midpoint"],strict=True)),q["tag"],i)
                     for i,q in enumerate(ps) if valid(q)]
            i=min(choices)[2] if choices else None
        if i is None:
            return dict(index=None)
        y=ps[i]["swing"]
        check(a in ps[i]["owners"] and ps[i]["k"]>0,"Unknown nominee")
        gain=z["solid"]-y["solid"]
        ready=valid(ps[i]) and gain>1.e-6 and y["peak"]<=z["peak"]+.5
        out=dict(index=i,gain=gain)
        for model in ("seven","power"):
            pairs=[(u,z["responses"][k]) for k,u in y["responses"].items() if
                    k.startswith("n3.53-")==(model=="power")]
            bound=max(u[1]/v[0] for u,v in pairs)
            resolved=all(max(u[2],v[2])<=.005 for u,v in pairs)
            out[model]=dict(accepted=ready and resolved and bound<1,refined=resolved,upper=bound)
        return out
    caps={}
    decisions={}
    effects={}
    for a in METHODS:
        caps[a]={}
        for prof in ("nominal","swing"):
            capped=[]
            for c,m in inside.items():
                ps=m["points"]
                zero,=[q for q in ps if not q["k"]]
                ids=old[c][prof]["methods"][a]["indices"]
                check(ids==old[c]["nominal"]["methods"][a]["indices"],"Operating point changed selection")
                capped.append([zero[prof]["solid"]-ps[i][prof]["solid"] for i in ids])
            caps[a][prof]=[mean(v) for v in capped]
            if live is not None:
                summary=live["summary"][prof]["methods"][a]
                for col,i in (("even",None),("12",5),("24",11)):
                    near(mean(mean(v) if i is None else v[i] for v in capped),summary[col]["gain"],"Same-layout gain")
        effects[a]={}
        for law in ("seven","power"):
            terms=[]
            for c,s in old.items():
                o=s["work"][a]
                if o.get(law,{}).get("accepted"):
                    i,=[i for i,q in enumerate(s["points"]) if not q["k"]]
                    j=o["index"]
                    b,w=s["points"],inside[c]["points"]
                    diff=[b[h]["swing"]["solid"]-w[h]["swing"]["solid"] for h in (i,j)]
                    terms.append([b[i]["tag"].split(":")[0]!=b[j]["tag"].split(":")[0],
                                  diff[0],w[i]["swing"]["solid"]-w[j]["swing"]["solid"],-diff[1]])
            impact=dict(accepted=len(terms),changed=sum(t[0] for t in terms))
            for j,col in enumerate(("at_constant","schedule","at_choice"),start=1):
                impact[col]=sum(t[j] for t in terms)/len(old)
            near(sum(impact[k] for k in ("at_constant","schedule","at_choice")),x["transport"]["work"][a][law]["gain"],
                 "Within-layout gain plus placement effect")
            effects[a][law]=impact
            if live is not None:
                for k,v in impact.items():
                    near(v,live["components"][a][law][k],"Placement contribution")
        for rule in ("fixed","work"):
            runs=[selections(c,a,rule) for c in old]
            z=dict(nominated=sum(r["index"] is not None for r in runs))
            for law in ("seven","power"):
                good=[r for r in runs if r.get(law,{}).get("accepted")]
                nt=sum(law in r and not r[law]["refined"] for r in runs)
                z[law]=dict(accept=len(good),gain=sum(r["gain"] for r in good)/len(old),unresolved=nt,
                            mean=1+sum(r[law]["upper"]-1 for r in good)/len(old))
                if live is not None:
                    check(z["nominated"]==live[rule][a]["nominated"],"Interior nominee total")
                    for k,v in z[law].items():
                        near(v,live[rule][a][law][k],"Interior acceptance")
            decisions.setdefault(rule,{})[a]=z
    if live is not None:
        check((live["cpu_usec"],live["fresh"],live["reused"])==(fee,54,430),"New cost and reused rows")
    return dict(inside=inside,caps=caps,decisions=decisions,effects=effects,fee=fee)


def physical_targets(x,records):
    """Compare original decisions, independent reduced reselection and solid hindsight at the same target."""
    rows={}
    tol=1.e-6
    for c,m in records.items():
        ps=m["points"]
        anchor,=[p for p in ps if not p["k"]]
        nominal=x["design"]["external"]["cases"][c]["targets"]["90"]["target"]
        for profile in ("nominal","swing"):
            r=lambda p:p[profile]["robust"]
            j=lambda p:p[profile]["solid"]
            span=j(anchor)-min(map(j,ps))
            if span<=tol:
                continue
            def reaches(p):
                return p is not None and j(anchor)-j(p)>=.9*span-tol
            kstar=min(p["k"] for p in ps if reaches(p))
            methods={}
            for a in METHODS:
                own=sorted((p for p in ps if a in p["owners"]),key=lambda p:p["k"])
                old=next((p for p in own if p["search"]<=nominal+tol),None)
                # Final choice uses the original ordinal scores, never the solid response.
                last=min(own,key=lambda p:p["search"])
                proxy=r(anchor)-.9*(r(anchor)-min(map(r,own)))
                new=next(p for p in own if r(p)<=proxy+tol)
                first=next((p for p in own if reaches(p)),None)
                def frac(p):
                    return (j(anchor)-j(p))/span if p else None
                methods[a]=dict(old=old["k"] if old else None,low=reaches(old),ratio=frac(old),
                      end=reaches(last),reprice=reaches(new),new=new["k"],any=first is not None,
                      first=first["k"] if first else None,first_ratio=frac(first),minimum=bool(first and first["k"]==kstar))
            rows.setdefault(profile,{})[c]=dict(span=span,least=kstar,methods=methods)
    return rows


def physical_counts(rows,a="full"):
    return [sum(r["methods"][a][k] for r in rows.values()) for k in ("low","end","reprice","any","minimum")]


def budget_partition(x):
    """Partition strain limits, not schedules. Each run uses the same cap lower bounds."""
    summaries={}
    for c,case in x["design"]["main"]["cases"].items():
        span=case["effect_ue"]
        if span<=1.e-6:
            continue
        S=case["zero"]
        best=case["best"]
        L=x["cuts"]["records"][c]["certified"]
        summaries[c]={}
        for method,runs in x["observations"]["fronts"]["main"][c].items():
            for j,n in enumerate((4000,16000)):
                values=[]
                for pair in runs:
                    archive=pair[j]
                    check(archive[0][0]==0 and all(i%2==0 and 0<=i<=2*(len(L)-1) for i,_ in archive),
                          "Outside the cap sequence")
                    U=[min(y for i,y in archive if i<=2*k) for k in range(len(L))]
                    check(abs(U[0]-S)<1.e-6 and U[-1]>=best-1.e-6 and
                          all(u>=l-1.e-6 for u,l in zip(U,L,strict=True)), "Inconsistent capped bound")
                    # Anchor/endpoint differences of order machine epsilon between equivalent kernels.
                    U[0]=S
                    U=[max(best,u) for u in U]
                    closed=[]
                    undecided=0.
                    for prev,cur,lo in zip(U[:-1],U[1:],L[:-1],strict=True):
                        drop=max(0.,prev-cur)
                        slack=max(0.,prev-lo+1.e-6)
                        undecided+=min(drop,slack)
                        width=max(0.,drop-slack)
                        check(abs(width-max(0.,min(prev,lo-1.e-6)-cur))<1.e-9,"Certificate width")
                        closed.append(width/span)
                    portions=[sum(closed),undecided/span,(U[-1]-best)/span]
                    near(sum(portions),1.,"Unclassified transfer limit")
                    values.append([*portions,*closed])
                check(len(values)==20,"Incomplete per-workload partition")
                summaries[c][method+"/"+str(n)]=[mean(col) for col in zip(*values,strict=True)]
    return summaries


def threshold_bands(x):
    return {c:{key:[row[0],*row[3:]] for key,row in w.items()} for c,w in budget_partition(x).items()}


def handoff_example(x):
    """First qualifying count and best comparable control on the same 56-window input."""
    c="wf-snakemake-rna-12sample-trim-56"
    row=x["design"]["main"]["cases"][c]
    limits=row["targets"]["90"]
    h={a:sum(k is not None for k in limits["counts"][a+"/4000"]) for a in METHODS}
    runs=x["observations"]["fronts"]["main"][c]["full"]
    arches=[[min(y for j,y in pair[0] if j<=k) for k in (0,2,4,6)] for pair in runs]
    U=[max(col) for col in zip(*arches,strict=True)]
    L=x["cuts"]["records"][c]["certified"][:3]
    check(all(abs(u-l)<1.e-6 for a in arches for u,l in zip(a[:3],L,strict=True))
          and all(abs(a[3]-row["best"])<1.e-6 for a in arches)
          and L[2]>limits["target"]+1.e-6>U[3]
          and len(runs)==20 and set(limits["counts"]["full/4000"])=={6},"Handoff example")
    check(max(h[a] for a in METHODS[1:])==h["epsilon-highs"],"Closest 4K design comparator")
    return dict(U=U,L=L,hits=h,limit=limits["target"],share=(U[2]-U[3])/row["effect_ue"])


def archive_choices(x):
    """Join each original and rescored selection to its own stored 3-D response."""
    records=x["transport"]["records"]
    profiles=physical_targets(x,records)
    decisions={}
    for c,r in profiles["swing"].items():
        m=r["methods"]["full"]
        entries=[q for q in records[c]["points"] if "full" in q["owners"]]
        own={q["k"]:q for q in entries}
        check(len(own)==len(entries) and 0 in own,"Repeated count on a saved frontier")
        last=min(own,key=lambda k:(own[k]["search"],k))
        ref=own[0]["swing"]["solid"]
        def frac(k):
            return (ref-own[k]["swing"]["solid"])/r["span"]
        old,new=m["old"],m["new"]
        # Match both the pool and the fraction when changing only the load.
        local=profiles["nominal"][c]["methods"]["full"]["new"]
        nominal90=.1*own[0]["search"]+.9*own[last]["search"]
        check(local==min(k for k,a in own.items() if a["search"]<=nominal90+1.e-6),"Local nominal choice")
        near(frac(old),m["ratio"],"Saved choice changed")
        check((frac(new)>=.9-1.e-6/r["span"])==m["reprice"] and old>0 and new>0,"Rescored count")
        check((frac(last)>=.9-1.e-6/r["span"])==m["end"],"Last member at cap")
        decisions[c]=dict(old=old,new=new,low=m["low"],passed=m["reprice"],
                          local=local,local_fraction=frac(local),local_ok=frac(local)>=.9-1.e-6/r["span"],
                          last=last,end=m["end"],terminal=frac(last),
                          before=frac(old),after=frac(new),nominal=profiles["nominal"][c]["methods"]["full"]["ratio"],
                          first=m["first"],least=r["least"])
    return decisions


def solid_choice(records,c):
    """Observed limits at fixed hardware. Include all methods; never extend outside the archive."""
    ps=records[c]["points"]
    check(all(y["tag"].startswith("interior:") for y in ps),"Mixed hardware in fixed-layout comparison")
    anchors=[y["swing"]["solid"] for y in ps if y["k"]==0]
    check(len(anchors)==1,"Solid anchor")
    sch=lambda y:y["swing"]["solid"]
    best=min(ps,key=sch)
    lower=min((y for y in ps if y["k"]<best["k"]),key=sch)
    target=anchors[0]-.9*(anchors[0]-sch(best))
    check(best["owners"]==["full"] and best["k"]==10 and lower["owners"]==["nsga-ii"]
          and lower["k"]==8 and sch(best)<target<sch(lower),"Observed solid cap interval")
    return dict(anchor=anchors[0],limit=target,above=sch(lower),at=sch(best))


def check_joint_population(e):
    obs=e["joint_search"]
    check(digest(encode(obs))==JOINT_RECORD,"Different locked joint search")
    stages=obs["stages"]
    i=e["inputs"]
    check(all(v["planned"]==v["released"]>0 for v in stages.values()) and
          sum(v["cpu_usec"] for v in stages.values())==i["joint_us"],"Joint search charges")
    added={c.split("/")[0] for c,r in i["joint"].items() if r["reason"]=="recovered"}
    check(stages["scan"]["released"]==4*len(added)==stages["fine"]["released"] and
          stages["solid"]["released"]==6*len(added) and
          sum(r["reason"]=="recovered" for r in i["joint"].values())==i["recovered"],
          "Joint finalist counts")
    return len(added)


def model_contrasts(x):
    """Compare the actual pairs selected under all twelve caps. Keep the two flat cases."""
    out={}
    for c,r in x["transport"]["records"].items():
        ps=r["points"]
        a,b=(r["nominal"]["methods"][key]["indices"] for key in ("full","epsilon-highs"))
        pairs=[(ps[i],ps[j]) for i,j in zip(a,b,strict=True)]
        out[c]=[mean(g(q)-g(p) for p,q in pairs) for g in
                (lambda v:v["search"],lambda v:v["nominal"]["solid"],lambda v:v["swing"]["solid"])]
    for i,profile in enumerate(("nominal","swing"),start=1):
        near(mean(z[i] for z in out.values()),x["transport"]["summary"][profile]["methods"]
             ["epsilon-highs"]["even"]["vs_full"],"Same-pair gain in the 3-D model")
    return out


def group_targets(e):
    """Summarize difficulty by trace family, using both the 16K union and its 4K entries."""
    x=e["extra"]
    cohorts=defaultdict(list)
    for c,row in x["design"]["external"]["cases"].items():
        if row["effect_ue"]<=1.e-6:
            continue
        family=e["work"]["records"][c]["source"].split("/")[-2].lower().split("_")[0]
        cohorts[family].append(c)
    parts={}
    for family,ids in cohorts.items():
        z=x["design"]["external"]["cases"]
        counts=[z[c]["targets"]["90"]["counts"] for c in ids]
        k=[j for row in counts for j in row["full/4000"]]
        ratio=[(z[c]["zero"]-min(y for i,y in f if i<=2))/z[c]["effect_ue"]
               for c in ids for f,_ in x["observations"]["fronts"]["external"][c]["full"]]
        stats={label:sum(v is not None for row in counts for v in row[label]) for label in counts[0]}
        parts[family]=dict(n=len(ids),k=[min(k),max(k)],ratio=[min(ratio),max(ratio)],hits=stats)
    return parts


def _resolution_readback(e):
    """Join both refinements to the stored assignment, never to a new optimum."""
    grid=e["checks"]["review"]["mesh"]
    rows=grid["rows"]
    use="wf-star-fresh-16-48"
    case="wf-varlociraptor-16scatter-64"
    pts=placement_study(e["extra"])["inside"][use]["points"]
    st={"s15":("full",0),"s12":("full",8),"s06":("nsga-ii",8),"s08":("full",10)}
    candidates={"w00":("strain","half"),"w05":("strain","one"),"w02":("joint","half"),"w06":("joint","one")}
    tags=(*st,*candidates,"w01")
    check(set(rows)=={mode+tag for tag in tags for mode in ("h","t")} and grid["positions"]==18
          and grid["cpu_usec"]==sum(v["cpu_usec"] for v in rows.values()),"Refinement panel incomplete")
    solid=e["targeted"]["solid"]
    checks={}
    for tag in tags:
        if tag in st:
            arm,n=st[tag]
            p,=[p for p in pts if arm in p["owners"] and p["k"]==n]
            c,word,peak,j=use,p["tag"],p["swing"]["peak"],p["swing"]["solid"]
        else:
            a=solid["records"][case+"/"+tag]
            c,word,peak,j=case,a["candidate"],a["peak"],a["strain"]
        series={"base":(peak,j)}
        for prefix,step,cells in (("h",[.34,.25],[8,30,50]),("t",[.425,.125],[8,24,40])):
            q=rows[prefix+tag]
            check(q["case"]==c and q["candidate"]==word and q["switches"]==ring_count(word)
                  and q["grid"]==step and q["source"]==rows["h"+tag]["source"] and len(q["source"])==64
                  and 0<q["cpu_usec"] and min(q["energy_J"],q["peak_K"],q["strain_ue"],q["slope"])>0,
                  "Original word missing from independent mesh calculation")
            for value,key in zip(q["basis"],(peak,j),strict=True):
                near(value,key,"Independent reference mesh")
            near(q["energy_J"],rows["h"+tag]["energy_J"],"Unchanged load")
            b=q["balances"]
            near(q["energy_J"],b["input_energy_J"],"Grid input energy")
            check(0<=q["equilibrium"]<=1e-7 and b["finite_volumes_zyx"]==cells and
                  max(abs(b[k]) for k in ("closure_K","energy_relative_error"))<=1e-8,
                  "Unbalanced refined mesh")
            near(q["relaxed_at_extrema"]+q["slope"]*(q["opening_nm"]-q["free_nm"]),
                 q["strain_ue"],"Normal motion at the reselected extrema")
            check(abs(q["relaxed_at_extrema"])<=q["relaxed_ue"]+1e-6 and
                  ("expansion" in q)==(tag=="s08") and ("directed" in q)==(tag=="s08" and prefix=="h"),
                  "Wrong expansion or directed check population")
            if tag=="s08":
                a=q["expansion"]
                check(0<=a["equilibrium"]<=1e-7 and all(0<=a[k]<=1e-6 for k in ("opening_nm","slip_nm","strain_ue")),
                      "Common-expansion solution")
            series[prefix]=(q["peak_K"],q["strain_ue"])
        checks[tag]=series
    check(rows["hs08"]["directed"]==[192,48,80],"Directed feature check changed")
    threshold=_conditional_choices(e["extra"])["swing"][use]["limit"]
    near(threshold,403.509730412413,"Frozen STAR 16 decision limit")
    cap={}
    for tag,(arm,tier) in candidates.items():
        case_id=case+"/"+tier
        pair=solid["pairs"][arm+"/"+case_id]
        check(pair["candidate"]==case+"/"+tag and pair["control"]==case+"/w01","Unmatched guard schedule")
        base=e["inputs"]["physical_pairs"][case_id]
        for g,(p,j) in checks[tag].items():
            ref,u=checks["w01"][g]
            cap[tag,g]=(base["cap_K"]-p,ref+base["margin_K"]-p,u-j)
    return checks,threshold,cap


def _long_readback(e):
    q=e["checks"]["review"]["long"]
    case=q["case"]
    tests=e["families"]
    panel=e["scalar"]["extension"]["cases"]
    check(case==min(panel) and set(q["values"])==set(panel[case])|{"branch","scip-waveform-cuts","cp-sat-lns"},
          "Changed illustrative long calendar")
    out={}
    for arm,pairs in q["values"].items():
        check(len(pairs)==10 and all(len(p)==2 and 0<p[0][0]<=p[1][0]<=100000 and
              0<p[1][1]<=p[0][1]+1.e-8 for p in pairs),"Invalid physical evaluation count")
        out[arm]=[]
        for i,t in enumerate((15,30)):
            m=mean(p[i][1] for p in pairs)
            if arm in panel[case]:
                ref=panel[case][arm][i]
            else:
                kind="branch" if arm=="branch" else "solvers"
                rec=get_test(tests["pair-extension/"+kind],arm,"strain_at_"+str(t)+"_cpu_s_ue")
                ref=panel[case]["full"][i]+rec["case_effects"][case]
            near(m,ref,"Long-calendar endpoint")
            out[arm].extend([mean(p[i][0] for p in pairs),m])
    return out


def _rate_sensitivity(e):
    records=e["extra"]["rank"]["records"]
    nearest={}
    counts=Counter()
    for c,g in records.items():
        base={m["candidate"] for k,m in g["methods"].items() if k in RULES}
        rate={g["methods"][k]["candidate"] for k in ("Q50","Q90")}
        counts.update(original=len(base),separate=len(rate),overlap=len(base & rate),
                      additional=len(rate-base),control=1)
        check(g["control"] not in rate|base and (base|rate|{g["control"]})<=g["raw"].keys(),
              "Mismatched rate nominations")
        ref=g["raw"][g["control"]]
        for name,m in g["methods"].items():
            n=g["raw"][m["candidate"]]
            for law in ("seven","power"):
                obs=m[law]
                critical=obs["critical"]
                near(n[critical][1]/ref[critical][0],obs["upper"],"Limiting integration check")
                change=[r[critical][2] for r in (n,ref)]
                check(0<=min(change)<=max(change)<=.005,"Integration tolerance")
                pick=(abs(obs["upper"]-1),c,critical,obs["lower"],obs["upper"],*change)
                key=(law,name)
                nearest[key]=min(pick,nearest.get(key,pick))
    check(counts["original"]+counts["control"]==e["extra"]["rank"]["original_replays"]
          and counts["additional"]==e["extra"]["rank"]["full_grid"],"Replays of additional rate choices")
    return counts,nearest


def _installed_intervals(e):
    """Transport the two-layout exclusions by set inclusion, then verify the restricted upper bounds."""
    rows=e["checks"]["review"]["inside"]
    proof=_audit_followups(e)
    x=e["extra"]
    check(set(rows)=={c for c,p in proof.items() if p["k"]} and len(rows)==14,
          "Incomplete first-seed witnesses for installed hardware")
    found={}
    for c,(i,k,j,word) in sorted(rows.items()):
        p=proof[c]
        a=x["observations"]["fronts"]["external"][c]["full"][0]
        check(i in (0,1) and [k,j] in a[i] and k==p["k"] and j<p["T"]-1e-6
              and re.fullmatch("interior:[AB]{48}",word) and ring_count(word)==k,
              "Mismatched explicit schedule for the installed placement")
        if i==0:
            point,=[q for q in x["transport"]["records"][c]["points"] if q["tag"]==word and "full" in q["owners"]]
            near(point["search"],j,"Interior numerical witness")
        else:
            check(_both_ends(a[0],p["T"])!=k,"Missed a first-seed 4K witness")
        check(p["L"][k//2-1]>p["T"]+1e-6 or p["jobs"],"Cheaper layer not excluded")
        found[c]=dict(k=k,U=j,T=p["T"],budget=(4000,16000)[i],tag=word,
                      source="split" if p["jobs"] else "lower envelope")
    return found


def _source_counts(e):
    records=_audit_followups(e)
    groups={c:r["group"].lower() for c,r in e["work"]["records"].items()}
    out={}
    for group in ("sarek","star","rasflow"):
        cases=[r for c,r in records.items() if groups[c]==group and r["k"]]
        for i,n in enumerate((4000,16000)):
            for a in METHODS:
                y=[(k,r["k"]) for r in cases for k in r["uses"][a][i]]
                out[group,n,a]=(sum(k is not None for k,_ in y),sum(k==q for k,q in y),len(y))
    return out


def _conditional_choices(extra):
    """Post hoc design check on a single installed geometry, using archived responses only."""
    cases=placement_study(extra)["inside"]
    profiles={}
    for g in ("nominal","swing"):
        result={}
        for case,batch in cases.items():
            pts=batch["points"]
            anchor,=[p for p in pts if not p["k"]]
            own=sorted((p for p in pts if "full" in p["owners"]),key=lambda p:p["k"])
            check(own[0]==anchor and len({p["k"] for p in own})==len(own),"One archived choice per count")
            def y(p):
                return p[g]["solid"]
            span=y(anchor)-min(map(y,pts))
            if span<=1.e-6:
                continue
            limit=y(anchor)-.9*span
            def ok(p):
                return y(p)<=limit+1.e-6
            def select(score):
                best=min(own,key=score)
                goal=score(anchor)-.9*(score(anchor)-score(best))
                return next(q for q in own if score(q)<=goal+1.e-6),best
            old_local,oldbest=select(lambda p:p["search"])
            local,_=select(lambda p:p["nominal"]["robust"])
            check(local["tag"]==old_local["tag"],"Changed paired nominal choice after fixing placement and grid")
            first,best=select(lambda p:p[g]["robust"])
            # At most two solid calls, no reference to other solvers in the choice rule.
            last=first if ok(first) else best
            target=extra["design"]["external"]["cases"][case]["targets"]["90"]["target"]
            pooled=next(p for p in own if p["search"]<=target+1.e-6)
            cheapest=min(q["k"] for q in pts if ok(q))
            lowest=min(q["k"] for q in own if ok(q))
            check(all(p["tag"].startswith("interior:") for p in pts),"Changed installed placement")
            result[case]=dict(limit=limit,minimum=cheapest,first_own=lowest,tries=1+int(last!=first),
                local=local["k"],local_ok=ok(local),old=pooled["k"],old_ok=ok(pooled),
                original=oldbest["k"],original_ok=ok(oldbest),first=first["k"],accepted=ok(first),
                best=best["k"],valid=ok(best),last=last["k"],passed=ok(last),
                margin=limit-y(last),blind=anchor[g]["robust"]<=limit+1e-6 and not ok(anchor))
        check(len(result)==14,"The solid panel should have exactly 14 nonflat executions")
        profiles[g]=result
    return profiles


def _bracket_cases(e):
    """The final waveform margin is conditional on surviving the cuts."""
    proof=e["targeted"]["proof"]["rows"]
    result=[]
    for c,row in sorted(e["targeted"]["bracket"]["rows"].items()):
        jobs=list(row["jobs"].values())
        k=row["upper"]
        counts=sorted({q["k"] for q in jobs})
        n=sum(q["denominator"] for q in jobs)
        # Equal cardinality does not distinguish a missing label from a repeated one.
        actual=sorted((q["layout"],q["k"],last) for q in jobs for last in q["labels"])
        required=sorted((layout,i,last) for layout in ("edge","interior") for i in range(6,k,2) for last in (0,1))
        check(actual==required and all(q["denominator"]==len(q["labels"])*math.comb(48,q["k"])
              and 0<=q["check_error"]<=2.e-6 and 0<=q["full"]<=q["joined"]<=q["masked"]<=q["denominator"]
              and (q["worst_margin"] is not None)==bool(q["full"]) for q in jobs),
              "Duplicate label, missing half-ring or inconsistent rounding check")
        check(n==sum(4*math.comb(48,i) for i in counts) and counts==list(range(6,k,2)) and
              all(q["excluded"]==q["denominator"] and q["status"]=="excluded" and
                  not q["remaining"] and not q["candidate"] for q in jobs),"Incomplete split certificate")
        margin=min(q["worst_margin"] for q in jobs if q["full"])
        val=proof[c]["upper"][k//2]
        check(val<=row["target"] and margin>1.e-6,"Different residual schedule or target")
        result.append(dict(case=c,id=c.split("-")[-2],count=k,limit=row["target"],attained=val,
                    counts=counts,n=n,joined=sum(q["joined"] for q in jobs),
                    full=sum(q["full"] for q in jobs),margin=margin,cpu=sum(q["cpu_usec"] for q in jobs)/1e6))
    check(len(result)==5 and sum(v["full"] for v in result)==133,"Incomplete residual panel")
    return result


def _mechanisms(e):
    """Additional studies remain independent of the seven-method HV comparisons."""
    checks=e["checks"]
    thermal=_peak_results(e["extra"],checks["temperature"])
    volume=_volume_readback(e["extra"],checks["volume"])
    study=_conditional_choices(e["extra"])
    pool=study["swing"]
    for c,r in pool.items():
        check(r["minimum"]<=r["first_own"]<=r["last"] and r["passed"] and r["valid"],
              "Retrospective solid selection")
    rows=volume["original-swing"]["rows"]
    star,=[r for r in rows if r["c"]=="wf-star-fresh-16-48" and r["k"]==10 and
           r["tag"].startswith("interior:") and "full" in next(p["owners"] for p in
           e["extra"]["transport"]["records"][r["c"]]["points"] if p["tag"]==r["tag"])]
    max_closure=max(r["max_closure"] for r in volume.values())
    check(max_closure<5.e-13 and star["weight"]>0,"Solid displacements and patch map")
    # The target exposure is a second reading of the same paid trajectories.
    groups={k:v["group"] for k,v in e["work"]["records"].items()}
    for r in thermal["external"]:
        for d in r["comparisons"].values():
            by_case=d["test"]["case_effects"]
            check(set(groups)==set(by_case),"Power and timing execution identifiers differ")
            d["sources"]=[mean(val for c,val in by_case.items() if groups[c]==key) for key in ("Sarek","star","rasflow")]
            d["removed"]=[mean(val for c,val in by_case.items() if groups[c]!=key) for key in ("Sarek","star","rasflow")]
    return thermal,volume,star,study,_bracket_cases(e)


def _mechanism_values(e,put):
    inside=_installed_intervals(e)
    put("fixedAt4",sum(p["budget"]==4000 for p in inside.values()))
    put("fixedBoth",len(inside))
    use="wf-star-fresh-16-48"
    put("starInstalledU",math.ceil(inside[use]["U"]*1000)/1000,".3f")
    put("starInstalledT",math.floor(inside[use]["T"]*1000)/1000,".3f")
    by_group=_source_counts(e)
    for name,group in (("Sarek","sarek"),("Star","star")):
        for arm,tag in (("full","C"),("epsilon-highs","H"),("anytime-pareto-local-search","P")):
            put("least"+name+tag,by_group[group,4000,arm][1])
    for metric,suffix in (("final_hv","Hv"),("igd_plus","D")):
        r=get_test(e["families"]["execution"],"epsilon-highs",metric,4000)
        for name,group in (("Sarek","sarek"),("Star","star")):
            put("gain"+suffix+name,r["family_means"][group]*1e3,".2f")
        put("dropLo"+suffix,min(r["leave_one_family_out"].values())*1e3,".2f")
        put("dropHi"+suffix,max(r["leave_one_family_out"].values())*1e3,".2f")
        put("balanced"+suffix,r["family_balanced"]*1e3,".2f")
    large=_long_readback(e)
    for arm,tag in (("full","C"),("rank_cache","Cache"),("branch","B"),
                    ("scip-waveform-cuts","S"),("cp-sat-lns","P")):
        put("longEval"+tag,large[arm][2],",.1f")
        put("longJ"+tag,large[arm][3],".5f")
    count,nearest=_rate_sensitivity(e)
    close=nearest["seven","weighted"]
    check(close[1]=="wf-germline-fresh-04-48" and close[2]=="norton-service-Q90","Nearest integration limit")
    put("minRateLo",close[3],".5f")
    put("minRateHi",close[4],".5f")
    put("minRateChange",max(close[5:])*1.e5,".2f")
    put("newQ",count["additional"])
    put("qShared",count["overlap"])
    put("qNom",count["separate"])
    put("nNom",count["original"])
    put("nReference",count["control"])
    data,target,limits=_resolution_readback(e)
    mesh=e["checks"]["review"]["mesh"]
    rows=mesh["rows"]
    for i,key in enumerate(("h","t")):
        z=rows[key+"s08"]
        put("meshJ"+key,z["strain_ue"],".2f")
        put("meshBelow"+key,rows[key+"s06"]["strain_ue"],".2f")
        put("meshOpening"+key,z["opening_nm"],".3f")
        put("meshGain"+key,z["strain_ue"]-z["relaxed_ue"],".2f")
    put("fineOpening",max(rows[p+"s08"]["expansion"]["opening_nm"] for p in ("h","t"))*1.e11,".2f")
    put("fineStrain",max(rows[p+"s08"]["expansion"]["strain_ue"] for p in ("h","t"))*1.e10,".2f")
    put("meshLow",min(limits[tag,g][0] for tag in ("w00","w05","w02","w06") for g in ("h","t"))*1000,".1f")
    put("meshCtrl",min(limits[tag,g][1] for tag in ("w00","w05","w02","w06") for g in ("h","t"))*1000,".1f")
    put("meshGain",min(limits[tag,g][2] for tag in ("w00","w05","w02","w06") for g in ("h","t")),".2f")
    for tag,label in (("w00","Half"),("w05","One")):
        put("meshShift"+label,(data[tag]["base"][0]-data[tag]["h"][0])*1e3,".1f")
    put("meshClosure",max(q["balances"]["closure_K"] for q in rows.values())*1.e12,".2f")
    n,wrap,reverse=rows["hs08"]["directed"]
    put("directedN",n)
    put("directedWrap",wrap)
    put("directedFlip",reverse)
    put("meshN",len(rows))
    thermal,volume,star,study,brackets=_mechanisms(e)
    first,second=thermal["external"]
    for arm,key in (("full","Cp"),("anytime-pareto-local-search","Pls")):
        f=first["comparisons"][arm]
        put("peakDiff"+key,f["test"]["mean"],".2f")
        put("peakAt"+key,f["change"],".2f")
        put("tempDiff"+key,f["heat"],".2f")
        put("peakAtEnd"+key,second["comparisons"][arm]["test"]["mean"],".2f")
        put("firstHits"+key,f["hits"])
        put("peakLeast"+key,min(f["sources"]),".2f")
        put("peakBalanced"+key,mean(f["sources"]),".2f")
    put("peakPassed",sum(x["superior"] for batch in e["checks"]["temperature"]["tests"].values() for x in batch))
    put("peakTests",sum(map(len,e["checks"]["temperature"]["tests"].values())))
    put("peakAny",first["any"])
    put("peakN",first["nonflat"])
    put("peakCases",first["count"])
    put("peakAll",first["count"]+thermal["main"][0]["count"])
    put("peakCell",e["checks"]["temperature"]["nodes"][0])
    put("peakHolm",max(r["holm_p"] for r in e["checks"]["temperature"]["tests"]["external"]),".6f")
    for tip,g in (("Low","nominal"),("High","swing")):
        m=volume["original-"+g]
        for key,qty,fmt in (("Direct",m["opening_direct"],".2f"),("Excess",m["min_over"],".2f"),
                         ("Opening",m["terms"][-1],".2f"),("Change",m["changed_corner"],"d"),
                         ("All",m["over"],"d"),("Bias",m["mean_bias"],".2f")):
            put("bias"+key+tip,qty,fmt)
    for key,col,n in (("openReal","opening",2),("openFree","relaxed",2),("openGain","weight",2),
                      ("nodeForce","full_inputs",2),("starRed","reduced",2),("openExtra","direct",2)):
        put(key,star[col],"."+str(n)+"f")
    put("openAt",star["weight"]*(star["opening"]-star["relaxed"]),".2f")
    r=study["swing"].values()
    for field,col in (("tryOld","old_ok"),("tryFixed","local_ok"),("tryFirst","accepted"),("tryNext","passed"),
                      ("tryBest","valid"),("tryN","tries"),("trySaved","last"),("tryPrice","best"),
                      ("tryPrior","original_ok")):
        put(field,sum(u[col] for u in r))
    for name,n in _archive_gap(study).items():
        put(name,n)
    for name,n in _frame_measures().items():
        put(name,n,"g")
    for panel,method,_,lowest,avg in _reduction_fraction(e):
        if panel=="external" and method in ("full","epsilon-highs"):
            suffix="CP" if method=="full" else "EH"
            put("minimumShare"+suffix,lowest,".2f")
            put("meanShare"+suffix,avg,".2f")
    jobs=[job for row in e["targeted"]["bracket"]["rows"].values() for job in row["jobs"].values()]
    put("guardError",max(a["check_error"] for a in jobs)*1e7,".2f")
    put("guardMargin",min(p["margin"] for p in brackets),".3f")
    put("tryExact",sum(u["last"]==u["minimum"] for u in r))
    put("tryLeast",sum(u["minimum"] for u in r))
    put("trySame",sum(u["first"]==u["minimum"] and u["accepted"] for u in r))
    put("tryPlus",sum(u["tries"]==2 for u in r))
    put("savedTotal",sum(u["best"]-u["last"] for u in r))
    put("tryPcnt",100*(1-sum(u["last"] for u in r)/sum(u["best"] for u in r)),".1f")
    put("tryFail",sum(u["blind"] for u in r))
    for name,panel in (("ext","extension"),("str","stress")):
        cases=e["scalar"][panel]["cases"]
        m=mean(q["full"][1] for q in cases.values())
        comp,=[q for q in e["families"]["pair-"+panel+"/solvers"] if q["baseline"]=="scip-waveform-cuts"
                 and q["metric"]=="strain_at_30_cpu_s_ue"]
        check(set(cases)==set(comp["case_effects"]),"Matched long-calendar solver scope")
        orig=m+comp["mean"]
        put(name+"Full",m,".2f")
        put(name+"Scip",orig,".2f")
        put(name+"Pct",100*comp["mean"]/orig,".2f")
    put("joinAll",sum(t["n"] for t in brackets),",d")
    put("joinTime",sum(t["cpu"] for t in brackets),".1f")
    put("firstTime",e["targeted"]["proof"]["cpu_usec"]/1.e6,".1f")
    put("earlyFull",e["fixed"]["curve"]["full"][0],".4f")
    put("earlyOther",max(e["fixed"]["curve"][k][0] for k in EXTERNAL),".4f")
    put("pExcBest",max(d["test"]["holm_p"] for c in thermal.values() for r in c for d in r["comparisons"].values()),".5f")


def numerals(e):
    """Bind result-bearing prose to the same quantities as the tables and plots."""
    main,w,p,f = e["fixed"],e["work"],e["solid"],e["families"]
    q,eg = main["q"],p["lead"]
    fee = q["paid"][16000]
    cp = "full"
    h = "epsilon-highs"
    b = q["descriptive_4k_vs_16k"]
    a = f["price-ablation"]
    s = p["signal"]
    t = p["physical"]
    z = p["zero"]
    r = main["cap_fronts"]
    clock = e["timed"]["ports"]["cold"]
    v = {}
    def put(tag,num,fmt="d"):
        check(tag not in v,tag)
        v[tag] = format(num,fmt)
    def rate(tag,group):
        put(tag+"n",len(group))
        put(tag+"pass",sum(x["superior"] for x in group))
    frames=e["revision66"]["fb"]["primary"]
    check(len(frames)==3 and all(len(scenarios)>=6 for scenarios in frames.values()),"Application settings")
    for series in frames.values():
        base=series["base"]["profile"]
        for label,(period,bw,volume,pj) in {"base":(40,16,1,1),"fast":(20,16,1,1),
                "link":(40,8,1,1),"dynamic":(40,16,1,1),"energy":(40,16,1,.5),"wide":(40,16,2,1)}.items():
            profile=series[label]["profile"]
            check((profile["frame"],profile["gbps"],profile["full_traffic"],profile["pj"])==
                  (period,bw,volume*base["full_traffic"],pj) and (profile["common_W"]>0)==(label=="dynamic"),
                  "Single-factor setting")
            near(profile["slack_ms"],period-profile["reserved_ms"]-profile["compute_ms"],"Available frame slack")
    slack={k:s["fast"]["profile"]["slack_ms"] for k,s in frames.items()}
    check(min(slack,key=slack.get)=="fbnet-c-imagenet" and min(slack.values())>0,"Tightest fixed frame")
    put("fSlack",min(slack.values())*1000,".1f")
    fixed,_,joint=placements(e["inputs"])
    put("fixedlayout",fixed)
    put("fixedmesh",fixed*len(GRIDS))
    put("jointlayout",joint)
    sec=e["inputs"]["layout"]["section"]
    local=math.pi*(sec["post_diameter_um"]/(2*sec["section_pitch_um"]))**2
    effective=e["inputs"]["layout"]["pilot_assumptions"]["effective_post_area_fraction"]
    put("localfill",100*local,".1f")
    put("postfill",100*effective,".1f")
    put("occupancy",100*effective/local,".1f")
    loops=e["inputs"]["coupon"]["observation"]["models"]
    for k,arm in (("rmsflow","steady"),("rmsboth","steady-plus-primary")):
        put(k,loops[arm]["trace_RMSE_MPa"],".2f")
    put("deltaT",eg["peaks"][1]-eg["peaks"][0],".3f")
    put("deltaJ",eg["strains"][0]-eg["strains"][1],".1f")
    put("Jbefore",eg["strains"][0],".1f")
    put("Jafter",eg["strains"][1],".1f")
    example=e["inputs"]["physical_pairs"][LEAD]
    scale=example["power_scale"]
    check(example["period_ms"]==640 and abs(scale*3.5-25.)<1.e-10 and
          abs(.15*scale-15/14)<1.e-10 and ring_count(example["control"])==30,"Intrepid operating point")
    near(eg["energy"],(2*.15*scale*640+3.5*scale*320+.03*30)/1000,"Intrepid energy balance")
    put("leadJ",eg["energy"],".4f")
    put("qlo",eg["work"][0],".3f")
    put("qhi",eg["work"][1],".3f")
    choice=e["inputs"]["joint"][LEAD]
    trade=choice["tradeoff"]
    put("bestcontrol",min(w["summary"][k]["mean"] for k in RULES[:-1]),".5f")
    put("familymin",100*min(family_gains(e,k)[-1] for k in RULES[:-1]),".3f")
    put("familymax",100*max(family_gains(e,k)[-1] for k in RULES[:-1]),".3f")
    put("splitcases",sum(n>0 for n,u in main["split"].values()))
    put("splitgain",1e6*(main["overflow"]["on"][0]-main["overflow"]["off"][0]),".2f")
    for n,sfx in [("4000","four"),("16000","full")]:
        row=main["meter"][n][cp]
        put("prep"+sfx,row["prepare_ns"]/(10*row["paid_us"]),".1f")
        put("search"+sfx,row["search_ns"]/1.e9,",.0f")
        put("replay"+sfx,row["verify_ns"]/1.e9,".2f")
    put("certshare",sum(y["superior"] for y in a if y["metric"]=="method_cpu_ns"))
    put("bothsaving",-main["closure_groups"]["both"][1],".3f")
    pkey="wf-varlociraptor-16scatter-64/half"
    vg=e["inputs"]["physical_pairs"][pkey]["grids"]
    put("varspace",1e6*abs(vg["coarse"]["peak_K"]-vg["space-fine"]["peak_K"]),",.2f")
    put("vartime",1.e6*abs(vg["space-fine"]["peak_K"]-vg["time-fine"]["peak_K"]),".3f")
    put("varraw",1e6*t[pkey][3],",.2f")
    put("paircount",len({(k.split("/")[0],x["candidate"]) for k,x in e["inputs"]["physical_pairs"].items()}))
    put("cornerX",eg["winners"][0])
    put("cornerY",eg["winners"][1])
    put("alpha",e["inputs"]["material"]["wluf"][2],".1f")
    put("inset",e["inputs"]["layout"]["section"]["corner_inset_mm"],".2f")
    put("jointk",trade["switches"])
    put("jointcost",trade["energy_delta_mJ"],".3f")
    put("jointpeak",trade["solid_peak_delta_K"],".3f")
    put("jointgain",trade["solid_gain_time_fine_ue"],".2f")
    put("jointW",choice["evidence"]["max_ratio"],".4f")
    put("zeroQ",eg["conditions"]["norton-kelvin-service-Q0"][1],".3f")
    put("midQ",eg["conditions"]["norton-kelvin-service-Q50"][0],".3f")
    put("selectextra",e["inputs"]["distinct"])
    put("distinctlead",ring_count(e["inputs"]["physical_pairs"][LEAD]["candidate"]))
    put("totalproof",main["closure_groups"]["both"][0])
    put("costoff",main["closure_groups"]["off"][1],".3f")
    put("startpeak",s[0][1]*.25,".2f")
    put("starttrough",s[0][2]*.25,".0f")
    put("endpeak",s[1][1]*.25,".2f")
    special=e["inputs"]["signals"]
    trace=e["inputs"]["layout"]["trace"]
    base=2*trace["idle_W_per_chip"]*160+trace["compute_extra_W"]*80
    put("baseenergy",base,".0f")
    put("pulse",trace["setup_energy_mJ"]/trace["setup_slot_ms"],".2f")
    put("extraenergy",32*trace["setup_energy_mJ"],".2f")
    put("signalchanges",ring_count(special[0][0]))
    put("signalenergy",base+trace["setup_energy_mJ"]*ring_count(special[0][0]),".2f")
    put("firstcorner",special[0][1])
    put("secondcorner",special[1][1])
    put("firstJ",s[0][3],".3f")
    put("otherJ",s[0][4],".3f")
    put("secondJ",s[1][3],".3f")
    put("replaygap",s[1][3]-s[0][4],".3f")
    put("pairs",len(q["cases"])*len(q["seeds"]))
    for k,values in zip(("domain","scored"),main["k2"][:2],strict=True):
        put(k+"lo",values[0],",d")
        put(k+"hi",values[1],",d")
    put("maxgap",max(main["k2"][2][1],e["extra"]["held"]["worst_gap_ue"])*1e8,".2f")
    for key,x in main["coverage"].items():
        put(key.replace("_",""),x,",d")
    for n in (4000,16000):
        suffix = str(n//1000)
        for j,m in enumerate(METRICS):
            obj = q["means"][n][m]
            ref,x = obj[h],obj[cp]
            stem = ("hv","auc","igd")[j]+suffix
            put(stem,x,".6f")
            put(stem+"ref",ref,".6f")
            put(stem+"rel",100*abs(x/ref-1),".1f" if j==2 else ".2f")
            put(stem+"diff",abs(x-ref),".6f")
    rate("tests",f["two-budget"])
    rate("primary",f["price-nfe"])
    put("pmax",max(x["holm_p"] for x in f["two-budget"]),".4f")
    put("pbase",max(x["holm_p"] for x in f["price-nfe"]),".4f")
    put("cross",b[h]["mean"],".6f")
    put("crosslo",main["bootstrap"][h][0],".6f")
    put("crosshi",main["bootstrap"][h][1],".6f")
    put("crossmethods",sum(b[k]["mean"]>0 for k in EXTERNAL))
    put("xwins",b[h]["wins"])
    put("xties",b[h]["ties"])
    put("xlosses",b[h]["losses"])
    put("xpls",b[EXTERNAL[1]]["losses"])
    put("miraten",r["hpc-mira-2015-56"]["full4000"][5],".2f")
    put("miramax",r["hpc-mira-2015-56"][h+"16000"][-1],".2f")
    put("itfour",r[SAMPLE]["full4000"][2],".2f")
    put("itref",r[SAMPLE][h+"16000"][2],".2f")
    put("itcap",r[SAMPLE]["full16000"][-1],".2f")
    put("itearly",r[SAMPLE]["full4000"][-1],".2f")
    put("cost",fee[cp]["cpu_s"],",.0f")
    put("hcost",fee[h]["cpu_s"],",.0f")
    put("factor",fee[h]["cpu_s"]/fee[cp]["cpu_s"],".1f")
    put("cpu",main["method_cpu"][cp],".2f")
    put("cpudrop",100*(1-main["method_cpu"][cp]/main["method_cpu"]["v1"]),".2f")
    put("init",main["closure_ms"],".1f")
    put("over",-get_test(a,"proof","method_cpu_ns")["mean"]/1e9,".3f")
    put("experiments",q["positions"],",d")
    put("checks",q["positions"]*len(q["checkpoints"]),",d")
    put("offonly",main["closure_groups"]["off"][0])
    put("bothEarly",main["closure_groups"]["both"][0])
    put("neither",main["closure_groups"]["neither"][0])
    put("neithersaved",-main["closure_groups"]["neither"][1],".3f")
    put("extra",main["extra"],".1f")
    put("split",sum(t[1] for t in main["split"].values()))
    rate("ablation",a)
    projected=get_test(a,"projected","method_cpu_ns")
    put("fixedpairs",projected["available_pairs"])
    put("projseconds",projected["mean"]/1e9,".2f")
    check(projected["available_pairs"]==main["active"]["projected"]==120 and projected["superior"]
          and all(get_test(a,"projected",metric)["ties"]==12 for metric in ("hv_auc","igd_plus")),
          "Fixed-count projection coverage")
    put("components",sum(any(r["superior"] and r["baseline"]==arm for r in a) for arm in SWITCHES))
    for arm in SWITCHES:
        put("p"+arm,min(r["holm_p"] for r in a if r["baseline"]==arm),".4f")
        put("dt"+arm,get_test(a,arm,"method_cpu_ns")["mean"]/1e9,".3f")
        put("da"+arm,get_test(a,arm,"hv_auc")["mean"],".6f")
    rate("clock",f["ports-common-10"]+f["ports-common-30"])
    tests = f["ports-throughput"]+f["ports-integral"]
    check(len({x["holm_p"] for x in tests})==1 and all(x["wins"]==12 for x in tests),"Timing wins")
    check(clock["order"]["first"]==clock["order"]["second"],"Paired order balance")
    put("firstclock",clock["order"]["first"])
    put("clockpairs",sum(clock["order"].values()))
    put("clockwins",tests[0]["wins"])
    for key in ("ports-throughput","ports-integral"):
        check(len(f[key])==2 and all(r["p"]==1/4096 and r["holm_p"]==2*r["p"] for r in f[key]),
              "Each one-sided scoring family covers two deadlines")
    put("clockp",tests[0]["holm_p"],".6f")
    put("smslost",get_test(f["ports-common-10"],"sms-emoa","hv_auc")["losses"])
    check(v["smslost"]==str(get_test(f["ports-common-30"],"sms-emoa","hv_auc")["losses"]), "SMS-EMOA counts")
    put("clockmax",max(r["holm_p"] for r in f["ports-common-10"]+f["ports-common-30"]),".4f")
    for t0 in ("10","30"):
        put("added"+t0,clock["mean"]["nfe_"+t0],",.0f")
        put("timeauc"+t0,clock["mean"]["hv_auc_"+t0],".6f")
    for block,key in (("extension","ex"),("stress","stress")):
        a = f["pair-"+block+"/ablation"]
        put(key+"cache",get_test(a,"rank_cache","resolved_per_cpu_s")["mean"],".1f")
        put(key+"proj",get_test(a,"projected","resolved_per_cpu_s")["mean"],",.0f")
        put(key+"p",max(r["holm_p"] for r in f["pair-"+block+"/solvers"]),".4f")
        put(key+"branch",max(r["holm_p"] for r in f["pair-"+block+"/branch"]),".5f")
    put("sign",p["new_grids"])
    put("goodpair",p["paired_pass"])
    put("weakJ",p["weakest"],".2f")
    put("auditspace",sum(r[4]>=.001 for r in t.values()))
    put("audittime",sum(r[4]>=.005 for r in t.values()))
    put("modeldelta",min(r[2]-r[7] for r in t.values()),".2f")
    put("modelplus",max(r[2]-r[7] for r in t.values()),".2f")
    put("modelgain",min(r[7]-abs(r[2]-r[7]) for r in t.values()),".2f")
    put("oldmin",min(min(r[:3]) for r in p["historical"].values()),".2f")
    put("oldmeshes",3*len(p["historical"]))
    put("oldunique",p["old_distinct"])
    put("zero",z["improved"])
    put("excluded",z["thermal_exclusion"])
    put("excludedgain",z["feasible_gain_excluded"])
    put("joint",p["joint"]["max_ratio"],".3f")
    put("jointmin",p["joint"]["solid_gain_ue"],".2f")
    put("reserve",1000*p["joint"]["solid_paired_K"],".1f")
    put("varhalf",1e6*t["wf-varlociraptor-16scatter-64/half"][4],".1f")
    put("varone",1e6*t["wf-varlociraptor-16scatter-64/one"][4],".1f")
    put("vn",min(t["wf-varlociraptor-16scatter-64/nominal"][:3]),".2f")
    put("snakehalf",min(t["wf-snakemake-rna-12sample-trim-56/half"][:3]),".2f")
    put("snake",1e3*t["wf-snakemake-rna-12sample-trim-56/one"][4],".3f")
    put("proposals",w["proposed"],",d")
    put("eligible",w["qualified"],",d")
    put("unique",w["fine"]-len(w["records"]))
    put("unseen",len(w["records"]))
    put("workp",max(t["holm_p"] for t in f["unseen"]),".6f")
    put("workpass",w["summary"]["weighted"]["accepted"])
    put("workratio",w["summary"]["weighted"]["mean"],".5f")
    put("workdrop",100*(1-w["summary"]["weighted"]["mean"]),".2f")
    put("use",w["summary"]["weighted"]["usable"],".2f")
    put("baseuse",w["summary"]["strain_ue"]["usable"],".2f")
    for tag,value in zip(("qreject","qsole","qgain","qkeep"),work_diagnostic(w),strict=True):
        put(tag,value)
    put("nomstrain",proposal_gain(w,"strain_ue"),".2f")
    put("nomweight",proposal_gain(w,"weighted"),".2f")
    put("prestrain",response_gain(w,"strain_ue"),".2f")
    put("preweight",response_gain(w,"weighted"),".2f")
    put("leastdrop",100*min(min(w["summary"][k]["drop"].values()) for k in RULES[:-1]),".3f")
    put("optima",len(p["public_optima"]))
    put("closecost",e["inputs"]["steady_rate"],".5f")
    put("life",e["life"]["numeric_lifetime_covered_tiers"])
    put("lifebase",e["life"]["planned_tiers"])
    x=e["extra"]
    held,play=x["held"],x["observations"]
    volume,models=x["transport"],x["probes"]
    cuts=x["cuts"]
    run=f["execution"]
    put("heldpass",sum(d["superior"] for d in run))
    put("heldmax",max(d["holm_p"] for d in run),".5f")
    put("heldclosed",held["closed"])
    put("heldhv",held["means"]["4000"][cp]["final_hv"],".5f")
    put("heldhvref",held["means"]["16000"][h]["final_hv"],".5f")
    put("heldigd",100*(1-held["means"]["4000"][cp]["igd_plus"]/held["means"]["4000"][h]["igd_plus"]),".1f")
    put("independent",min(min(d.values()) for d in held["drop_two"].values()),".6f")
    put("altdiff",min(min(d["family_balanced"],*d["leave_one_family_out"].values()) for d in run),".6f")
    for label in ("main","external"):
        z=x["design"][label]
        sig=[r for r in z["cases"].values() if r["effect_ue"]>1.e-6]
        put(label+"active",len(sig))
        put(label+"lo",min(r["effect_ue"] for r in sig),".2f")
        put(label+"hi",max(r["effect_ue"] for r in sig),".2f")
        levels=z["summary"]["90"]
        put(label+"hits",levels["stats"]["full/4000"]["hits"])
        put(label+"runs",levels["n"])
        put(label+"maxk",max(max(r["targets"]["90"]["counts"]["full/4000"]) for r in sig))
        put(label+"ext",max(j["hits"] for a,j in levels["stats"].items() if a.endswith("/4000") and a!="full/4000"))
        aft=x["other_target"][label]["summary"]["90"]
        put(label+"off",max(j["hits"] for a,j in aft["stats"].items() if a.endswith("/4000") and a!="full/4000"))
    cohorts=x["design"]["main"]["cases"]
    put("minimal",sum(transfer_proofs(x).values()))
    c="wf-sarek-germline-w1-t02-48"
    put("required",cohorts[c]["targets"]["90"]["target"],".2f")
    for j,k in enumerate(("const","twoval","fourval")):
        put(k,cuts["records"][c]["certified"][j],".2f")
    z=next(u for u in held["cross"] if u["baseline"]==h)
    for name in ("wins","ties","losses"):
        put("e"+name,z[name])
    put("jumps",sum(d["activated"] for d in held["overflow"].values()))
    put("extensions",sum(d["updates"] for d in held["overflow"].values()))
    put("atfour",q["paid"][4000]["full"]["median_method_s"],".2f")
    put("cold",q["paid"][4000]["full"]["cpu_s"],",.0f")
    put("coldpct",q["paid"][4000]["full"]["cpu_s"]/fee[h]["cpu_s"]*100,".1f")
    put("pairsaligned",sum(k[1]>j[1] for k,j in zip(*play["timing"][cp],strict=True)))
    for j,tag in enumerate(("prefix","terminal")):
        put(tag+"prep",median(k[1] for k in play["timing"][cp][j])*1.e-9,".2f")
    put("replays",sum(row[1] for row in main["k2_rows"]),",d")
    put("pricing",sum(row[0] for row in main["k2_rows"]),",d")
    put("repeats",sum(play["proof"]),",d")
    put("eproofmin",min(play["proof"]))
    put("eproofmax",max(play["proof"]))
    put("epop",len(play["proof"])*2*48*47,",d")
    put("fourspace",cuts["four"],",d")
    put("fourfocus",cuts["visits"],",d")
    put("fourcovered",sum(r["gap_ue"][2]<=1.e-6 for r in cuts["records"].values()))
    put("fourmiss",max(r["gap_ue"][2] for r in cuts["records"].values()),".3f")
    put("layercheck",cuts["panel_checks"],",d")
    put("layers",cuts["panel_checks"]//128)
    put("maxcheck",cuts["check_error"]*1.e13,".2f")
    put("maxarea",cuts["hv_gap"],".3f")
    put("proofcal",cuts["calibration"]["evaluated"],",d")
    for key,z in (("one",cuts["curve"][0]),("all",cuts["curve"][-1])):
        for suffix,num in zip(("tight","found","exclude"),z,strict=True):
            put(key+suffix,100*num,".2f" if suffix=="exclude" else ".1f")
    for j,tag in enumerate(("early","last","area","dist")):
        y=[row[j] for row in x["ring"].values()]
        put("ring"+tag,mean(y),".5f")
        put("ring"+tag+"wins",sum(v>1.e-10 for v in y))
    put("physunique",volume["unique"])
    put("physlinks",volume["links"])
    for prof,tag in (("nominal","nom"),("swing","hot")):
        r=volume["summary"][prof]
        z=r["methods"]
        put(tag+"rank",r["order"]["search"]["rho"],".3f")
        put(tag+"fresh",r["order"]["robust"]["rho"],".3f")
        put(tag+"gain",z[cp]["even"]["gain"],".2f")
        put(tag+"next",max(o["even"]["gain"] for a,o in z.items() if a!=cp),".2f")
        put(tag+"target",z[cp]["at24"])
        put(tag+"other",max(o["at24"] for a,o in z.items() if a!=cp))
        put(tag+"whole",z[cp]["any90"])
        put(tag+"regret",z[cp]["even"]["regret"],".3f")
        for col,num in zip(("win","tie","loss"),z[h]["even"]["full_wtl"],strict=True):
            put(tag+col,num)
    points={y["k"]:y for y in volume["records"]["wf-star-fresh-15-48"]["points"] if cp in y["owners"]}
    check(points[10]["tag"].split(":")[0]==points[12]["tag"].split(":")[0],"Changed layout in workload shift")
    put("starbefore",points[10]["nominal"]["solid"]-points[12]["nominal"]["solid"],".4f")
    put("starafter",points[12]["swing"]["solid"]-points[10]["swing"]["solid"],".2f")
    for key,tag in (("seven","linear"),("power","nonlinear")):
        put(tag+"flow",volume["work"][cp][key]["accept"])
        put(tag+"effect",volume["work"][cp][key]["gain"],".2f")
    columns=model_contrasts(x)
    hit=[z for z in columns.values() if z[0]>1.e-6]
    tied=[z for z in columns.values() if abs(z[0])<=1.e-6]
    check(len(hit)+len(tied)==16 and all(min(z[1:])>1.e-6 for z in hit),"Transfer of strict search advantages")
    put("strictsolid",len(hit))
    put("tiesolid",len(tied))
    put("largestloss",max(-min(z[1:]) for z in tied),".4f")
    put("positivemin",min(min(z[1:]) for z in hit),".3f")
    strata=group_targets(e)
    check(set(strata)=={"sarek","rna-seq-star-deseq2"},"Trace cohorts")
    for tag,g in zip(("sa","st"),(strata["sarek"],strata["rna-seq-star-deseq2"]),strict=True):
        put(tag+"cases",g["n"])
        put(tag+"low",100*g["ratio"][0],".1f")
        put(tag+"high",100*g["ratio"][1],".1f")
        put(tag+"kmin",g["k"][0])
        put(tag+"kmax",g["k"][1])
        hits=g["hits"]
        put(tag+"total",g["n"]*len(held["seeds"]))
        put(tag+"good",hits["full/4000"])
        put(tag+"eps",hits[h+"/4000"])
        put(tag+"long",hits[h+"/16000"])
        check(hits[h+"/4000"]==hits["anytime-pareto-local-search/4000"]==
              max(hits[a+"/4000"] for a in METHODS if a!=cp),"Strongest target comparators")
    cert=threshold_bands(x)
    for j,tag in enumerate(("band","bandzero","bandtwo","bandfour")):
        put(tag,100*mean(m["full/4000"][j] for m in cert.values()),".1f")
    put("bandother",100*max(mean(m[a+"/4000"][0] for m in cert.values()) for a in METHODS if a!=cp),".1f")
    put("bandlong",100*mean(m["full/16000"][0] for m in cert.values()),".1f")
    proof=transfer_proofs(x)
    for cap,tag in ((2,"constonly"),(4,"lowonly")):
        put(tag,sum(ok and max(cohorts[c]["targets"]["90"]["counts"]["full/4000"])<=cap
                     for c,ok in proof.items()))
    c="wf-snakemake-rna-12sample-trim-56"
    put("trimlimit",cohorts[c]["targets"]["90"]["target"],".2f")
    put("trimlo",cuts["records"][c]["certified"][2],".2f")
    put("trimhi",max(min(y for i,y in f if i<=6) for f,_ in play["fronts"]["main"][c][cp]),".2f")
    targets=physical_targets(x,volume["records"])
    for tag,prof in (("nom","nominal"),("hot","swing")):
        rows=targets[prof]
        low,last,again,allpts,same=physical_counts(rows)
        check(len(rows)==volume["summary"][prof]["active"] and last==volume["summary"][prof]["methods"][cp]["at24"]
              and allpts==volume["summary"][prof]["methods"][cp]["any90"],"Different physical targets")
        put(tag+"lowcount",low)
        put(tag+"redo",again)
        put(tag+"least",same)
        err=[p[prof]["solid"]-p[prof]["robust"] for q in volume["records"].values() for p in q["points"]]
        check(len(err)==242 and min(err)>0,"Direction of physical discrepancy")
        put(tag+"mae",mean(err),".2f")
    c="wf-somatic-fresh-08-48"
    case=targets["swing"][c]["methods"]
    a,b=case[cp],case["como-catcmawm"]
    check(all(p["tag"].startswith("interior:") for p in volume["records"][c]["points"]
              if cp in p["owners"] and p["k"] in (a["old"],a["first"]) or
              "como-catcmawm" in p["owners"] and p["k"]==b["first"]),"Different placement on somatic 08")
    put("sorig",a["old"])
    put("sfrac",a["ratio"]*100,".2f")
    put("sfirst",a["first"])
    put("sref",b["first"])
    put("sbest",b["first_ratio"]*100,".2f")
    paired=placement_study(x)
    put("moved",sum(len(t) for t in x["interior"].values()))
    for g,tag in (("seven","lin"),("power","pow")):
        z=paired["effects"][cp][g]
        put(tag+"swapped",z["changed"])
        put(tag+"same",z["accepted"]-z["changed"])
        put(tag+"sched",z["schedule"],".2f")
        put(tag+"geom",z["at_constant"]+z["at_choice"],".3f")
        for strategy,code in (("fixed","keep"),("work","pick")):
            y=paired["decisions"][strategy][cp][g]
            put(tag+code,y["accept"])
            put(tag+code+"gain",y["gain"],".2f")
    for profile,tag in (("nominal","inNom"),("swing","inHot")):
        put(tag,mean(paired["caps"][cp][profile]),".2f")
        put(tag+"other",max(mean(y[profile]) for k,y in paired["caps"].items() if k!=cp),".2f")
    put("solidtest",x["sample"]["n"])
    put("randompairs",min(r["strain"]["free_ue"]["order"]["agree"] for r in x["sample"]["records"].values()))
    put("ordercases",volume["summary"]["swing"]["order"]["robust"]["n"])
    for case,tag in (("hpc-intrepid-2010-64","ri"),("wf-snakemake-rna-12sample-trim-56","rs")):
        obs=x["sample"]["records"][case]
        group=obs["strain"]["robust_ue"]
        put(tag+"heat",RANDOM_LOAD_W[case])
        put(tag+"rho",group["order"]["rho"],".4f")
        put(tag+"agree",group["order"]["agree"])
        put(tag+"error",group["mean_abs_ue"],".1f")
    put("drawspercase",len(obs["points"]))
    put("drawpairs",math.comb(len(obs["points"]),2))
    put("rescaled",min(models["geometry"][z]["rho"] for z in ("fill51","fill85","inset42","inset66")),".3f")
    for k,tag in (("alternating0","odd"),("alternating1","even"),("pulse100","large")):
        put(tag+"rho",models["geometry"][k]["rho"],".3f")
        put(tag+"diff",models["geometry"][k]["delta"],".3f")
        put(tag+"regret",models["geometry"][k]["regret"],".2f")
    put("repl",x["power"]["replays"])
    put("samples",x["rank"]["n"])
    decisions=[r["methods"]["weighted"]["seven"] for r in x["rank"]["records"].values()]
    rejected=[z["critical"] for z in decisions if not z["passed"]]
    check(all(z["passed"] or z["state"]=="increase" and z["upper"]>1 for z in decisions)
          and all(s.endswith("-Q90") for s in rejected),"Worst-rate rejection explanation")
    put("badkelvin",sum(z.startswith("norton-kelvin-") for z in rejected))
    put("badpure",sum(z.startswith("norton-service-") for z in rejected))
    for key,tag in (("seven","s"),("kelvin","k"),("power","n")):
        details=x["rank"]["rank"][key]
        line=details["weighted"]
        put(tag+"rho",line["rho"],".3f")
        put(tag+"regret",line["regret"],".4f")
        put(tag+"top",line["hits"])
        put(tag+"proxy",details["proxy"]["rho"],".3f")
    for key,tag in zip(("1","2","3.53"),("low","med","high"),strict=True):
        item=x["bridge"][key]
        put(tag+"delta",item["delta"],".4f")
        put(tag+"ctrl",item["without"],".4f")
        put(tag+"q",item["q90_wtl"][0])
        for col,num in zip(("wins","ties","losses"),item["wtl"],strict=True):
            put(tag+col,num)
    for key,tag in (("E75","soft"),("E125","hard"),("Q120","sensitive")):
        put(tag+"pass",models["work"][key]["passed"])
        put(tag+"flip",len(models["work"][key]["flips"]))
    for r in f["single-rate"]:
        # The exact Q90 adjusted probability is 1/128. Round ties upward in print.
        probability=Decimal(str(r["holm_p"])).quantize(Decimal("0.000001"),rounding=ROUND_HALF_UP)
        put("single"+r["baseline"],probability,".6f")
    example=handoff_example(x)
    put("trimzero",example["U"][0],".2f")
    put("trimtwo",example["U"][1],".2f")
    put("trimstage",100*example["share"],".1f")
    put("trimhits",example["hits"][cp])
    put("trimctrl",example["hits"][h])
    put("postcpu",cuts["cpu_usec"]/1.e6,",.1f")
    parts=budget_partition(x)
    for tag,id_ in (("arch",cp+"/4000"),("other",h+"/4000"),("wide",cp+"/16000")):
        for key,j in (("covered",0),("open",1),("gap",2)):
            put(tag+key,100*mean(b[id_][j] for b in parts.values()),".2f")
    check(all(mean(v[h+"/4000"][0] for v in parts.values())>=mean(v[a+"/4000"][0] for v in parts.values())
              for a in METHODS[1:]),"Closest certificate comparator")
    hold=x["design"]["external"]["summary"]
    for key,frac in (("loose","75"),("strict","95")):
        stat=hold[frac]["stats"]
        put(key+"our",stat["full/4000"]["hits"])
        put(key+"best",max(stat[a+"/4000"]["hits"] for a in METHODS[1:]))
    z=hold["90"]["stats"]
    j=z[h+"/4000"]
    check(j["more"]==j["fewer"]==j["only_other"]==0 and j["hits"]==j["both"],"Common control decisions")
    put("epsequal",j["both"])
    put("epsmiss",j["only_full"])
    put("plsabove",z["anytime-pareto-local-search/4000"]["fewer"])
    put("plsequal",z["anytime-pareto-local-search/4000"]["both"]-z["anytime-pareto-local-search/4000"]["fewer"]
        -z["anytime-pareto-local-search/4000"]["more"])
    check(z["anytime-pareto-local-search/4000"]["more"]==0 and
          x["other_target"]["external"]["summary"]["90"]["stats"]["full/4000"]["hits"]==hold["90"]["n"],
          "Joint target counts")
    put("mainbest",x["design"]["main"]["summary"]["90"]["stats"]["nsga-ii/4000"]["hits"])
    check(next(a for a in METHODS[1:] if x["design"]["main"]["summary"]["90"]["stats"][a+"/4000"]["hits"]==int(v["mainext"]))=="nsga-ii","Closest initial target comparator")
    decision=archive_choices(x)
    put("rescued",sum(m["passed"] and not m["low"] for m in decision.values()))
    check(all(m["passed"] for m in decision.values() if m["low"]),"Previously adequate choice was lost")
    c="wf-star-fresh-16-48"
    star=decision[c]
    pts=volume["records"][c]
    saved={q["k"]:q for q in pts["points"] if cp in q["owners"]}
    old,new=saved[star["old"]],saved[star["new"]]
    work=pts["work"][cp]
    check(old["tag"].startswith("interior:") and new["tag"].startswith("interior:")
          and pts["points"][work["index"]]==new and all(work[l]["accepted"] for l in ("seven","power"))
          and new["k"]==star["first"]==star["least"] and not star["low"] and star["passed"],
          "STAR reselection at constant placement")
    put("starold",old["k"])
    put("starnew",new["k"])
    for tag,prof,prec in (("starcold","nominal",".2f"),("starhot","swing",".2f")):
        put(tag,old[prof]["solid"]-new[prof]["solid"],prec)
    for tag,name in (("starbase","nominal"),("starorig","before"),("starnow","after")):
        put(tag,100*star[name],".1f")
    put("starflow",work["seven"]["upper"],".3f")
    put("starlaw",work["power"]["upper"],".3f")
    put("snext",decision["wf-somatic-fresh-08-48"]["new"])
    put("snextgap",100*(.9-decision["wf-somatic-fresh-08-48"]["after"]),".2f")
    put("snextval",100*decision["wf-somatic-fresh-08-48"]["after"],".2f")
    put("heldfee",held["paid"][cp]["cpu_usec"]/1.e6,",.0f")
    put("heldhi",held["paid"][h]["cpu_usec"]/1.e6,",.0f")
    put("candidatecount",volume["work"][cp]["nominated"])
    put("bothopen",main["closure_groups"]["both"][0])
    groups=list(main["closure_groups"].values())
    check(sum(a for a,_ in groups)==get_test(f["price-ablation"],"proof","method_cpu_ns")["available_pairs"],"Opening denominator")
    near(sum(a*b for a,b in groups)/sum(a for a,_ in groups),
         -get_test(f["price-ablation"],"proof","method_cpu_ns")["mean"]/1e9,"Whole-run proof cost")
    put("highseconds",fee[h]["median_method_s"],".2f")
    put("testhigh",held["paid"][h]["median_cpu_s"][1],".2f")
    put("testsearch",held["paid"][cp]["median_cpu_s"][1],".2f")
    put("testfactor",held["paid"][h]["cpu_usec"]/held["paid"][cp]["cpu_usec"],".2f")
    put("devfactor",fee[h]["cpu_s"]/fee[cp]["cpu_s"],".2f")
    for key,tag in (("seven","linear"),("kelvin","kelvin")):
        put(tag+"excess",x["rank"]["rank"][key]["weighted"]["regret"],".6f")
    # Only the archive on the fixed interior placement supports this absolute comparison.
    eye=solid_choice(paired["inside"],c)
    for code,value in eye.items():
        put("site"+code,value,".2f")
    check(abs(eye["at"]-new["swing"]["solid"])<1.e-9,"Changed STAR 16 response")
    hits=[m for m in decision.values() if m["passed"] and m["end"]]
    put("commonhot",len(hits))
    for lab,col in (("earlyk","new"),("lastk","last")):
        put(lab,mean(m[col] for m in hits),".1f")
    put("samepool",sum(row["local_ok"] for row in decision.values()))
    check({c:(s["old"],s["local"]) for c,s in decision.items() if s["old"]!=s["local"]}==
          {"wf-star-fresh-12-48":(10,8),"wf-star-fresh-13-48":(12,10)} and
          all(s["low"] and not s["local_ok"] and s["passed"] for s in decision.values() if s["old"]!=s["local"]),
          "Own-frontier sensitivity")
    put("siteown",old["swing"]["solid"],".2f")
    put("sitesaved",sum(m["last"]-m["new"] for m in hits))
    put("meanfewer",mean(m["last"]-m["new"] for m in hits),".1f")
    put("againonly",sum(m["passed"] and not m["end"] for m in decision.values()))
    put("lastonly",sum(m["end"] and not m["passed"] for m in decision.values()))
    check(all(sum(m[s] for m in decision.values())==int(v[j]) for s,j in
              (("end","hottarget"),("passed","hotredo"),("low","hotlowcount"))),"Solid policy alignment")
    check(all(hit["hits"]==int(v["externalext"]) and hit["only_full"]==int(v["epsmiss"])
              for hit in (j,z["anytime-pareto-local-search/4000"]))
          and v["epsmiss"]==str(int(v["sttotal"])-int(v["steps"])),"STAR losses per method")
    check(all(min(y for seq in record["targets"]["90"]["counts"].values() for y in seq if y is not None)>=6
              for name,record in x["design"]["external"]["cases"].items() if name.startswith("wf-star-")),
          "Cheaper qualification on STAR")
    check(all(e["inputs"]["physical_pairs"][cell]["control"]==item["control"] and
              item["control"].startswith("interior:") and item["schedule"].startswith("interior:")
              for cell,item in e["inputs"]["joint"].items()),"Joint choices do not share the interior controls")
    put("refinedcases",check_joint_population(e))
    put("poolbound",e["joint_search"]["search"]["proposed"],",d")
    put("poolfine",e["joint_search"]["stages"]["fine"]["released"])
    put("pool3d",e["joint_search"]["stages"]["solid"]["released"]//len(GRIDS))
    key="wf-snakemake-rna-12sample-trim-56/one"
    anchor=e["inputs"]["physical_pairs"][key]
    item=e["inputs"]["joint"][key]
    thermal=ring_count(anchor["control"])
    check(thermal==ring_count(anchor["candidate"])==ring_count(item["schedule"]) and
          len({anchor["control"],anchor["candidate"],item["schedule"]})==3 and
          anchor["control"]==item["control"] and all(a.startswith("interior:") for a in
              (anchor["control"],anchor["candidate"],item["schedule"])),"Fixed Snakemake comparison")
    put("thermalcount",thermal)
    put("narrowmargin",1000*p["physical"][key][5],".1f")
    put("widermargin",1000*item["evidence"]["solid_paired_K"],".1f")
    put("safejoin",item["evidence"]["solid_gain_ue"],".2f")
    for panel,tag in (("extension","long"),("stress","alt")):
        tests=f["pair-"+panel+"/solvers"]
        result=get_test(tests,"scip-waveform-cuts","strain_at_30_cpu_s_ue")
        check(result["mean"]<get_test(tests,"cp-sat-lns","strain_at_30_cpu_s_ue")["mean"],"Closest solver")
        put(tag+"adv",result["mean"],".3f")
    check(all((1 if n=="1" else -1)*delta>0 for n,row in x["bridge"].items() for delta in row["by_group"].values()),"Within-family constitutive effects")
    r=followup(e)
    h="epsilon-highs"
    a="full"
    opt=r["stats"]
    valid=r["records"]
    req=[k for k in valid if valid[k]["k"]]
    failed={c for c in req if any(k!=valid[c]["k"] for k in valid[c]["uses"][a][0])}
    (miss,)=failed
    check("-star-" in miss and len(set(valid[miss]["uses"][a][0]))==1,"Different 4K overshoot")
    put("missid",int(miss.split("-")[-2]))
    put("missk",valid[miss]["k"])
    put("missactual",valid[miss]["uses"][a][0][0])
    put("missrecover",valid[miss]["uses"][a][1].count(valid[miss]["k"]))
    for j,prefix in enumerate(("prefix","final")):
        for key,method in (("ours",a),("exact",h),("local",METHODS[2])):
            put(prefix+key,opt[method,j][0])
    put("preclosed",r["direct"])
    put("afterjoin",r["active"]-r["direct"])
    put("joinspace",r["join"]["denominator"]/1.e9,".2f")
    put("joinwaves",r["join"]["full"])
    put("holdprice",r["cost"],",.0f")
    put("holdfour",r["price"]["candidate"],",d")
    put("holdvisits",r["price"]["evaluations"],",d")
    put("pricepairs",r["price"]["n"])
    put("decimals",math.ceil(r["price"]["delta"]*1e8))
    put("localwindows",r["price"]["tested"])
    put("nearfound",100*r["price"]["recalled"]/(20*r["price"]["tested"]),".1f")
    put("lowexact",r["low"]["external",a,0,4][0])
    put("lowsecond",r["low"]["external",h,0,4][0])
    put("boundminimum",r["tests"]["minimum"][-1],".4f")
    put("boundreached",r["tests"]["reach"][-1],".5f")
    put("boundwins",r["tests"]["minimum"][0])
    put("cftest",r["cf"][a])
    put("cfother",max(r["cf"][m] for m in EXTERNAL))
    for i,k in enumerate(("banda","bandb","bandc")):
        put(k,r["dev"][i],".2f")
    tree=r["sens"]
    check(len({p["hits"] for p in tree.values()})==1 and r["same"]==16 and
          tree["500"]["failed"]==tree["5000"]["failed"] and
          all(v<1e-7 for v in r["dev"][3:]),"Node study or price partition changed")
    put("treehits",tree["48"]["hits"])
    put("treeruns",r["cpfirst"])
    put("treeerrors",tree["500"]["failed"])
    put("cleanruns",r["clean"])
    put("cleanhit",tree["5000"]["clean"])
    put("deepcalls",tree["5000"]["over48"])
    put("allcalls",tree["5000"]["calls"],",d")
    put("heldten",r["clock"][a][10][0])
    put("heldthirty",r["clock"][a][30][0])
    for j,n in enumerate(("4000","16000")):
        met=main["meter"][n]["full"]
        put(("prepfast","preplong")[j],met["prepare_ns"]*1.e-9,",.0f")
    ph=r["physical"]
    for name,key in (("low","pold"),("local_ok","plocal"),("end","plast")):
        put(key,ph["tests"][name][2],".4f" if name!="end" else ".3f")
    check(ph["tests"]["low"][1]==0 and ph["tests"]["end"][:2]==(1,3),"Different paired successes")
    for role,name in (("nominal","n"),("swing","s")):
        row=ph[role]
        for k,val in zip(("adv","lo","hi"),row["average"][h],strict=True):
            put("ci"+name+k,val,".2f")
        put("bias"+name,row["bias"][1],".2f")
        put("minsub"+name,row["small"][1],".2f")
        put("base"+name,row["S"],".2f")
        check(row["wrong"]==r["active"],"Different direct absolute-limit policy")
    put("lowpoints",ph["nominal"]["small"][0])
    put("badchoice",ph["nominal"]["wrong"])
    put("savedenergy",trace["setup_energy_mJ"]*ph["saved"],".3f")
    put("savedpct",100*ph["saved"]/mean(t["last"] for t in archive_choices(x).values()
                                           if t["passed"] and t["end"]),".1f")
    put("worklo",ph["work"][0],".5f")
    put("workhi",ph["work"][1],".5f")
    put("xnon",ph["table"]["strain/"+LEAD][2][1],".3f")
    put("xjoint",ph["table"]["joint/"+LEAD][0][1],".3f")
    put("distinctworks",ph["unique"])
    for i,k in enumerate(("linear","two","strong")):
        put("sol"+k,ph["strain"][i][0])
        put("jwork"+k,ph["joint"][i][2],".3f")
    check(len({q[0] for q in ph["joint"]})==1,"Model-dependent count on joint pair replay")
    put("jsol",ph["joint"][0][0])
    _mechanism_values(e,put)
    _site_values(e,put)
    _values65(e["design65"],put)
    _values66(e,put)
    return v
JOINT_RECORD = "564939ccdf277721e31d8997492b156f7727dc38b13eb23eabb0c74e5fb2a4c9"
FORMAL_SIZES = {'price-nfe': 12, 'two-budget': 36, 'endpoint': 14, 'price-ablation': 15, 'unseen': 3, 'execution': 36, 'nonlinear': 6, 'single-rate': 2, 'ports-common-10': 12, 'ports-common-30': 12, 'ports-throughput': 2, 'ports-integral': 2, 'ports-disable': 4, 'ports-cost': 2, 'lookup-common-10': 12, 'lookup-common-30': 12, 'lookup-throughput': 2, 'lookup-integral': 2, 'lookup-disable': 4, 'lookup-cost': 4, 'pair-extension/solvers': 4, 'pair-extension/branch': 2, 'pair-extension/ablation': 9, 'pair-stress/solvers': 4, 'pair-stress/branch': 2, 'pair-stress/ablation': 9}


def _rank_vector(xs):
    ranks=[]
    for x in xs:
        ranks.append(sum(t<x for t in xs)+.5*(sum(t==x for t in xs)-len(xs)))
    return ranks


def _spearman(x,y):
    a,b=map(_rank_vector,(x,y))
    d=math.sqrt(sum(i*i for i in a)*sum(j*j for j in b))
    return sum(i*j for i,j in zip(a,b,strict=True))/d if d else None


def _audit_external(data):
    """Independently reconstruct the 160 paired archives and the two earlier terminal observations."""
    ex,f=data["extra"],data["families"]
    held=ex["held"]
    source=ex["observations"]
    main=data["fixed"]
    rows=main["k2_rows"]
    check(len(rows)==240 and sorted(d for d,r,g in rows)==sorted(d["two"] for d in ex["cuts"]["records"].values()
          for _ in range(20)) and all(0<r<=n and -1.e-9<=g<=1.e-6 for n,r,g in rows) and
          [[min(t),max(t)] for t in zip(*rows)]==main["k2"],"Two-transfer counts or closure gaps")
    for arm in METHODS:
        for j,budget in enumerate((4000,16000)):
            rows=source["timing"][arm][j]
            clock,prep,verify=zip(*rows,strict=True)
            meter=main["meter"][str(budget)][arm]
            check(len(rows)==240 and all(min(a)>0 for a in rows) and
                  [sum(x) for x in (clock,prep,verify)]==[meter[k] for k in ("search_ns","prepare_ns","verify_ns")],
                  "Measured search, preparation or verification time")
            if j:
                near(median(clock)*1.e-9,main["method_cpu"][arm],"Median search CPU")
    for alt,table in ((False,"design"),(True,"other_target")):
        pred=transfer_decisions(source["fronts"],controls_only=alt)
        check(pred==ex[table],"Target budgets or missed designs")
    check(held["trajectory_count"]==1120 and held["seeds"]==list(SEEDS)
         and len(held["records"])==16 and set(held["records"])==set(source["fronts"]["external"])
         and len(source["proof"])==held["closed"]==160 and len(held["stops"])==2,
         "External search coverage")
    for stop in held["stops"].values():
        check(4000<stop["nfe"]<16000 and stop["stall"]==96 and stop["final_cpu_ns"]==stop["raw_point_cpu_ns"]
              and stop["final_cpu_ns"]>stop["cpu_s"]*1e9>0,"Recorded stopping boundary")
        near(stop["carried_auc"],stop["terminal_auc"],"Stopping sensitivity")
        near(stop["hv"],stop["terminal_hv"],"Recovered HV")
    drop=defaultdict(list)
    for c,case in held["records"].items():
        rows=source["fronts"]["external"][c]
        scale=case["scale"]
        def pooled(keep):
            union=sorted((k,y) for a in keep for pair in rows[a] for k,y in pair[1])
            result=[]
            for k,y in union:
                if not result or y<result[-1][1]:
                    result.append([k,y])
            return result
        def distance(points,ref):
            return mean(min(math.hypot(max(y-v,0)/scale,max(k-j,0)/24)
                for k,y in points) for j,v in ref)
        ref=pooled(METHODS)
        check(ref==[r[:2] for r in case["reference"]],"Different pooled reference")
        for a in METHODS:
            block=case["scores"][a]
            check(len(block)==10,"Incomplete pairing")
            for fronts,scores in zip(rows[a],block,strict=True):
                for points,(hv,auc,igd) in zip(fronts,scores,strict=True):
                    area=math.fsum((last/24-k/24)*(1.1-y/scale)
                          for (k,y),last in zip(points,[x[0] for x in points[1:]]+[1.1*24],strict=True))
                    near(hv,area,"Transferred HV")
                    check(0<auc<=hv+TOL,"Unattainable average HV")
                    near(igd,distance(points,ref),"Pooled IGD+")
            if a=="full":
                continue
            independent=pooled([b for b in METHODS if b not in ("full",a)])
            for j,n in enumerate((4000,16000)):
                changes=mean(distance(p[j],independent)-distance(q[j],independent)
                   for p,q in zip(rows[a],rows["full"],strict=True))
                near(changes,case["exclude_pair_igd"][a][j],"Omitted-pair distance")
                drop[n,a].append(changes)
                for m,key in enumerate(METRICS):
                    effect=get_test(f["execution"],a,key,n)
                    check_delta(effect,c,[(x[j][m]-y[j][m])*(-1 if m==2 else 1)
                           for x,y in zip(case["scores"]["full"],block,strict=True)])
            other,=[x for x in held["cross"] if x["baseline"]==a]
            near(other["case_effects"][c],mean(x[0][0]-y[1][0] for x,y in zip(
                case["scores"]["full"],block,strict=True)),"External cross-budget comparison")
    for effect in f["execution"]+held["cross"]:
        vals=effect["case_effects"]
        groups={c:("sarek" if c.split("-")[1] in ("somatic","germline") else c.split("-")[1]) for c in vals}
        check(Counter(groups.values())=={"sarek":9,"star":6,"rasflow":1},"Source population changed")
        near(mean(vals.values()),effect["mean"],"Paired effects")
        check(signs(vals.values())==[effect[k] for k in ("wins","ties","losses")],"Execution signs")
        for name in set(groups.values()):
            near(mean(y for c,y in vals.items() if groups[c]==name),
                 effect["family_means"][name],"External within-family averaging")
            near(mean(y for c,y in vals.items() if groups[c]!=name),
                 effect["leave_one_family_out"][name],"External leave-one-family-out")
        near(mean(effect["family_means"].values()),effect["family_balanced"],"External equal-family means")
    for (n,a),z in drop.items():
        near(mean(z),held["drop_two"][str(n)][a],"Alternative empirical reference")
    for j,n in enumerate((4000,16000)):
        for a in METHODS:
            for i,m in enumerate(METRICS):
                near(mean(t[j][i] for c in held["records"].values() for t in c["scores"][a]),
                     held["means"][str(n)][a][m],"External aggregate")
    near(held["cpu_usec"],sum(x["cpu_usec"] for x in held["paid"].values()),"External charges")
    check(all(x["runs"]==160 for x in held["paid"].values()),"Whole-run accounting")
    for c,traces in source["structure"].items():
        check(len(traces)==20 and list(map(mean,zip(*traces,strict=True)))==ex["ring"][c],
              "Increasing-cap baseline")


def _audit_material(data):
    ex,f=data["extra"],data["families"]
    power,rank=ex["power"],ex["rank"]
    check(ex["bridge"]==response_robustness(power) and len(power["records"])==16 and
          set(power["records"])==set(rank["records"])==set(data["work"]["records"]),"Response provenance")
    bands={"seven":(7,lambda k:k.startswith("norton-")),
           "kelvin":(4,lambda k:k.startswith("norton-kelvin-")),
           "power":(3,lambda k:k.startswith("n3.53-"))}
    for c,r in power["records"].items():
        sample=rank["records"][c]
        check(all(r["choices"][a]==data["work"]["records"][c]["methods"][a]["candidate"] for a in RULES),
              "Original nominee changed")
        for n,values in r["responses"].items():
            for a,obs in values.items():
                num,den=[r["raw"][s] for s in (r["choices"][a],r["control"])]
                pairs=[(num["n"+n+"-Q"+q],den["n"+n+"-Q"+q]) for q in ("0","50","90")]
                ratios=[[x[0]/y[1],x[1]/y[0]] for x,y in pairs]
                check(obs["ratios"]==ratios and all(max(x[2],y[2])<=.005 for x,y in pairs),
                      "Nonlinear response or refinement")
                upper=max(y for _,y in ratios)
                near(upper,obs["upper"],"Nonlinear envelope")
                allowed=obs["thermal_strain"] and upper<1
                check(obs["passed"]==allowed and obs["decision"]==(upper if allowed else 1.),"Power-law decision")
                if n!="1" and a!="weighted":
                    near(obs["decision"]-values["weighted"]["decision"],
                         get_test(f["nonlinear"],a,"n"+n)["case_effects"][c],"Exponent comparison")
        check(len(set(sample["samples"]))==50,"Independent ranking draw")
        for label,(count,valid) in bands.items():
            group=sample["checks"][label]
            y=group["values"]
            check(len(y)==50 and min(y)>0 and not group["unresolved"],"Missing sample responses")
            for rule,x in sample["inputs"].items():
                record=group["by_rule"][rule]
                def selected(values):
                    return sorted(range(50),key=lambda i:(values[i],sample["samples"][i]))[:5]
                i,j=selected(x),selected(y)
                check(len(x)==50 and i[0]==record["index"] and j[0]==record["best_index"]
                      and len(set(i)&set(j))==record["hits"],"Ranking or recall")
                near(_spearman(x,y),record["rho"],"Sample rank correlation")
                near(y[i[0]]-min(y),record["regret"],"Sample regret")
                item=sample["methods"][rule]
                numerator=sample["raw"][item["candidate"]]
                denominator=sample["raw"][sample["control"]]
                rates=[k for k in denominator if valid(k)]
                check(len(rates)==count,"Wrong number of response channels")
                upper=max(numerator[k][1]/denominator[k][0] for k in rates)
                near(upper,item[label]["upper"],"Out-of-screen upper ratio")
                z=item["physical"]
                passed=upper<1 and z["six_gain_ue"]>0 and min(z["six_absolute_K"],z["six_paired_K"])>=0
                check(item[label]["passed"]==passed and item[label]["decision"]==(upper if passed else 1.),
                      "Incorrect material fallback")
            if label=="seven":
                for rule in ("Q50","Q90"):
                    near(sample["methods"][rule][label]["decision"]-sample["methods"]["weighted"][label]["decision"],
                         get_test(f["single-rate"],rule,label)["case_effects"][c],"Single rate contrast")
    for n,block in power["summary"].items():
        for arm,row in block.items():
            measured=[rec["responses"][n][arm] for rec in power["records"].values()]
            near(mean(x["decision"] for x in measured),row["mean_ratio"],"Mean work decision")
            check(sum(x["passed"] for x in measured)==row["accepted"],"Work count")
    for label,metrics in rank["rank"].items():
        for arm,row in metrics.items():
            obs=[rec["checks"][label]["by_rule"][arm] for rec in rank["records"].values()]
            near(mean(x["rho"] for x in obs),row["rho"],"Mean correlation")
            near(mean(x["regret"] for x in obs),row["regret"],"Mean regret")
            check(sum(x["hits"] for x in obs)==row["hits"],"Total recall")
            check(rank["summary"][label][arm]["accepted"]==sum(
                v["methods"][arm][label]["passed"] for v in rank["records"].values()),"Total decisions")


def _audit_bounds(data):
    ex=data["extra"]
    cuts=ex["cuts"]
    ring=cuts["calibration"]
    sizes=[4*math.comb(12,k) for k in range(0,9,2)]
    check([r["evaluated"] for r in ring["rows"]]==sizes and sum(sizes)==ring["evaluated"] and
          all(r["switches"]==ring_count(r["candidate"])==k for r,k in zip(ring["rows"],range(0,9,2),strict=True)),
          "Twelve-window calibration population")
    lo=[min(t["strain_ue"] for t in ring["rows"][:j+1]) for j in range(5)]
    near(min(lo),ring["minimum_ue"],"Calibration minimum")
    near(sum((1.1-b/lo[0])*(.25 if i<4 else .1) for i,b in enumerate(lo)),ring["hv"],"Calibration area")
    check(len(cuts["records"])==12 and cuts["sizes"]==[1,4,16,64,256] and cuts["pending"]==0,
          "Layer proof coverage")
    check(cuts["cpu_usec"]==sum(r["charged"] for r in cuts["records"].values()) and
          all(r["charged"]>0 for r in cuts["records"].values()),"Cut-study cost")
    for c,r in cuts["records"].items():
        raw=list(r["raw"]["layouts"].values())
        check(sum(m["four"][1] for m in raw)==r["visits"] and sum(m["four"][0] for m in raw)==r["four"],
              "Separate the four-transfer domain from targeted replays")
        check(len(raw)==2 and all(m["four"][0]==2*math.comb(r["n"],4) and m["four"][2]==0
              and m["four"][3]==m["four"][4] for m in raw),"Unresolved four-transfer price")
        lower=[]
        for i,bounds in enumerate(zip(*(v["lower"] for v in raw),strict=True)):
            lo=min(bounds) if i!=2 else min(z["four"][3] for z in raw)
            lower.append(min([lo]+lower))
            near(lower[-1],r["certified"][i],"Capped layer lower bound")
            near(max(0.,r["incumbent"][i]-lower[-1]),r["gap_ue"][i],"Unclosed gap")
        layers=[v for q in raw for v in q["layers"].values()]
        check(128*len(layers)==r["panel_checks"],"Disjoint diagnostics")
        for i,vals in enumerate(r["curve"]):
            for j,unit in enumerate((1,20,128)):
                near(mean(row[i][j]/unit for row in layers),vals[j],"Holdout statistic")
        for key,grid in (("certified","bound_hv"),("incumbent","budget_curve_hv")):
            heights=[1.1-u/r["certified"][0] for u in r[key]]
            near(mean(heights[:-1])+.1*heights[-1],r[grid],"Layer envelope")
    for i,vals in enumerate(cuts["curve"]):
        for j in range(3):
            near(mean(z["curve"][i][j] for z in cuts["records"].values()),vals[j],"Case-averaged curve")
    for key in ("panel_checks","visits","two","four","pending"):
        check(sum(z[key] for z in cuts["records"].values())==cuts[key],"Bound denominator")
    sample=ex["sample"]
    check(set(sample["records"])==set(RANDOM_LOAD_W) and sample["n"]==80
          and sample["cpu_usec"]==sum(t["charged"] for r in sample["records"].values() for t in r["points"].values()),
          "Random solid sample identity or billing")
    for c,r in sample["records"].items():
        points=list(r["points"].values())
        check(len(points)==40 and r["control"] not in r["points"] and
              all(k.startswith("interior:") and len(k.split(":")[1])==int(c.split("-")[-1])
                  and ring_count(k)==24 for k in r["points"]),"Solid cohort")
        # 0.16 s nominal frame, fourfold period, 0.328 J before handoff pulses.
        energy=4*.328*RANDOM_LOAD_W[c]/3.5+24*30e-6
        for point in points:
            near(point["energy_J"],energy,"Random panel energy")
        solid=[x["solid_ue"] for x in points]
        for score in ("free_ue","robust_ue"):
            z=[p[score] for p in points]
            group=r["strain"][score]
            order=group["order"]
            near(_spearman(z,solid),order["rho"],"Solid ranking")
            near(mean(abs(a-b) for a,b in zip(z,solid,strict=True)),group["mean_abs_ue"],"Solid absolute error")
            pair=[(x-y)*(u-v) for i,(x,u) in enumerate(zip(z,solid,strict=True))
                  for y,v in zip(z[:i],solid[:i],strict=True)]
            check([sum(p>0 for p in pair),sum(p<0 for p in pair),pair.count(0)]==
                  [order[k] for k in ("agree","disagree","tied")],"Solid pairs")
            check(all(a>=r["reference"][score] and b>=r["reference"]["solid_ue"]
                      for a,b in zip(z,solid,strict=True)),"Random panel control ordering")


def _audit_transport(data):
    """Recreate the hardware choices and each physical comparison from the two replay vectors."""
    e=data["extra"]
    tr=e["transport"]
    records=tr["records"]
    panels=e["observations"]["fronts"]["external"]
    check(set(records)==set(panels) and tr["n"]==len(records)==16,"Physical execution population")
    points=[p for r in records.values() for p in r["points"]]
    check(len(points)==tr["unique"]==242 and sum(len(p["owners"]) for p in points)==tr["links"]==450,
          "Deduplicated physical archive")
    check(sum(p[profile]["fee"] for p in points for profile in ("nominal","swing"))==tr["cpu_usec"]
          and all(p[profile]["fee"]>0 for p in points for profile in ("nominal","swing")),"Physical cost")
    tol=1.e-6
    for c,r in records.items():
        ps=r["points"]
        zero,=[p for p in ps if not p["k"]]
        check(len(set(p["tag"] for p in ps))==len(ps) and all(ring_count(p["tag"])==p["k"] for p in ps),
              "Repeated assignment or different migration count")
        for prof in ("nominal","swing"):
            response=[p[prof]["solid"] for p in ps]
            j=zero[prof]["solid"]
            span=j-min(response)
            near(j,r[prof]["constant"],"Anchor")
            near(span,r[prof]["span"],"Attainable range")
            for p in ps:
                near(p[prof]["energy"]-3e-5*p["k"],zero[prof]["energy"],"Ring energy")
            orders=r[prof]["order"] if prof=="nominal" else {**r[prof]["order"],"shift":r["shift"]}
            for name,test in orders.items():
                ref=[p["search"] if name=="search" else p["nominal"]["solid"] if name=="shift"
                     else p[prof][name] for p in ps]
                pairs=[(x-xx)*(y-yy) for i,(x,y) in enumerate(zip(ref,response))
                       for xx,yy in zip(ref[:i],response[:i])]
                check([sum(a>0 for a in pairs),sum(a<0 for a in pairs),pairs.count(0)]==
                      [test[k] for k in ("agree","disagree","tied")],"Physical rank comparisons")
                rho=_spearman(ref,response)
                if rho is None:
                    check(test["rho"] is None,"No rank contrast")
                else:
                    near(rho,test["rho"],"Physical rank correlation")
                near(response[ref.index(min(ref))]-min(response),test["regret"],"Physical regret")
            for a in METHODS:
                ids=[i for i,p in enumerate(ps) if a in p["owners"]]
                front=sorted([[ps[i]["k"],ps[i]["search"]] for i in ids])
                check(front==panels[c][a][0][0],"Front origin or input mismatch")
                obs=r[prof]["methods"][a]
                earliest=min([ps[i]["k"] for i in ids if j-response[i]>=.9*span-tol],default=None) if span>tol else None
                check(obs["first"]==earliest and obs["any90"]==(earliest is not None if span>tol else None),
                      "Within 90 percent of solid range")
                for i,K in enumerate(range(2,25,2)):
                    feasible=[m for m in ids if ps[m]["k"]<=K]
                    opt=min(feasible,key=lambda m:ps[m]["search"])
                    check(opt==obs["indices"][i],"Changed choice using physical hindsight")
                    near(j-response[opt],obs["gain"][i],"Solid improvement")
                    near(response[opt]-min(response[m] for m in feasible),obs["regret"][i],"Solid missed gain")
                check(obs["at24"]==(j-response[opt]>=.9*span-tol if span>tol else None),"Attainment at full cap")
        z=zero["swing"]
        for a in METHODS:
            options=[]
            for i,p in enumerate(ps):
                y=p["swing"]
                if a in p["owners"] and p["k"] and z["robust"]-y["robust"]>tol and y["Tred"]<=z["Tred"]+.5:
                    v=max(x/b for x,b in zip(y["midpoint"],z["midpoint"],strict=True))
                    options.append((v,p["tag"],i))
            obs=r["work"][a]
            if not options:
                check(obs=={"index":None},"Ineligible switch")
                continue
            score,_,i=min(options)
            check(obs["index"]==i,"Different midpoint nomination")
            near(score,obs["proxy"],"Screening criterion")
            y=ps[i]["swing"]
            gain=z["solid"]-y["solid"]
            margin=z["peak"]+.5-y["peak"]
            near(gain,obs["gain"],"Switch improvement")
            near(margin,obs["margin"],"Switch margin")
            for label,nl,n in (("seven",False,7),("power",True,3)):
                pairs=[(x,z["responses"][k]) for k,x in y["responses"].items() if k.startswith("n3.53-")==nl]
                check(len(pairs)==n and all(0<x[0]<=x[1] for pair in pairs for x in pair),"Invalid work interval")
                valid=max(x[2] for pair in pairs for x in pair)<=.005
                upper=max(x[1]/b[0] for x,b in pairs)
                take=valid and upper<1 and gain>tol and margin>=0
                check(obs[label]["accepted"]==take and obs[label]["refined"]==valid,"Rejected physics")
                near(upper,obs[label]["upper"],"Worst-case switch")
                near(upper if take else 1.,obs[label]["decision"],"Retain anchor")
    for profile,summary in tr["summary"].items():
        check(sum(r[profile]["span"]>tol for r in records.values())==summary["active"],"Active physical traces")
        for name,cnt in summary["order"].items():
            rows=[r["shift"] if name=="shift" else r[profile]["order"][name] for r in records.values()]
            ranks=[r["rho"] for r in rows if r["rho"] is not None]
            near(mean(ranks),cnt["rho"],"Mean transient rank")
            check(len(ranks)==cnt["n"] and all(sum(t[k] for t in rows)==cnt[k] for k in ("agree","disagree","tied")),
                  "Volume concordance totals")
        for a,obs in summary["methods"].items():
            rows=[r[profile]["methods"] for r in records.values()]
            for k in ("any90","at24"):
                check(sum(row[a][k] is True for row in rows)==obs[k],"Physical targets")
            for cap,index in (("12",5),("24",11),("even",None)):
                def sample(arm,k):
                    return [mean(x[arm][k]) if index is None else x[arm][k][index] for x in rows]
                gain=sample(a,"gain")
                net=[x-y for x,y in zip(sample("full","gain"),gain)]
                near(mean(gain),obs[cap]["gain"],"Capped gains")
                near(mean(net),obs[cap]["vs_full"],"Capped effects")
                near(mean(sample(a,"regret")),obs[cap]["regret"],"Capped regret")
                for k,series in (("direction",gain),("full_wtl",net)):
                    check([sum(x>tol for x in series),sum(abs(x)<=tol for x in series),
                           sum(x< -tol for x in series)]==obs[cap][k],"Capped ordinal comparison")
    for a,obs in tr["work"].items():
        nominees=[x["work"][a] for x in records.values() if x["work"][a]["index"] is not None]
        check(len(nominees)==obs["nominated"],"Nominee count")
        for label in ("seven","power"):
            passed=[x for x in nominees if x[label]["accepted"]]
            check(len(passed)==obs[label]["accept"] and
                  sum(not x[label]["refined"] for x in nominees)==obs[label]["unresolved"],"Unresolved ratios")
            near(sum(x["gain"] for x in passed)/len(records),obs[label]["gain"],"Realized strain reduction")
            near(1+sum(x[label]["upper"]-1 for x in passed)/len(records),obs[label]["mean"],"Realized work ratio")


def _audit_probes(data):
    """Recompute the fixed-design perturbations independently of the experiment reducer."""
    extra=data["extra"]
    probes=extra["probes"]
    rows=probes["records"]
    profiles={"nominal","fill51","fill85","inset42","inset66","free","partial","alternating0",
              "alternating1","pulse10","pulse100"}
    levels={"nominal","E75","E125","rate75","rate125","J75","J125","tau75","tau125","Q30","Q120"}
    check(set(rows)==set(extra["transport"]["records"]) and len(rows)==16 and probes["cpu_usec"]>0 and
          set(probes["geometry"])==profiles and set(probes["work"])==levels,"Perturbation panel")
    for c,r in rows.items():
        f=extra["transport"]["records"][c]
        p=f["points"]
        anchor,=[i for i,d in enumerate(p) if d["k"]==0]
        primary=r["profiles"]["nominal"]
        check(set(r["profiles"])==set(r["geometry"])==profiles and
              all(abs(z-d["search"])<=1e-6 for z,d in zip(primary,p,strict=True)),"Perturbation reference")
        for label,u in r["profiles"].items():
            line=r["geometry"][label]
            val=_spearman(primary,u)
            if val is None:
                check(line["rho"] is None,"Singleton")
            else:
                near(val,line["rho"],"Perturbed ranks")
            check(len(u)==len(p) and min(u)>0,"Perturbed points")
            for arm,m in f["nominal"]["methods"].items():
                picks=[u[j] for j in m["indices"]]
                near(u[anchor]-mean(picks),line["gains"][arm],"Fixed-design gain")
                if arm=="full":
                    best=[min(v for v,d in zip(u,p) if arm in d["owners"] and d["k"]<=cap)
                          for cap in range(2,25,2)]
                    near(mean(picks)-mean(best),line["regret"],"Value of reselection")
        check(set(r["levels"])==levels and set(r["intervals"])=={"origin","choice"},"Material probes")
        sample=extra["rank"]["records"][c]
        for role,d in r["intervals"].items():
            tag=sample["control"] if role=="origin" else sample["methods"]["weighted"]["candidate"]
            keys=set(d["nominal"])
            check(len(keys)==7 and set(d)==levels and all(sample["raw"][tag][k][:2]==iv[:2]
                  for k,iv in d["nominal"].items()),"Reused seven conditions")
            for level,ivs in d.items():
                check(set(ivs)<=keys and all(0<a<=b and h>=0 for a,b,h in ivs.values()),"Work intervals")
        for label,level in r["levels"].items():
            a,b=(d["nominal"]|d[label] for d in (r["intervals"]["choice"],r["intervals"]["origin"]))
            ratio=max(a[k][1]/b[k][0] for k in a)
            ok=max(max(a[k][2],b[k][2]) for k in a)<=.005
            near(ratio,level["upper"],"Conservative work ratio")
            check(ok==level["refined"] and level["passed"]==(ok and ratio<1),"Perturbed acceptance")
    for label,obs in probes["geometry"].items():
        z=[s["geometry"][label] for s in rows.values()]
        v={a:mean(q["gains"][a] for q in z) for a in z[0]["gains"]}
        for a in v:
            near(v[a],obs["mean"][a],"Profile mean")
        near(v["full"]-max(t for a,t in v.items() if a!="full"),obs["delta"],"Profile contrast")
        near(mean(t["rho"] for t in z if t["rho"] is not None),obs["rho"],"Profile correlation")
        near(mean(t["regret"] for t in z),obs["regret"],"Profile regret")
        check(sum(t["gains"]["full"]< -1.e-6 for t in z)==obs["losses"],"Profile negative count")
    for label,obs in probes["work"].items():
        z=[s["levels"][label] for s in rows.values()]
        near(mean(q["upper"] if q["passed"] else 1 for q in z),obs["mean"],"Retained control")
        check(obs["passed"]==sum(q["passed"] for q in z) and obs["unresolved"]==sum(not q["refined"] for q in z)
              and set(obs["flips"])=={c for c,r in rows.items() if r["levels"][label]["passed"]!=
                                      r["levels"]["nominal"]["passed"]},"Changed decisions")


def _small_caps(x,held):
    """Compare each attained upper envelope with the exact OPTIMUM UNDER A CAP, including constants."""
    out={}
    for group,n in (("main",20),("external",10)):
        for a in METHODS:
            for b in (0,1):
                gaps={k:[] for k in (2,4)}
                for c,arms in x["observations"]["fronts"][group].items():
                    L=held[c]["L"] if group=="external" else x["cuts"]["records"][c]["certified"]
                    for pair in arms[a]:
                        for k in gaps:
                            g=min(y for i,y in pair[b] if i<=k)-L[k//2]
                            check(g>=-1.e-6,"Certified cap above feasible score")
                            gaps[k].append(max(0.,g))
                for k,vals in gaps.items():
                    check(len(vals)==n*(16 if group=="external" else 12),"Missing low-count schedules")
                    out[group,a,b,k]=(sum(v<=1.e-6 for v in vals),mean(vals),max(vals))
    return out


def _interval_endpoints(x,study,valid):
    """Interval-censored first hit. No interpolation within a CPU interval."""
    out={}
    for a in METHODS:
        band=[]
        for c,r in valid.items():
            for seq,ticks in zip(x["observations"]["fronts"]["external"][c][a],study["clock"][c][a],strict=True):
                first,second=[_both_ends(s,r["T"]) is not None for s in seq]
                check(not first or second,"Nonmonotone attainment")
                l,h=[v*1.e-9 for v in ticks]
                band.append((0. if first else l if second else math.inf,l if first else h if second else math.inf))
        check(len(band)==140,"Different target set")
        out[a]=band
    return out


def _clocks_at_limits(x,study,valid):
    out={}
    for a,band in _interval_endpoints(x,study,valid).items():
        out[a]={t:(sum(right<=t for _,right in band),sum(left<t for left,_ in band))
                for t in (10,30,60,120,240,480,960)}
    return out


@lru_cache(maxsize=12)
def _replay_intervals(deltas):
    """Deterministic descriptive percentile interval. Resample executions, keep paired caps together."""
    import random
    rng=random.Random(20261214)
    size=len(deltas)
    draws=sorted(math.fsum(rng.choices(deltas,k=size))/size for _ in range(10000))
    return [mean(deltas),draws[249],draws[9749]]


def _physical_followup(e):
    x=e["extra"]
    records=x["transport"]["records"]
    changes=archive_choices(x)
    paired={}
    for a in ("low","local_ok","end"):
        w=sum(r["passed"] and not r[a] for r in changes.values())
        l=sum(not r["passed"] and r[a] for r in changes.values())
        paired[a]=(w,l,_paired_count(w,l))
    shared=[r for r in changes.values() if r["passed"] and r["end"]]
    bundle=dict(tests=paired,saved=mean(r["last"]-r["new"] for r in shared))
    for name in ("nominal","swing"):
        # Only one constant per trace is common to all methods. Work in the simultaneous time grid.
        trials=physical_targets(x,records)[name]
        all_diff=[]
        low_diff=[]
        wrong=0
        for c,m in records.items():
            for p in m["points"]:
                diff=p[name]["solid"]-p[name]["robust"]
                all_diff.append(diff)
                if p["k"]<=4:
                    low_diff.append(diff)
            if c in trials:
                s=next(p for p in m["points"] if p["k"]==0)
                target=s[name]["solid"]-.9*trials[c]["span"]
                wrong+=s[name]["robust"]<=target+1e-6<s[name]["solid"]
        def spread(a):
            return [len(a),min(a),median(a),max(a),mean(a)]
        sources=sorted(records)
        gains={a:[mean(records[c][name]["methods"][a]["gain"]) for c in sources] for a in METHODS}
        estimates={a:_replay_intervals(tuple(u-v for u,v in zip(gains["full"],gains[a],strict=True)))
                   for a in ("epsilon-highs",)}
        bundle[name]=dict(bias=spread(all_diff),small=spread(low_diff),wrong=wrong,average=estimates,
                          S=mean(r[name]["constant"] for r in records.values()),gain={a:mean(v) for a,v in gains.items()})
    solid=e["targeted"]["solid"]
    table={}
    for label,pair in solid["pairs"].items():
        data=pair["ratios"]
        def worst(prefix):
            matches=[v for k,v in data.items() if k.startswith(prefix)]
            check(len(matches)==(7 if prefix=="norton" else 3),"Constitutive denominator")
            return [max(col) for col in zip(*matches,strict=True)]
        table[label]=[worst(k) for k in ("norton","n2-","n3.53-")]
    for group in ("joint","strain"):
        entries=[y for k,y in table.items() if k.startswith(group+"/") and not k.endswith("nominal")]
        check(len(entries)==12,"Positive headroom conditions")
        bundle[group]=[[sum(hi<1 for lo,hi in b),sum(lo>1 for lo,hi in b),max(hi for lo,hi in b)]
                       for b in zip(*entries,strict=True)]
    bundle["table"]=table
    bundle["work"]=solid["pairs"]["strain/"+LEAD]["ratios"]["norton-kelvin-service-Q90"]
    bundle["unique"]=len({v["candidate"] for k,v in solid["pairs"].items() if k.startswith("joint/")})
    return bundle


def followup(e):
    """Independent derivation used by text, plots, and the six-file reader."""
    hh=_audit_followups(e)
    x=e["extra"]
    t=e["targeted"]
    valid={c:r for c,r in hh.items() if r["k"]}
    active=list(valid.values())
    jobs=[j for h in active for j in h["jobs"]]
    stats={}
    for a in METHODS:
        for b in (0,1):
            hits=[sum(k==r["k"] for k in r["uses"][a][b]) for r in active]
            reaches=[sum(k is not None for k in r["uses"][a][b]) for r in active]
            stats[a,b]=(sum(hits),sum(reaches),sum(k==10 for k in hits))
    def contrast(a,b,attain=False):
        def count(r,method):
            return sum(k is not None if attain else k==r["k"] for k in r["uses"][method][b])
        d=[count(r,"full")-count(r,a) for r in active]
        u=abs(sum(d))
        p=sum(abs(sum(v*z for v,z in zip(d,w,strict=True)))>=u for w in product((-1,1),repeat=len(d)))/2**len(d)
        return [sum(v>0 for v in d),sum(v==0 for v in d),sum(v<0 for v in d),p]
    def alternate(c,i):
        group=x["observations"]["fronts"]["external"][c]
        s=hh[c]["S"]
        best=min(pair[1][-1][1] for a in EXTERNAL for j,pair in enumerate(group[a]) if j!=i)
        check((s-best>1.e-6)==bool(hh[c]["k"]),"Changed cross-fit support")
        return s-.9*(s-best)
    cross={c:[alternate(c,i) for i in range(10)] for c in hh}
    cf={a:sum(_both_ends(p[0],z) is not None for c in valid for z,p in
              zip(cross[c],x["observations"]["fronts"]["external"][c][a],strict=True)) for a in METHODS}
    proof=t["proof"]["rows"]
    dd=[abs(r["dp"][i]-r["lp"][i]) for r in proof.values() for i in range(2,13)]
    tests=[p for r in proof.values() for layout in r["prices"].values() for p in layout.values()]
    rows=[len0 for len0,_ in tests]
    lent=[row[2] for _,labels in tests for row in labels]
    local=[u for r in proof.values() for u in r["near"].values()]
    price=dict(delta=max(dd),n=len(dd),banks=(min(rows),median(rows),max(rows)),final=(min(lent),median(lent),max(lent)),
               candidate=sum(p[0] for r in proof.values() for p in r["proof"]),
               evaluations=sum(p[1] for r in proof.values() for p in r["proof"]),
               dp=sum(row[3] for _,labels in tests for row in labels)*1.e-9,
               recalled=sum(p[0] for p in local),tested=len(local),better=sum(p[2] for p in local),choices=sum(p[3] for p in local))
    by_count=Counter(r["k"] for r in active)
    old=budget_partition(x)
    dev=[100*mean(u["full/4000"][i] if i<len(u["full/4000"]) else 0. for u in old.values()) for i in range(3,7)]
    nodes=t["nodes"]["rows"]
    clean=[c for c in valid if not any(nodes[c][b]["failures"] for b in ("500","5000"))]
    sensitivity={}
    for cap in ("48","500","5000"):
        entries=[r[cap] for r in nodes.values()]
        reach=[c for c in valid if _both_ends(nodes[c][cap]["front"],valid[c]["T"]) is not None]
        below=[c for c in valid if e["work"]["records"][c]["group"]!="star"]
        sensitivity[cap]=dict(hv=mean(a["hv"] for a in entries),area=mean(a["area"] for a in entries),
             identical=sum(r["48"]["ledger"]==r[cap]["ledger"] for r in nodes.values()),
             hits=len(reach),star=sum(c not in below for c in reach),clean=sum(c in clean for c in reach),
             failed=sum(a.get("failures",0) for a in entries),maximum=max(a.get("tree",{}).get("peak",0) for a in entries),
             **{tag:sum(a.get("tree",{}).get(tag,0) for a in entries) for tag in ("calls","over48","at_limit")})
    return dict(records=hh,stats=stats,by_count=by_count,active=len(valid),direct=sum(r["entry"]==r["k"] for r in active),
                tests={k:contrast("epsilon-highs",0,k=="reach") for k in ("minimum","reach")},
                price=price,dev=dev,low=_small_caps(x,hh),clock=_clocks_at_limits(x,t,valid),
                physical=_physical_followup(e),cf=cf,cpfirst=sum(r["uses"]["full"][0][0] is not None for r in active),
                sens=sensitivity,clean=len(clean),join={k:sum(u[k] for u in jobs) for k in ("denominator","masked","joined","full")},
                cost=sum(t[k]["cpu_usec"] for k in ("proof","bracket"))*1.e-6,
                same=sum(r["500"]["ledger"]==r["5000"]["ledger"] for r in nodes.values()))


def _cumulative(values):
    return [min(values[:i+1]) for i in range(len(values))]


def _both_ends(archive,limit):
    return next((k for k,y in archive if y<=limit+1.e-6),None)


def _paired_count(n01,n10):
    """Exact conditional two-sided paired test. Each discordant execution gets one sign."""
    n=n01+n10
    return min(1.,sum(math.comb(n,j) for j in range(min(n01,n10)+1))*2.**(1-n))


def _verify_target(t,c,rows,observations):
    """Join costs, two layouts and every first label to the frozen first-attainment decision."""
    z=t["proof"]["rows"][c]
    tol=1.e-6
    check(z["cpu_usec"]>0 and all(len(z[k])==13 for k in ("lower","upper","dp","lp")) and
          set(z["prices"])=={"interior","edge"} and len(z["proof"])==2 and
          all(p[0]==2*math.comb(48,4) and 0<p[1]<=4096 and p[2]==0 and p[3]==p[4] for p in z["proof"]),
          "Held-out four-transfer proof")
    near(min(p[3] for p in z["proof"]),z["lower"][2],"Four-transfer optimum")
    for j in range(2,13):
        level=str(2*j)
        bills=[]
        for group in z["prices"].values():
            initial,labels=group[level]
            check(0<initial<=256 and len(labels)==2 and
                  all(initial<=size<=initial+66 and ns>=0 and a>0 and b>0 for a,b,size,ns in labels),
                  "Two first labels and common LP rows required")
            bills.extend(labels)
        for column,name in enumerate(("lp","dp")):
            near(min(q[column] for q in bills),z[name][j],"Two-layout price")
        if j>2:
            near(z["lower"][j],z["dp"][j],"Unrounded LP in the proof")
    seen={str(k) for k,_ in observations["full"][0][0] if k} or {"2"}
    check(set(z["near"])==seen and all(0<=v<=20 and 0<=s<=1+1e-8 and 0<=b<=n==128
                                       for v,s,b,n in z["near"].values()),"Local recall positions")
    L=_cumulative(z["lower"])
    for j,u in enumerate(z["upper"]):
        near(min(v for _,front in observations["full"] for k,v in front if k<=2*j),u,"Held-out capped upper")
        check(L[j]<=u+tol,"Crossed price interval")
    S=rows["zero"]
    near(L[0],S,"Held-out constant anchor")
    best=min(front[-1][1] for arm in observations.values() for _,front in arm)
    near(rows["best"],best,"Held-out target source")
    target=S-.9*(S-best)
    uses=defaultdict(list)
    for a in METHODS:
        for b,n in enumerate((4000,16000)):
            uses[a].append([_both_ends(pair[b],target) for pair in observations[a]])
            check(len(uses[a][b])==10 and all(y>=L[k//2]-tol for pair in observations[a] for k,y in pair[b]),
                  "Observed frontier below certified lower bound")
            if S-best>tol:
                check(uses[a][b]==rows["targets"]["90"]["counts"][a+"/"+str(n)],"Frozen target reached at different count")
    first=min(k for runs in uses.values() for row in runs for k in row if k is not None)
    entry=next((2*j for j,price in enumerate(L) if price<=target+tol),None)
    check(entry is not None and entry<=first and (first==0)==(S-best<=tol),"Invalid threshold interval")
    jobs=[]
    if entry<first:
        extra=t["bracket"]["rows"][c]
        near(target,extra["target"],"Split enumeration at a different threshold")
        check(extra["upper"]==first and entry==6 and first<=12,"Incomplete threshold bracket")
        jobs=list(extra["jobs"].values())
        labels=[]
        for job in jobs:
            n=math.comb(48,job["k"])*len(job["labels"])
            labels.extend((job["k"],job["layout"],b) for b in job["labels"])
            check(job["cpu_usec"]>0 and job["denominator"]==n==job["excluded"] and job["remaining"]==0
                  and job["status"]=="excluded" and job["candidate"] is job["score"] is None
                  and 0<=job["full"]<=job["joined"]<=job["masked"]<=n and job["cuts"]>=1
                  and 0<=job["check_error"]<=2.e-6 and job["checked"]>0 and
                  (job["worst_margin"]>1.e-7 if job["full"] else job["worst_margin"] is None),
                  "Unresolved switch partition")
        check(sorted(labels)==sorted(product(range(entry,first,2),("edge","interior"),(0,1))),
              "Missing or repeated layout, final label or transfer layer")
    return dict(S=S,T=target,L=L,U=z["upper"],entry=entry,k=first,uses=uses,jobs=jobs)


def _audit_followups(e):
    x=e["extra"]
    t=e["targeted"]
    fronts=x["observations"]["fronts"]["external"]
    proof=t["proof"]["rows"]
    check(set(fronts)==set(proof)==set(t["clock"])==set(t["nodes"]["rows"]) and len(proof)==16,
          "Held-out panel changed")
    hh={}
    for c,panel in fronts.items():
        hh[c]=_verify_target(t,c,x["design"]["external"]["cases"][c],panel)
        for a in METHODS:
            bill=t["clock"][c][a]
            check(len(bill)==10 and all(0<i<=j for i,j in bill),"Missing CPU checkpoints")
        rows=t["nodes"]["rows"][c]
        check(set(rows)=={"48","500","5000"} and rows["48"]["front"]==panel["epsilon-highs"][0][0]
              and rows["48"]["cpu_ns"]==t["clock"][c]["epsilon-highs"][0][0],"Missing paired solver reference")
        for nodes,r in rows.items():
            check(r["nfe"]==4000 and r["cpu_ns"]>0 and len(r["ledger"])==64 and 0<r["area"]<=r["hv"]+1.e-10,
                  "Different node experiment")
            if nodes!="48":
                tree=r["tree"]
                check(tree["limit"]==int(nodes) and 0<=tree["at_limit"]<=tree["over48"]<=tree["calls"]
                      and r["cpu_usec"]>0 and tree["nodes"]>=tree["peak"]>=0 and
                      (r["first_error"] is not None)==(r["failures"]>0),"Missing tree costs or inner failure")
    check(set(t["bracket"]["rows"])=={c for c,r in hh.items() if r["jobs"]},"Extra terminal check")
    s=t["solid"]
    pairs=s["pairs"]
    check(len(s["records"])==28 and set(s["records"])=={p[role] for p in pairs.values()
            for role in ("control","candidate")} and set(pairs)==
            {a+"/"+label for a,key in (("strain","physical_pairs"),("joint","joint")) for label in e["inputs"][key]},
            "Matched work panel changed")
    for label,p in pairs.items():
        group,name=label.split("/",1)
        match=e["inputs"]["physical_pairs"][name]
        q=match if group=="strain" else e["inputs"]["joint"][name]
        unit=[s["records"][p[key]] for key in ("control","candidate")]
        ref,pick=unit
        check([u["candidate"] for u in unit]==[q["control"],q.get("candidate",q.get("schedule"))]
              and len(p["ratios"])==13 and set(p["ratios"])==set(pick["work"])==set(ref["work"]),
              "Different schedule or constitutive law")
        if group=="strain":
            grid=match["grids"]["time-fine"]
            check(all(abs(solid["peak"]-grid[key])<1.e-6 and abs(solid["strain"]-max(grid[field]))<1.e-6
                      for solid,key,field in ((ref,"control_peak_K","control_ue"),(pick,"peak_K","policy_ue"))),
                  "Different solid field")
        else:
            check(abs(ref["strain"]-pick["strain"]-q["tradeoff"]["solid_gain_time_fine_ue"])<1.e-6,
                  "Different joint response")
        for law,(lo,hi) in p["ratios"].items():
            num,den=pick["work"][law],ref["work"][law]
            check(0<lo<=hi and all(0<v[0]<=v[1] and v[2]>=0 for v in (num,den)),"Invalid integration interval")
            near(num[0]/den[1],lo,"Lower work endpoint")
            near(num[1]/den[0],hi,"Upper work endpoint")
    bills=dict(proof=proof.values(),bracket=[j for r in hh.values() for j in r["jobs"]],
               nodes=[r[a] for r in t["nodes"]["rows"].values() for a in ("500","5000")],solid=s["records"].values())
    check(all(len(bills[k])==n and sum(r["cpu_usec"] for r in bills[k])==t[k]["cpu_usec"]
              for k,n in (("proof",16),("bracket",20),("nodes",32),("solid",28))),"Follow-up settlement")
    return hh


def audit(data,*,assessment=None):
    check_joint_population(data)
    f=data["families"]
    check(digest(encode(data["revision66"]))==REVISION_LOCK,"Spatial or search observations changed")
    checked=_audit_revision66(data["revision66"],data["design65"])
    if assessment is not None:
        assessment.update(checked)
    check(digest(encode(data["design65"]))==DESIGN_LOCK,"Changed precision observations")
    _audit_design65(data["design65"])
    _audit_sites(data)
    _volume_readback(data["extra"],data["checks"]["volume"])
    _peak_results(data["extra"],data["checks"]["temperature"])
    _resolution_readback(data)
    _installed_intervals(data)
    check(set(f)==set(FORMAL_SIZES),"Incomplete test families")
    for k,n in FORMAL_SIZES.items():
        count = 16 if k in ("unseen","execution","nonlinear","single-rate") else 10 if k.startswith("pair-stress") else 12
        audit_family(f[k],n,count,two_sided=(k=="single-rate"))
    main,q=data["fixed"],data["fixed"]["q"]
    for key in ("means","paid"):
        q[key]={int(k):v for k,v in q[key].items()}
    check(q["matched"] and not q["mismatches"] and q["seeds"]==list(range(7101,7121)) and
          set(q["cases"])==set(main["cases"]) and len(q["cases"])==12 and q["positions"]==1680,
          "Budget coverage")
    for b,n in enumerate((4000,16000)):
        for arm in METHODS:
            meter=main["meter"][str(n)][arm]
            check(meter["runs"]==240 and all(v>0 for v in meter.values()) and
                  sum(meter[k] for k in ("prepare_ns","search_ns","verify_ns"))<=1000*meter["paid_us"],
                  "Stage timing exceeds measured billing")
            near(q["paid"][n][arm]["cpu_s"],meter["paid_us"]*1e-6,"Direct settlement count")
            block=[r[arm][b] for r in main["cases"].values()]
            for j,m in enumerate(METRICS):
                near(mean(z[j] for z in block),q["means"][n][m][arm],m)
                if arm!="full":
                    contrast=get_test(f["two-budget"],arm,m,n)
                    for c,row in main["cases"].items():
                        diff=row["full"][b][j]-row[arm][b][j]
                        near(-diff if j==2 else diff,contrast["case_effects"][c],"Case gain")
            near(q["means"][n]["final_hv"][arm],main["curve"][arm][n//500-1],"Trajectory")
            check(q["paid"][n][arm]["settlements"]==240 and q["paid"][n][arm]["cpu_s"]>0,"Charges")
    for arm in EXTERNAL:
        pair=q["descriptive_4k_vs_16k"][arm]
        xd=[row["full"][0][0]-row[arm][1][0] for row in main["cases"].values()]
        near(mean(xd),pair["mean"],"Cross-budget mean")
        check(signs(xd)==[pair[k] for k in ("wins","ties","losses")],"Cross-budget signs")
    for k,(n,delta) in main["closure_groups"].items():
        check(n>0 and math.isfinite(delta) and k in ("off","neither","both"),"Closure stratification")
    near(sum(n*x for n,x in main["closure_groups"].values())/120,
         -get_test(f["price-ablation"],"proof","method_cpu_ns")["mean"]/1e9,"Overall proof cost")
    p=data["solid"]
    raw=data["inputs"]
    check(len(raw["boundaries"])==len(raw["slopes"])==25,"Missing restraint response")
    check(raw["material"]["wluf"][-1]==29.2,"Underfill expansion")
    vertices=[raw["slopes"][raw["boundaries"].index(k)] for k in ([0,0],[1,-.25],[1,1])]
    for (r,z),slope in zip(raw["boundaries"],raw["slopes"],strict=True):
        weights=1-r,r*(1-z)/1.25,r*(z+.25)/1.25
        for column,ref in zip(zip(*vertices,strict=True),slope,strict=True):
            near(sum(x*y for x,y in zip(column,weights)),ref,"Projected mechanical response")
    prior=raw["selected_before"]
    check(len(prior)==12 and len({(k.split("/")[0],x) for k,x in prior.items()})==p["old_distinct"],
          "Distinct solid choices")
    for label,item in raw["physical_pairs"].items():
        case,stage=label.split("/")
        if stage!="nominal":
            check(item["candidate"]!=prior[case+"/"+str(item["margin_K"])],"Changed solid controls")
        grids=[item["grids"][k] for k in GRIDS]
        gains=[max(t["control_ue"])-max(t["policy_ue"]) for t in grids]
        peak=[t["peak_K"] for t in grids]
        drift=sum(abs(r-l) for r,l in zip(peak[1:],peak))
        a=item["cap_K"]-peak[-1]
        b=grids[-1]["control_peak_K"]+item["margin_K"]-peak[-1]-drift
        for x,y in zip((*gains,a,a-drift,b),p["physical"][label][:6],strict=True):
            near(x,y,"Solid calculation from eight corners")
        check(min(gains)>0 and a>=drift,"Solid mesh decision")
    validate_loop(data["inputs"]["coupon"]["observation"])
    placements(data["inputs"])
    for record in data["inputs"]["joint"].values():
        obs=record["evidence"]
        check(ring_count(record["schedule"])==record["tradeoff"]["switches"],"Switch count")
        near(max(x[1] for x in obs["ratios"].values()),obs["max_ratio"],"Joint mechanism")
    for signal in data["inputs"]["signals"]:
        _,_,hi,lo,value,_,wave=signal
        check(len(wave)==640 and hi==wave.index(max(wave)) and lo==wave.index(min(wave)),"Sample extrema")
        near(max(wave)-min(wave),value,"Strain range")
    work=data["work"]
    check(len(work["records"])==16,"Work denominator")
    conditions=set(data["inputs"]["models"]["conditions"])
    check(len(conditions)==7,"Work settings")
    unique=0
    for row in work["records"].values():
        check(set(row["methods"])==set(RULES),"Incomplete set of nominations")
        replays={}
        for record in row["methods"].values():
            previous=replays.setdefault(record["candidate"],record)
            check(record==previous,"Inconsistent shared nomination")
        unique+=len(replays)
    check(unique+len(work["records"])==work["fine"],"Distinct replay count")
    for arm in RULES:
        xs = [d["methods"][arm] for d in work["records"].values()]
        r = work["summary"][arm]
        check(r["accepted"]==sum(t["passed"] for t in xs),"Acceptance counts")
        for t in xs:
            bands=t["conditions"]
            check(set(bands)==conditions and all(0<=a<=b and math.isfinite(b) for a,b in bands.values())
                  and bands[t["condition"]]==t["interval"]
                  and max(hi for _,hi in bands.values())==t["interval"][1],"Worst of seven work intervals")
            passed=t["interval"][1]<1 and response_feasible(t)
            check(t["passed"]==passed and t["decision_ratio"]==(t["interval"][1] if passed else 1),"Work decision")
        near(mean(t["decision_ratio"] for t in xs),r["mean"],"Decision ratio")
        near(mean(t["six_gain_ue"] if t["passed"] else 0. for t in xs),r["usable"],"Usable strain")
        if arm!="weighted":
            effect=get_test(f["unseen"],arm,"upper")
            for c,rec in work["records"].items():
                v=rec["methods"]
                near(v[arm]["decision_ratio"]-v["weighted"]["decision_ratio"],effect["case_effects"][c],"Common pool")
            for group,gain in r["drop"].items():
                near(mean(t for c,t in effect["case_effects"].items() if work["records"][c]["group"]!=group),
                     gain,"Leave-one-source-out mean")
    for arm in RULES[:-1]:
        s=family_gains(data,arm)
        near(sum(g*work["groups"][x] for g,x in zip(s,("Sarek","star","rasflow")))/16,
             get_test(f["unseen"],arm,"upper")["mean"],"Family composition")
        check(min(s)>0,"Per-source direction")
    _audit_external(data)
    _audit_material(data)
    _audit_bounds(data)
    _audit_transport(data)
    placement_study(data["extra"])
    _audit_probes(data)
    _audit_followups(data)
    return data


def decision_profiles(e):
    """Portable, vector appendix. Each page is a self-contained stream in the base PDF graphics subset."""
    from math import log1p
    x=e["extra"]
    t=e["targeted"]
    h=_audit_followups(e)
    ink,blue,teal,rust,gray,pale="0.08 0.16 0.25","0.13 0.35 0.62","0 0.4 0.36","0.7 0.23 0.09","0.78 0.83 0.87","0.87 0.94 0.97"
    pages=[]
    def title(name,subtitle):
        nonlocal ops
        ops=[]
        pages.append(ops)
        txt(34,32,name,16,ink,True)
        txt(34,53,subtitle,9)
        line(34,67,806,67,ink,.8)
    def txt(a,b,s,size=8,col=ink,strong=False):
        n=2 if strong else 1
        s=str(s).replace("\\","\\\\").replace("(","\\(").replace(")","\\)")
        ops.append(f"{col} rg BT /F{n} {size} Tf {a:.2f} {600-b:.2f} Td ({s}) Tj ET")
    def line(a,b,c,d,col=gray,w=.42):
        ops.append(f"{col} RG {w} w {a:.2f} {600-b:.2f} m {c:.2f} {600-d:.2f} l S")
    def shade(a,b,w,d,col=pale):
        ops.append(f"{col} rg {a:.2f} {600-d:.2f} {w:.2f} {max(0,d-b):.2f} re f")
    ops=[]
    for page in (1,2):
        cases=sorted(x["design"]["main"]["cases"]) if page==1 else sorted(h,key=lambda c:int(c.split("-")[-2]))
        title("S"+str(page)+"    |    "+("Development calendars" if page==1 else "Held-out executions"),
              "Cap in transfers per frame. Strain in microstrain. Each plot has its own scale. The target is 90% of the observed reduction.")
        for u,(name,col) in enumerate((("U    best CyclePareto result at 16K",teal),("L    lower bound through cap",blue),
                                       ("T    fixed target",rust),("Band    possible optimum",ink))):
            txt(34+196*u,83,name,8.4,col,True)
        for j,c in enumerate(cases):
            if page==1:
                name=LABELS[j]
                raw=x["cuts"]["records"][c]
                d=x["design"]["main"]["cases"][c]
                L,U,T=raw["certified"],raw["incumbent"],d["targets"]["90"]["target"]
            else:
                name=c.split("-")[-2]+"  "+{"star":"STAR","somatic":"Sarek somatic","germline":"Sarek germline","rasflow":"RASflow"}[c.split("-")[1].lower()]
                r=h[c]
                L,U,T=r["L"],r["U"],r["T"]
                name+="    k* = "+str(r["k"])
            a=35+196*(j%4)
            height=108 if page==1 else 77
            y0=115+(146 if page==1 else 113)*(j//4)
            ymax=max(U[0],T)+.05
            ymin=min(min(L),T)-.05
            fy=lambda v:y0+height*(ymax-v)/(ymax-ymin)
            count=len(L)-1
            px=lambda i:a+30+153*i/count
            txt(a,y0-10,name,8.6,ink,True)
            for v in (ymax,(ymax+ymin)/2,ymin):
                txt(a,fy(v)+2,format(v,".2f" if ymax-ymin<1 else ".1f"),7)
                line(px(0),fy(v),px(count),fy(v))
            for i,(lo,hi) in enumerate(zip(L,U,strict=True)):
                if i<count:
                    shade(px(i),fy(hi),px(i+1)-px(i),fy(lo))
                if i in (0,2,count//2,count):
                    txt(px(i)-3,y0+height+10,str(i*2),7)
            for series,col in ((L,blue),(U,teal)):
                for i,v in enumerate(series):
                    if i:
                        line(px(i),fy(series[i-1]),px(i),fy(v),col,.9)
                    if i<count:
                        line(px(i),fy(v),px(i+1),fy(v),col,1.05)
                    shade(px(i)-1,fy(v)-1,2,fy(v)+1,col)
            ops.append("[3 2] 0 d")
            line(px(0),fy(T),px(count),fy(T),rust,.7)
            ops.append("[] 0 d")
        txt(34,569,"Bounds use the two layouts and exact layers through four transfers. A cap includes every lower even count.",9)
        txt(34,584,("The feasible and lower curves coincide at a closed cap. The observed target may still have an open lower count."
              if page==1 else "k* is proved at the target. For five STAR executions, a separate rejection test closes the target without tightening the whole blue curve."),9)
    title("S3    |    Time to reach the target on held-out executions",
          "140 trials per method. Empirical cumulative fraction vs method CPU seconds on a log(1 + seconds) scale, excluding kernel preparation.")
    valid={c:d for c,d in h.items() if d["k"]}
    endpoints=_interval_endpoints(x,t,valid)
    for j,arm in enumerate(METHODS):
        a=36+389*(j%2)
        y0=96+114*(j//2)
        txt(a,y0-10,METHOD[arm].replace("ε","epsilon"),9,ink,True)
        intervals=endpoints[arm]
        coord=lambda v:a+28+325*log1p(v)/log1p(1100.)
        ordinate=lambda v:y0+72*(1-v/140)
        for p in (0,70,140):
            y=ordinate(p)
            txt(a,y+2,str(round(p/1.4))+"%",7)
            line(coord(0),y,coord(1100),y)
        for v in (0,1,3,10,30,100,300,1000):
            txt(coord(v)-4,y0+83,str(v),7)
        ticks=sorted({0.,1100.,*(tm for window in intervals for tm in window if tm<1100.)})
        prior=None
        for u,v in zip(ticks,ticks[1:]):
            possible=ordinate(sum(l<=u for l,r in intervals))
            sure=ordinate(sum(r<=u for l,r in intervals))
            shade(coord(u),possible,coord(v)-coord(u),sure)
            for k,(val,col) in enumerate(((possible,blue),(sure,teal))):
                line(coord(u),val,coord(v),val,col,1)
                if prior:
                    line(coord(u),prior[k],coord(u),val,col,1)
            prior=possible,sure
    txt(425,433,"Reading the band",11,ink,True)
    txt(425,453,"Confirmed by the checkpoint",9,teal,True)
    txt(425,468,"Possible from just after the preceding checkpoint",9,blue,True)
    txt(425,485,"After the last evaluation, an unqualified run stays a miss.",8.7)
    txt(425,499,"The 4K observation is part of the same 16K run.",8.7)
    txt(34,564,"A hit at 4K lies in (0, t4]. A new hit at 16K lies in (t4, t16]. The shaded area contains all timing curves consistent with these observations.",9)
    txt(34,581,"The upper edge uses the right-hand limit at each observation time. All curves stop at the evaluation budget. Times above 1,100 s are off scale.",9)
    obj=[b"<< /Type /Catalog /Pages 2 0 R >>",b"<< /Type /Pages /Count 3 /Kids [5 0 R 7 0 R 9 0 R] >>",
         b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    for sheet in pages:
        ident=len(obj)+2
        obj.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 840 600] /Contents {ident} 0 R "
                    "/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>").encode())
        # Plain vector streams also reproduce byte for byte across zlib releases.
        stream=("\n".join(sheet)+"\n").encode("ascii")
        obj.append(f"<< /Length {len(stream)} >>\nstream\n".encode()+stream+b"\nendstream")
    buf=bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets=[]
    for i,payload in enumerate(obj,1):
        offsets.append(len(buf))
        buf.extend(f"{i} 0 obj\n".encode()+payload+b"\nendobj\n")
    pos=len(buf)
    buf.extend(f"xref\n0 {len(obj)+1}\n0000000000 65535 f \n".encode())
    for n in offsets:
        buf.extend(f"{n:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Root 1 0 R /Size {len(obj)+1} >>\nstartxref\n{pos}\n%%EOF\n".encode())
    return bytes(buf)
DESIGN_LOCK = '11b148ab11e72bbe303887805369a0b0e92715eef30c2061cf63ae4102c6d3db'
REVISION_LOCK = '6230a94baa440f2031311e8dfba14fec9ca5c58b2f15379fcdf8d49ed7e6a0ea'
