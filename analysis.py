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
SHORT = ("Intrepid 2009","Intrepid 2010","Mira 2014","Sarek","Snakemake","VarLociraptor")


def ring_count(candidate):
    bits = candidate.split(":")[1]
    return sum(a!=b for a,b in zip(bits,bits[1:]+bits[:1]))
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
    def __init__(self, zh, font="7.8",leading=9):
        self.zh = zh
        self.lines = [r"\begin{figure}[!t]\centering",
                      r"\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={inner sep=0pt,font=\sffamily\fontsize{%s}{%s}\selectfont}]"%(font,leading),
                      r"\definecolor{ink}{HTML}{173552}\definecolor{sea}{HTML}{006F65}\definecolor{rust}{HTML}{B64820}",
                      r"\definecolor{gold}{HTML}{946313}\definecolor{sky}{HTML}{2871B1}\definecolor{grayline}{HTML}{CBD4DC}",
                      r"\definecolor{plum}{HTML}{834B83}"]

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

    def grid(self,x,y,w,h,limits,ticks):
        def ordinate(value):
            lo,hi = limits
            check(lo <= value <= hi, f"Point outside chart range {value}")
            return y+(value-lo)*h/(hi-lo)
        for t in ticks:
            v = ordinate(t)
            self.line(x,v,x+w,v,"ink" if t==0 else "grayline",.55 if t==0 else .36)
            self.text(x-.12,v,f"{t:g}","east")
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
    p.lines += [r"\draw[fill=ink!10,draw=ink] (0,4.85) rectangle (4.72,5.27);",
                r"\draw[fill=sky!14,draw=ink] (.25,5.61) rectangle (2.15,6.08);",
                r"\draw[fill=sky!14,draw=ink] (2.57,5.61) rectangle (4.47,6.08);"]
    for n in range(2):
        for j in range(6):
            x=.4+n*2.32+j*.292
            p.lines.append(fr"\fill[{'rust' if n and j==5 else 'sea'}] ({x:.3f},5.27) rectangle ({x+.135:.3f},5.61);")
    p.text(1.2,5.84,p.word("Die A","芯粒 A"))
    p.text(3.52,5.84,p.word("Die B","芯粒 B"))
    p.text(2.36,5.06,p.word("Silicon carrier","硅载板"))
    p.lines += [r"\draw[rust] (4.13,5.22) rectangle (4.36,5.66);",
                r"\draw[rust,densely dashed] (4.36,5.66) -- (5.58,6.2) (4.36,5.22) -- (5.58,4.7);",
                r"\draw[draw=ink,fill=grayline!20] (5.58,4.7) rectangle (7.1,6.2);"]
    for j in range(3):
        for i in range(3):
            p.mark(5.84+.5*i,4.95+.5*j,"rust" if i+j==4 else "ink",0,.133)
    p.text(7.25,5.78,r"$3\times3$","west")
    p.text(7.25,5.34,p.word("patch","局部"),"west")
    if zh:
        p.text(7.25,4.96,"模型","west")
    for j,(title,inputs,opening) in enumerate((
        (p.word("Reduced model","降阶模型"),r"$T_c,T_j,T_d,\ s_x,s_y$",p.word(r"opening from $r,q$",r"$r,q$ 给定开口约束")),
        (p.word("3-D solid","三维实体"),r"$T_c,T_j,T_d,\ s_x,s_y,\ s_z$",p.word("resolved opening","直接求解张开量")))):
        center=1.94+j*4.2
        color="ink" if j==0 else "sea"
        p.line(center-1.85,4.24,center+1.85,4.24,color,.8)
        p.text(center,3.89,title,color=color)
        p.text(center,3.4,inputs)
        p.text(center,2.94,opening)
        p.lines.append(fr"\draw[->,draw={color}] ({center},2.66) -- ({center},2.42) -- (4.04,2.42) -- (4.04,2.00);")
    p.text(4.04,1.70,p.word(r"Same patch $\rightarrow$ mean solder strain",
                            r"同一局部模型 $\rightarrow$ 焊料平均应变"))
    p.line(.1,1.37,7.98,1.37)
    p.text(4.04,1.07,p.word("Range at each corner, then maximum across corners",
                            "先取各角点峰谷差，再比较各角点的范围"))
    return p.finish("physical",p.word(
        r"Two routes to one local response (schematic). The reduced model supplies three temperature rises and two slips. The solid model also resolves the relative opening. The highlighted outer post supplies the solder strain.",
        r"两条路径共用局部响应模型。降阶模型提供三个温升和两个滑移，实体模型另外求解相对张开量。图中突出标出的外角焊柱给出焊料应变。图中尺寸为示意。"))


def intro_plot(data,zh,volume,alternative):
    p=Plot(zh,"7.9",9)
    p.lines[0]=r"\begin{figure}[!b]\centering"
    e=data["matched"]["pairs"][LEAD]
    t=e["grids"]["time-fine"]
    tx=p.word
    p.text(.01,5.29,tx(r"\textbf{Assignment of 64 services}",r"\textbf{64 个服务窗的芯粒分配}"),"west")
    for n,c in enumerate("AB"):
        p.mark(5.58+n*.77,5.29,("ink","grayline")[n],1,.085)
        p.text(5.75+n*.77,5.29,c,"west")
    p.text(7.81,5.29,"$k$")
    strings=[e["control"],e["candidate"],alternative["schedule"]]
    check([ring_count(s) for s in strings]==[30,30,32] and all(s.startswith("interior:") for s in strings),
          "Intrepid choices")
    for i,word in enumerate(strings):
        y=4.88-i*.385
        p.text(.04,y,("$x_T$","$x_S$","$x_D$")[i],"west",("rust","sea","sky")[i])
        for j,bit in enumerate(word.split(":")[1]):
            x=.63+.105*j
            color="ink" if bit=="A" else "grayline"
            p.lines.append(fr"\fill[{color}] ({x:.3f},{y-.126:.3f}) rectangle ({x+.098:.3f},{y+.126:.3f});")
        p.text(7.81,y,str(ring_count(word)))
    y=p.grid(.79,.87,7.18,2.23,(650,816),(650,700,750,800))
    p.text(.01,3.56,tx(r"Normal range ($\ue$)",r"法向应变范围（$\ue$）"),"west")
    for j,key in enumerate(("control_peak_K","peak_K")):
        x=3.78+2.24*j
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
            p.text(x,y(v)+.277,f"{v:.1f}",color=col)
    p.text(4.39,.27,tx("Corner of the package","封装角点编号"))
    p.line(.02,.02,8.03,.02)
    for j,(name,gain,ratio) in enumerate((
            ("S",t["gain_ue"],r"$[%.5f,%.5f]$"%tuple(volume["strain/"+LEAD]["ratios"]["norton-kelvin-service-Q90"])),
            ("D",alternative["tradeoff"]["solid_gain_time_fine_ue"],
             r"$[%.5f,%.5f]$"%tuple(volume["joint/"+LEAD]["ratios"]["norton-kelvin-service-Q90"])))):
        v=-.63-j*.346
        if not j:
            for xpos,label in zip((.02,2.24,3.91,6.28),tx([r"vs. $x_T$",r"$\Delta k$",r"$\Delta J$ ($\ue$)",r"Work ratio"],
                   [r"相对 $x_T$",r"$\Delta k$",r"$\Delta J$（$\ue$）","耗散比"])):
                p.text(xpos,-.25,label,"west" if xpos==.02 else "center")
        col=("sea","sky")[j]
        p.text(.16,v,"$x_"+name+"$","west",col)
        p.text(2.24,v,"$+2$" if j else "$0$",color=col)
        p.text(3.91,v,f"$-{gain:.1f}$",color=col)
        p.text(6.28,v,ratio,color=col)
    check([t[k].index(max(t[k]))+1 for k in ("control_ue","policy_ue")]==[7,3],"Figure 1 extrema")
    return p.finish("lead",tx(
        r"Three choices on one package (Intrepid 2010, high swing). The circles identify the worst corners of the two equal-energy assignments. With two more handoffs, $x_D$ reduces both strain and work relative to $x_T$. All quantities use the same time-refined 3-D histories. Work integrates the Norton--Kelvin law at 90 kJ/mol.",
        r"Intrepid 2010 高摆幅下同一封装的三种选择。圆圈标出两条等能耗排程各自最不利的角点。与 $x_T$ 相比，$x_D$ 多换芯两次，应变与耗散均下降。三项均取同一时间加密网格的三维实体历程，耗散按 90 kJ/mol 的 Norton--Kelvin 本构积分。"))


def signal_plot(data,zh):
    p = Plot(zh)
    rows = data["signals"]
    for n,(_,site,i,j,mag,_,signal) in enumerate(rows):
        off=3.18 if n==0 else .59
        color=("rust","sea")[n]
        p.text(0,off+2.02,("$x_1$","$x_2$")[n]+p.word("  corner ","  角点 ")+str(site),"west",color)
        p.text(8,off+2.02,p.word("Range ","范围 ")+fr"{mag:.3f} $\mu\varepsilon$","east",color)
        y=p.grid(.78,off,7.22,1.70,(50,105),(60,80,100))
        x=lambda k:.78+7.22*k/640
        points=" ".join(f"({x(k):.4f},{y(v):.4f})" for k,v in enumerate(signal))
        p.lines.append(fr"\draw[{color},line width=.52pt,line join=round] plot coordinates {{{points}}};")
        for k in (i,j):
            p.mark(x(k),y(signal[k]),color,0,.072)
            p.lines.append(fr"\node[anchor=west,fill=white,text=ink,inner sep=.8pt] at ({x(k)+.12:.3f},{y(signal[k])+.025:.3f}) {{{.25*k:g} ms}};")
    for tick in range(0,161,40):
        p.text(x(4*tick),.38,str(tick))
    p.text(4.4,.02,p.word("Time in period (ms)","周期内时刻 (ms)"))
    return p.finish("wave",p.word(
        r"An active affine cut changes with the critical corner. Each trace shows normal strain ($\mu\varepsilon$) in its own worst channel over all 640 samples. The upper dots, evaluated at corner 6 on the second schedule, give $@@row@@\,\ue$. The lower trace instead follows corner 4. Intrepid 2009, interior placement, nominal power.",
        r"最坏角点随排程而变，给出不同的仿射割。曲线是各自最坏通道在 640 个采样点的法向应变 ($\mu\varepsilon$)。上图两点在第二条排程的 6 号角点给出 $@@row@@\,\ue$，下图画的是 4 号角点。取名义 Intrepid 2009、内侧布局和谱模型。").replace("@@row@@",f"{rows[0][5]:.3f}"))


def tex_method(k):
    return METHOD[k].replace("ε",r"$\epsilon$")


def progress_figure(e,zh):
    p=Plot(zh,"7.9",9)
    txt=p.word
    main=e["fixed"]
    p.text(.03,5.62,txt(r"\textbf{(a) Mean HV on 12 development workloads}",
                          r"\textbf{(a) 12 条开发负载的平均超体积}"),"west")
    x=lambda t:.91+(t-4)*.529
    y=p.grid(.91,.85,6.35,4.24,(.212,.250),(.215,.225,.235,.245))
    styles=(("sea","solid"),("rust","solid"),("ink","densely dashed"),("sky","solid"),
            ("plum","densely dashed"),("gold","dash dot"),("black!65","dotted"))
    for j,k in reversed(list(enumerate(METHODS))):
        color,line=styles[j]
        data=main["curve"][k][7:]
        path=" ".join(f"({x(i/2+4):.3f},{y(v):.3f})" for i,v in enumerate(data))
        p.lines.append(fr"\draw[{color},{line},line width={1.15 if j<2 else .85}pt,line join=round] plot coordinates {{{path}}};")
        for i in (0,8,16,24):
            p.mark(x(4+i/2),y(data[i]),color,j%3,.059)
    for k in range(4,17,2):
        p.text(x(k),.55,str(k))
    p.text(4.06,.10,txt(r"Unique evaluations ($10^3$)",r"实评排程数（千条）"))
    p.text(7.87,5.62,txt(r"\textbf{(b) Trials reaching the strain target by 4K on held-out executions}",
                          r"\textbf{(b) 留出组 4K 内达到应变限值的试验次数}"),"west")
    cases=e["extra"]["design"]["external"]["cases"]
    active=[c for c,r in cases.items() if r["effect_ue"]>1.e-6]
    star=sorted(c for c in active if "-star-" in c)
    rest=[c for c in active if c not in star]
    check(len(star)==6 and len(rest)==8 and all("-germline-" in c or "-somatic-" in c for c in rest),"Plot cohorts")
    def series(case,arm):
        return cases[case]["targets"]["90"]["counts"][arm+"/4000"]
    def col(i):
        return 11.85+i*.74
    p.text(7.87,4.99,txt("Method","搜索方法"),"west")
    p.text(col(2.5),5.18,txt("STAR execution (10 trials each)","STAR 轨迹（各 10 次）"))
    p.text(16.61,5.18,"Sarek")
    p.text(16.61,4.80,txt("(80 trials)","（80 次）"))
    for i,c in enumerate(star):
        p.text(col(i),4.8,c.split("-")[-2])
    for j,k in enumerate(METHODS):
        v=4.31-.505*j
        color,line=styles[j]
        p.line(7.87,v,8.33,v,color+","+line,1.16)
        p.mark(8.10,v,color,j%3,.059)
        p.text(8.47,v,tex_method(k),"west",color)
        for i,group in enumerate([[c] for c in star]+[rest]):
            u=col(i) if i<6 else 16.61
            size=10*len(group)
            hit=sum(y is not None for c in group for y in series(c,k))
            shade=round(5+89*hit/size)
            hw=.343 if i<6 else .654
            p.lines.append(fr"\fill[sea!{shade}] ({u-hw:.3f},{v-.222:.3f}) rectangle ({u+hw:.3f},{v+.222:.3f});")
            p.text(u,v,r"\textbf{"+str(hit)+"}",color="white" if shade>=72 else "ink")
    p.line(7.86,.912,17.33,.912)
    p.text(7.88,.58,txt("CyclePareto first $k$","CyclePareto 首次达标 $k$"),"west")
    for i,group in enumerate([[c] for c in star]+[rest]):
        ks={z for c in group for z in series(c,"full")}
        check(None not in ks and (len(ks)==1 or i==6),"Qualifying cap spread")
        p.text(col(i) if i<6 else 16.61,.58,str(min(ks)) if len(ks)==1 else f"{min(ks)}--{max(ks)}")
    hh=_audit_followups(e)
    p.text(7.88,.10,txt(r"Certified minimum $k^\star$",r"已证最低次数 $k^\star$"),"west")
    for i,group in enumerate([[c] for c in star]+[rest]):
        ks=[hh[c]["k"] for c in group]
        used=max(k for c in group for k in series(c,"full"))
        p.text(col(i) if i<6 else 16.61,.10,str(ks[0]) if len(ks)==1 else f"{min(ks)}--{max(ks)}",
               color="rust" if max(ks)<used else "ink")
    return p.wide("trajectory",txt(
        r"Frontier quality and its consequence for a transfer decision. (a) Markers are 4,000 evaluations apart. (b) Sarek pools eight executions. Each STAR column is a separate execution. Shading shows the fraction of successes within a column. The last rows compare the first 4K hit with the minimum proved separately for the same 90\% target.",
        r"前沿质量及其对换芯选择的影响。（a）相邻标记间隔 4,000 次评价。（b）Sarek 汇总八条轨迹，STAR 每条轨迹单列。色深按该列达标比例标示。末两行对照 4K 首次达到九成降幅的换芯数与另行证明的最低次数。"))


def cap_figure(e,zh):
    p=Plot(zh)
    txt=p.word
    z=e["extra"]["cuts"]
    p.text(0,6.55,txt(r"\textbf{(a) Unseen assignments at a fixed count}",r"\textbf{(a) 固定换芯次数下的独立检测点}"),"west")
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
    p.text(7.84,y(20/128)+.15,txt("Random","随机"),"east")
    for i,size in enumerate(z["sizes"]):
        p.text(x(i),3.70,str(size))
    p.text(4.26,3.35,txt("Retained affine cuts","保留的仿射割数"))
    m=handoff_example(e["extra"])
    p.text(0,2.91,txt(r"\textbf{(b) Minimum handoffs on Snakemake} ($\ue$)",
                       r"\textbf{(b) Snakemake 的最低换芯预算}（$\ue$）"),"west")
    xx=lambda i: .84+i*1.76
    yy=lambda v:.77+(v-25)*.52
    lo,hi=yy(m["U"][3]),yy(m["L"][2])
    p.lines.append(fr"\fill[sea!10] (.76,{lo:.3f}) rectangle (7.92,{hi:.3f});")
    for v in range(25,29):
        p.line(.76,yy(v),7.92,yy(v),"grayline",.35)
        p.text(.61,yy(v),str(v),"east")
    p.line(.76,yy(m["limit"]),7.92,yy(m["limit"]),"rust,densely dashed",.78)
    p.text(1.09,yy(m["limit"])+.185,txt("Limit ","限值 ")+f'{m["limit"]:.2f}',"west","rust")
    p.text(3.07,(lo+hi)/2+.06,txt("Six required","至少六次"),color="sea")
    for i,v in enumerate(m["U"]):
        u=xx(i)
        if i:
            p.line(u,yy(m["U"][i-1]),u,yy(v),"ink",1.03)
        p.line(u,yy(v),xx(i+1),yy(v),"ink",1.03)
        p.mark(u,yy(v),"sea" if i==3 else "ink",0,.063)
        p.text(u+.74,yy(v)+.204 if i!=3 else yy(v)-.202,f"{v:.2f}")
        p.text(u,.326,str(i*2))
    p.text(4.34,-.03,txt("Transfer cap per period","每周期换芯上限"))
    # The thin bracket spans budgets still possible after independent count-wise pricing.
    hh=_audit_followups(e)
    p.text(9.03,6.55,txt(r"\textbf{(c) Held-out budgets at the 90\% target}",
                          r"\textbf{(c) 留出组取得九成降幅所需的换芯预算}"),"west")
    x=lambda n:9.96+.461*(n-1)
    y=p.grid(9.70,1.57,7.44,4.15,(0,12),range(0,13,2))
    for n in (9.5,10.5):
        p.line(x(n),1.38,x(n),5.95,"grayline,densely dashed")
    for i,label in ((5,"Sarek"),(10,"R"),(13.5,"STAR")):
        p.text(x(i),6.06,label)
    # The database and the portable JSON enumerate executions in different orders.
    # Fix the drawing order as well as the abscissas so both renderers emit the same plate.
    for case,d in sorted(hh.items()):
        i=int(case.split("-")[-2])
        k=d["k"]
        u=max(d["uses"]["full"][0])
        check(k<=u and all(v==u for v in d["uses"]["full"][0]),"Variable first 4K hit")
        pivot=x(i)
        p.text(pivot,1.21,f"{i:02d}")
        if d["entry"]<k:
            p.line(pivot,y(d["entry"]),pivot,y(k),"ink",.96)
            p.mark(pivot,y(d["entry"]),"ink",1,.053)
        if u!=k:
            p.line(pivot,y(k),pivot,y(u),"rust,dashed",.95)
            p.mark(pivot,y(u),"rust",2,.086)
        p.mark(pivot,y(k),"sea",0,.095)
    for i,(en,zhname,col,shape) in enumerate((
            ("Proved minimum","已证最低","sea",0),("Open lower end","未决区间下端","ink",1),
            ("4K excess","4K 超额","rust",2))):
        u=[9.39,12.46,15.29][i]
        p.mark(u,.77,col,shape,.067)
        p.text(u+.16,.77,txt(en,zhname),"west",col)
    p.text(13.27,.29,txt("Execution ID (R = RASflow)","执行轨迹编号（R 为 RASflow）"))
    p.text(13.27,-.13,txt("Vertical scale: handoffs per period","纵轴为每周期换芯数"))
    return p.wide("caps",txt(
        r"Pricing and certification. (a) On 128 independent schedules per positive count and layout, a bound more than $10^{-7}\,\ue$ above the 16K incumbent screens a schedule. Gray marks chance recall. (b) The four-transfer bound proves six sufficient and necessary over the shaded band. (c) On five STAR traces the square gives the first count left open by pricing. Splitting the ring eliminates every count below the dot. The 4K choice coincides with the dot except on STAR 13.",
        r"从定价到最低预算。（a）每个正换芯档与布局另测 128 条。下界高于 16K 最佳值 $10^{-7}\,\ue$ 以上即排除。灰线为随机召回率。（b）由四次换芯的下界可证，色带内最少须换芯六次。（c）五条 STAR 上方块表示定价后尚未排除的最低档。分半核验排除了圆点以下各档。除 STAR 13 外，4K 选择均落在圆点上。"))


def transport_figure(e,zh):
    p=Plot(zh,"7.8",9)
    tx=p.word
    d=archive_choices(e["extra"])
    m=sorted(d)
    x=lambda r:1.91+(r-.68)*10.93
    p.text(0,6.93,tx(r"\textbf{Solid gain at high swing}",r"\textbf{高摆幅下实体应变的降幅}"),"west")
    p.mark(4.10,6.93,"rust",0,.059)
    p.text(4.24,6.93,tx("Original","原选择"),"west","rust")
    p.mark(6.12,6.93,"sea",1,.052)
    p.text(6.26,6.93,tx("Rescored","重选"),"west","sea")
    p.text(.01,6.46,tx("Input","轨迹"),"west")
    for a in (.7,.8,.9,1):
        p.text(x(a),6.46,f"{100*a:.0f}"+r"\%")
        p.line(x(a),.44,x(a),6.21,"ink,densely dashed" if a==.9 else "grayline",.61 if a==.9 else .35)
    p.text(6.52,6.46,tx("Pick $k$","选取 $k$"))
    p.text(7.825,6.46,tx("3-D $k$","实体验算"))
    for j,c in enumerate(m):
        y=5.94-j*.400-(.075 if j>=5 else 0)-(.075 if j>=8 else 0)
        row=d[c]
        label=c.split("-")[1]
        n=c.split("-")[-2]
        head=dict(germline=tx("Germ.","生殖系"),somatic=tx("Som.","体细胞"),star="STAR")[label]
        if j in (5,8):
            p.line(.01,y+.24,8.34,y+.24,"ink!35",.47)
        p.text(.01,y,head+" "+n,"west")
        u,v=map(x,(row["before"],row["after"]))
        if abs(u-v)>.015:
            p.line(u,y,v,y,"ink!58",.9)
            p.mark(u,y,"rust",0,.055)
            p.mark(v,y,"sea",1,.055)
        else:
            check(row["old"]==row["new"],"Coincident decisions")
            p.lines.append(fr"\draw[rust,line width=.7pt] ({u:.3f},{y:.3f}) circle (.093);")
            p.mark(v,y,"sea",1,.043)
        p.text(6.52,y,fr"${row['old']}\!\rightarrow\!{row['new']}$",
               color="sea" if row["passed"] and not row["low"] else "ink")
        p.text(7.825,y,f"{row['first']}/{row['least']}")
    p.line(0,.30,8.34,.30)
    p.text(.01,.005,tx(r"At least 90\%",r"达到九成"),"west")
    p.text(4.16,.005,tx("Original","原选择")+" "+str(sum(s["low"] for s in d.values()))+"/"+str(len(d)),color="rust")
    p.text(8.26,.005,tx("Rescored","重选")+" "+str(sum(s["passed"] for s in d.values()))+"/"+str(len(d)),"east","sea")
    return p.finish("tradeoff",tx(
        r"Reusing the 4K frontier without another search. Each marker gives the fraction of the best solid reduction among seven archives. A ring surrounds an unchanged choice. Arrows give the original and rescored counts. The last column gives the first qualifying count found by inspecting all 3-D results in CyclePareto / all methods. The first eight rows are Sarek.",
        r"复用 4K 前沿。标记给出七法存档中最佳实体降幅的取得比例，套圈表示选择未变。箭头两端为原选择和重选后的换芯数。末列为事后查看所有实体结果时，CyclePareto 与七法并集中各自最低的达标换芯数。前八行来自 Sarek。"))


def work_figure(e,zh):
    p=Plot(zh,"7.8",9)
    tx=p.word
    rank=e["extra"]["rank"]["rank"]
    p.text(.02,5.53,tx(r"\textbf{(a) Top-five matches out of 80}",r"\textbf{(a) 前五名命中数（共 80 个位置）}"),"west")
    for i,label in enumerate((tx("Three rates","三权重"),tx(r"Constant ($Q=0$)",r"恒速（$Q=0$）"))):
        u=2.43+2.96*i
        col=("sea","rust")[i]
        p.mark(u,5.11,col,i,.060)
        p.text(u+.14,5.11,label,"west",col)
    for j,(key,label) in enumerate(zip(("seven","kelvin","power"),
          tx(["Linear (7)","Kelvin (4)",r"$\nu=3.53$"],["线性七项","Kelvin 四项",r"$\nu=3.53$"]),strict=True)):
        y=4.62-j*.545
        p.text(.02,y,label,"west")
        for i,k in enumerate(("weighted","proxy")):
            h=rank[key][k]["hits"]
            u=2.33+2.96*i
            col=("sea","rust")[i]
            p.lines.append(fr"\fill[grayline!40] ({u:.3f},{y-.111:.3f}) rectangle ({u+2:.3f},{y+.111:.3f});")
            p.lines.append(fr"\fill[{col}] ({u:.3f},{y-.111:.3f}) rectangle ({u+h/40:.3f},{y+.111:.3f});")
            p.text(u+2.17,y,r"\textbf{"+str(h)+"}","west",col)
    p.line(.02,3.19,8.06,3.19)
    p.text(.02,2.90,tx(r"\textbf{(b) Pure Norton decision ratios (three $Q$ values)}",
                         r"\textbf{(b) 纯 Norton 模型下三档 $Q$ 合并的平均决策耗散比}"),"west")
    u=lambda j:1.43+j*2.69
    y=p.grid(.93,.53,6.96,1.84,(.65,1.03),(.7,.8,.9,1))
    for i,k in enumerate(("weighted","proxy")):
        col=("sea","rust")[i]
        for j,n in enumerate(("1","2","3.53")):
            o=e["extra"]["power"]["summary"][n][k]
            val=o["mean_ratio"]
            if j:
                p.line(u(j-1),y(last),u(j),y(val),col+(",densely dashed" if i else ""),1.0)
            p.mark(u(j),y(val),col,i,.064)
            above=(not i) if j else bool(i)
            p.text(u(j),y(val)+(.204 if above else -.205),f"{val:.3f}",color=col)
            last=val
    for j,n in enumerate(("1","2","3.53")):
        p.text(u(j),.145,fr"$\nu={n}$")
    return p.finish("decision",tx(
        r"Influence of the solder model with AABB as reference. (a) Agreement with the five best numerical replays in each of 16 samples of 50 candidates. (b) For the original nominations, integrate the three pure Norton rates at each exponent. Lower ratios are better. A rejected switch retains a ratio of one.",
        r"以 AABB 为参照时焊料本构对选择的影响。（a）16 组各抽取 50 条，与材料积分给出的前五名比较。（b）固定原提名，每个指数均按三种速率积分纯 Norton 模型。比值越小越好，沿用原排程时记一。"))


def table(label,caption,columns,rows,note="",*,wide=False,tabsep=3.3,font=8.2):
    env = "table*" if wide else "table"
    body = [r if isinstance(r,str) else " & ".join(r)+r" \\" for r in rows]
    return "\n".join([r"\begin{"+env+r"}[!t]\centering",r"\caption{"+caption+r"}\label{tab:"+label+"}",
        fr"\fontsize{{{font}}}{{{font+1.6:.1f}}}\selectfont\setlength{{\tabcolsep}}{{{tabsep}pt}}",
        r"\renewcommand{\arraystretch}{1.10}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+columns+r"@{}}",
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
        (r"$1/q_K(T_r)$ (s)",f"--- / {kv['Kelvin_tau_s']:.4f}")]
    return table("model",tx("Package, nominal power and constitutive parameters","封装、名义功率与本构参数"),"ll",rows)


def signed(text):
    """Use the mathematical minus sign in a text-mode table."""
    return ("$-$"+text[1:]) if text.startswith("-") else text


def nfe_table(e,zh,*,external=False):
    tx=lambda a,b:b if zh else a
    main=e["fixed"]
    q=main["q"]
    h=e["extra"]["held"]
    family=e["families"]["execution" if external else "two-budget"]
    cap="16K"
    core=tx("Core-s","核秒")
    heads=[r"HV$\uparrow$",r"AUC$\uparrow$",r"$D^+\!\downarrow$",tx("W/T/L","胜/平/负"),"CPU"]
    blocks=heads+([tx("Hit/Min","达标/最低")] if external else [core])
    hh=_audit_followups(e) if external else {}
    rows=[[tx("Search","方法"),*(r"\multicolumn{"+str(len(blocks))+"}{c}{"+k+" NFE}" for k in ("4,000","16,000")),
          *([core] if external else [])],
          r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
          ["",*blocks,*blocks,*([cap] if external else [])],r"\midrule"]
    for k in METHODS:
        row=[tex_method(k)]
        for j,n in enumerate((4000,16000)):
            for m in METRICS:
                obs=({a:h["means"][str(n)][a][m] for a in METHODS} if external else q["means"][n][m])
                val=obs[k]
                best=(min if m=="igd_plus" else max)(obs.values())
                view=f"{1000*val:.3f}" if m=="igd_plus" else f"{val:.5f}"
                row.append(r"\textbf{"+view+"}" if val==best else view)
            row.append("---" if k=="full" else "{wins}/{ties}/{losses}".format(**get_test(family,k,"final_hv",n)))
            cpu=(h["paid"][k]["median_cpu_s"][j] if external else q["paid"][n][k]["median_method_s"])
            row.append(f"{cpu:.2f}")
            if not external:
                row.append(f"{q['paid'][n][k]['cpu_s']:,.0f}")
            else:
                counts=[(u,r["k"]) for r in hh.values() if r["k"] for u in r["uses"][k][j]]
                row.append(f"{sum(u is not None for u,m in counts)}/{sum(u==m for u,m in counts)}")
        if external:
            row.append(f"{h['paid'][k]['cpu_usec']/1e6:,.0f}")
        rows.append(row)
        if k=="full":
            rows.append(r"\midrule")
    common=tx(r"Bold marks the best mean quality. $D^+$ is IGD$^+$ in $10^{-3}$. W/T/L counts CyclePareto wins, ties and losses in terminal HV after averaging paired seeds within each workload. CPU is median search time (s). ",
              r"粗体标出最优平均质量，$D^+$ 为以 $10^{-3}$ 为单位的 IGD$^+$。胜/平/负按各执行内配对种子平均后的终点 HV 比较，方向为 CyclePareto 相对该行。CPU 为搜索时间中位数（秒）。")
    if external:
        cap=tx("Frontier quality and target attainment on 16 held-out executions","16 条留出轨迹的前沿质量与目标达成情况")
        p=max(t["holm_p"] for t in family)
        notes=tx(r"Both checkpoints share 160 trajectories. Hit/Min counts runs reaching the 90\% target / reaching it at the proven minimum, each out of 140 on 14 nonflat executions. "+fr"Separate 36-test family, maximum adjusted $p={p:.5f}$.",
                 r"同一组 160 条轨迹读两档。达标/最低分别统计取得九成降幅和以已证最低次数取得九成降幅的试验数，分母均为 14 条有改善空间的轨迹各十次，共 140 次。"+fr"独立的 36 项检验最大校正 $p={p:.5f}$。")
    else:
        cap=tx("Strain--transfer frontier quality on the 12 development workloads","12 条开发负载上的应变与换芯前沿质量")
        p=max(t["holm_p"] for t in family)
        notes=tx(r"20 seeds per workload. The 4K runs replay the 16K policy to its first 4,000 evaluations. Each cost sums 240 separate runs including kernel construction and verification. All 36 equal-budget tests favor CyclePareto "+fr"(Holm $p\le {math.ceil(p*1e5)/1e5:.5f}$), with no adverse workload mean.",
                 r"每条负载 20 个种子。4K 以 16K 策略回放前 4,000 次评价。每档费用合计 240 次独立运行，含建核与核验。"+fr"同预算 36 项检验均有利于 CyclePareto（Holm $p\le {math.ceil(p*1e5)/1e5:.5f}$），逐案均值无负项。")
    return table("held" if external else "nfe",cap,"l"+"r"*(13 if external else 12),rows,common+notes,wide=True,tabsep=1.2 if external else 1.8,font=7.8 if external else 8.0)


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
        r"Full search versus each removal, 12 workloads and ten seeds. Positive favors inclusion. Quality gains use $10^{-3}$. Parentheses give Holm $p$ across 15 tests. Bold denotes $p<.05$. Dashes identify identical quality on the same ordered candidates.",
        r"每次关闭一项，12 条负载，每条十个种子。正值表示保留有利。质量增益单位为 $10^{-3}$。括号内为 15 项 Holm 校正 $p$，粗体表示 $p<.05$。破折号表示候选同序且质量相同。"),tabsep=2.3)


def clock_table(e,zh):
    tx = lambda a,b:b if zh else a
    control = e["timed"]["ports"]["cold"]
    rows = [[r"\multicolumn{5}{c}{"+tx("(a) CyclePareto with a common projected scorer","（a）各法共用投影计分器时 CyclePareto 的优势")+"}"],
            [tx("Control","对照"),r"\multicolumn{2}{c}{10 s}",r"\multicolumn{2}{c}{30 s}"],
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            ["",*([r"$\Delta$AUC",r"$\Delta$IGD$^+$"]*2)],r"\midrule"]
    for k in EXTERNAL:
        row = [tex_method(k)]
        for t in ("10","30"):
            for metric in ("hv_auc","igd_plus"):
                y = get_test(e["families"]["ports-common-"+t],k,metric)
                check(y["superior"],"Shared scorer contrast")
                row.append(f"{1e3*y['mean']:.3f}")
        rows.append(row)
    rows.extend([r"\midrule",[r"\multicolumn{5}{c}{"+tx("(b) Projection versus full waveforms in CyclePareto",
                   "（b）同一搜索内投影相对完整波形的优势")+"}"],r"\addlinespace[2pt]",
            [tx("CPU","时限"),tx("Added NFE","新增实评"),r"$\Delta$AUC",r"$\Delta$HV",r"$\Delta$IGD$^+$"],r"\midrule"])
    for t in ("10","30"):
        m = control["mean"]
        rows.append([t+" s",f"{m['nfe_'+t]:,.1f}",*[f"{m[k+'_'+t]*1e3:.3f}" for k in ("hv_auc","hv","igd_plus")]])
    return table("cpu",tx("Search and scoring at equal CPU time","相同 CPU 时间下搜索与计分的独立贡献"),
                 "lrrrr",rows,tx(
        r"Mean gains over 120 paired runs per contrast. Quality gains use $10^{-3}$, positive for higher AUC or HV and lower IGD$^+$. AUC averages HV over CPU time. Each deadline in (a) has 12 Holm tests. All pass. In (b) the tests concern AUC and NFE.",
        r"每项为 120 对运行的平均增益。质量增益单位为 $10^{-3}$，AUC 或 HV 上升、IGD$^+$ 下降均记正。AUC 按 CPU 时间平均。（a）每个时限各 12 项均通过 Holm 校正。（b）检验 AUC 和实评数。"),tabsep=1.8)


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
         r"应变降幅为对照减 CycleOpt（$\ue$），$\Delta f$ 为每 CPU 秒新增实评。扩展组 12 条，压力组十条，各十种子。各组的四项外部、两项分支与九项消融分别作 Holm 校正，粗体表示 $p<.05$。"),tabsep=1.3,font=7.8)


def solid_table(e,zh):
    tx = lambda a,b:b if zh else a
    d = e["solid"]["physical"]
    rows = [[tx("Execution","执行轨迹"),r"\multicolumn{5}{c}{+0.5 K}",r"\multicolumn{5}{c}{+1.0 K}"],
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
            ["",*([r"$G$",r"$G_{\rm s}$",r"$A$",r"$A_*$",r"$B_*$"]*2)],r"\midrule"]
    for c,label in zip(sorted({s.split("/")[0] for s in d}), SHORT, strict=True):
        out = [label]
        for arm in ("half","one"):
            x = d[c+"/"+arm]
            out.extend([f"{x[6]:.2f}",f"{min(x[:3]):.2f}"])
            out.extend(signed(f"{1000*v:.3f}" if abs(v)<.01 else f"{1000*v:.1f}") for v in x[3:6])
        rows.append(out)
    return table("solid",tx("Same-schedule checks across six reduced grids and three solid meshes at high swing",
                              "高摆幅下同排程的六个降阶网格与三个实体网格核验"),"lrrrrrrrrrr",rows,tx(
        r"$G$ and $G_{\rm s}$ are the smallest strain reductions ($\ue$) on the reduced and solid grids. Headrooms are in mK. $A$ is the raw margin to the specified cap, $A_*$ subtracts both mesh changes, and $B_*$ additionally substitutes the solid control temperature. Each schedule keeps its placement across models. Only VarLociraptor at +0.5 K also moves die B from the interior to the edge.",
        r"$G$ 与 $G_{\rm s}$ 分别为降阶和实体网格的最小应变降幅（$\ue$）。热余量单位为 mK。$A$ 为规格上限的原始余量，$A_*$ 扣除两次网格变化，$B_*$ 进一步将参照温度换为实体控制温度。每条排程跨模型保持各自布局。仅 VarLociraptor 在 +0.5 K 下同时将芯粒 B 从内侧移至边缘。"),wide=True,tabsep=3.1,font=8.6)


def joint_table(e,zh):
    tx=lambda a,b:b if zh else a
    items=e["inputs"]["joint"]
    rows=[[tx("Execution","执行轨迹"),r"\multicolumn{5}{c}{+0.5 K}",r"\multicolumn{5}{c}{+1.0 K}"],
          r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
          ["",*([r"$\Delta k$",r"$\Delta E$",r"$G_{\rm s}$",r"$B_*$",r"$W$"]*2)],r"\midrule"]
    for c,label in zip(sorted({key.split("/")[0] for key in items}),SHORT,strict=True):
        row=[label]
        for tier in ("half","one"):
            record=items[c+"/"+tier]
            q=record["evidence"]
            delta=ring_count(record["schedule"])-ring_count(record["control"])
            energy=record["tradeoff"]["energy_delta_mJ"]
            check(abs(energy-e["inputs"]["layout"]["trace"]["setup_energy_mJ"]*delta)<1e-9,"Joint pulse energy (mJ)")
            check(q["work_pass"] and q["solid_paired_K"]>=0 and q["solid_gain_ue"]>0,"Unaccepted joint example")
            row.extend([signed(f"{delta:+d}"),signed(f"{energy:+.2f}"),f"{q['solid_gain_ue']:.2f}",
                        f"{1000*q['solid_paired_K']:.1f}",f"{q['max_ratio']:.4f}"])
        rows.append(row)
    return table("joint",tx("Interior placement with joint strain, temperature and work screening",
        "内侧布局下同时考虑应变、温度与耗散的选型结果"),"lrrrrrrrrrr",rows,tx(
        r"Each entry uses the same control as the strain study. The joint screen selects from additional interior assignments. The columns give extra transfers, extra pulse energy (mJ), smallest solid strain reduction ($\ue$), margin to the solid control (mK) and the largest upper endpoint across seven work ratios. Entries are rounded after testing.",
        r"每格与应变研究共用参照，联合选型使用扩展的内侧布局候选集。依次列换芯增量、额外脉冲能量（mJ）、最小实体应变降幅（$\ue$）、实体参照下热余量（mK）及七条件耗散比的最大上端。按原值判定后舍入。"),wide=True,tabsep=3.0,font=8.4)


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
        r"Use and $\bar\rho_{\rm L}$ give replacements and mean decision ratio for seven linear conditions. $\bar\rho_\nu$ uses three power-law conditions. Retaining AABB scores one. $r_K$ and $r_{3.53}$ are mean Spearman correlations for Kelvin only and for exponent 3.53 on 50 draws per execution. The single-rate $Q=50,90$ rows are sensitivity checks. Dashes indicate untested settings.",
        r"接收数与 $\bar\rho_{\rm L}$ 对应七个线性条件，$\bar\rho_\nu$ 对应三个幂律条件。保留参照时记 1。$r_K$ 和 $r_{3.53}$ 分别为四个 Kelvin 条件与指数 3.53 下的平均秩相关，每条轨迹另抽 50 条排程。单独取 $Q=50,90$ 两行用于敏感性分析。破折号表示未测。"),tabsep=1.5,font=7.8)


def floats(e,zh):
    # The portable reader can replay all the vector plates without the research modules.
    inputs = e["inputs"]
    d = dict(response={"boundaries":inputs["boundaries"],"physics":{"wluf-two-layouts":inputs["layout"]}},
             matched={"pairs":inputs["physical_pairs"]},signals=inputs["signals"])
    main = e["fixed"]
    return {"lead":intro_plot(d,zh,e["targeted"]["solid"]["pairs"],inputs["joint"][LEAD]),"physical":package_plot(d,zh),"wave":signal_plot(d,zh),
            "trajectory":progress_figure(e,zh),"caps":cap_figure(e,zh),"tradeoff":transport_figure(e,zh),"decision":work_figure(e,zh),
            "model":rules_table(inputs,zh),"nfe":nfe_table(e,zh),"held":nfe_table(e,zh,external=True),"ablation":ablation_table(e,zh),
            "cpu":clock_table(e,zh),"scale":scale_table(e,zh),"solid":solid_table(e,zh),"rules":rule_table(e,zh),"joint":joint_table(e,zh)}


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


def audit(data):
    check_joint_population(data)
    f=data["families"]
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
              if page==1 else "k* is proved at T. For five STAR executions, a separate rejection test closes the target without tightening the whole blue curve."),9)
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
