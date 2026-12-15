from time import process_time_ns
import numpy as np
from scipy.fft import irfft, rfft
from cyclelab.opt.contract import schedule, task_compute_powers


def schedule_vector(policy):
    x = np.asarray(policy, dtype=float)
    change = x-np.roll(x, 1)
    return np.r_[x, np.maximum(change, 0), np.maximum(-change, 0)]


def power_basis(trace, dt):
    n = len(trace["releases_ms"])
    baseline, _ = schedule(trace, (0,)*n, dt)
    increments = np.zeros((3*n, len(baseline), 2))
    setup = trace["setup_slot_ms"]
    compute = trace["compute_ms"]
    if isinstance(compute, (int, float)):
        compute = [compute]*n
    levels = task_compute_powers(trace, n)
    for i, (release, duration, watts) in enumerate(zip(trace["releases_ms"], compute, levels, strict=True)):
        start = round((release+setup)/dt)
        begin, end = round(release/dt), round((release+setup+duration)/dt)
        increments[i, start:end] = watts*np.array([-1, 1])
        increments[n+i, begin:start, 1] = trace["setup_energy_mJ"]/setup
        increments[2*n+i, begin:start, 0] = trace["setup_energy_mJ"]/setup
    return np.concatenate([baseline[None], increments])


def strain_basis(oracle, layout, powers):
    frequency = np.einsum("foc,kfc->kfo", oracle.kernels[layout], rfft(powers, axis=1))
    samples = irfft(frequency, n=oracle.bins, axis=1).reshape(len(powers), oracle.bins, 8, 5)
    histories = np.einsum("ktpc,bc->bptk", samples, oracle.mappings)*1e6
    return np.ascontiguousarray(histories.reshape(-1, oracle.bins, len(powers)))


def evaluate_basis(basis, policy):
    return float(np.ptp(basis @ np.r_[1., schedule_vector(policy)], axis=1).max())


def movement_constraints(n, cap):
    rows = np.zeros((3*n+1, 3*n+1))
    lows = np.full(len(rows), -np.inf)
    highs = np.zeros(len(rows))
    for i in range(n):
        u, v = n+i, 2*n+i
        rows[i, i] -= 1
        rows[i, (i-1)%n] += 1
        rows[i, [u, v]] = [1, -1]
        lows[i] = 0
        rows[n+i, [u, i]] = [1, -1]
        rows[2*n+i, [v, i]] = 1
        highs[2*n+i] = 1
    rows[-1, n:3*n] = 1
    highs[-1] = cap
    return rows, lows, highs


def _two_switch_candidates(anchor, n, rows):
    """Evaluate all cyclic intervals from a constant-chip policy by prefix sums."""
    starts = np.repeat(np.arange(n), n-1)
    lengths = np.tile(np.arange(1, n), n)
    ends = starts+lengths
    full = (1 << n)-1

    def interval(first, length):
        high = ((1 << length)-1) << (n-length)
        return ((high >> first) | (high << (n-first))) & full

    masks = np.fromiter((anchor ^ interval(int(first), int(length))
                         for first, length in zip(starts, lengths, strict=True)), dtype=np.uint64 if n <= 64 else object)
    scores = np.zeros(len(masks))
    if len(rows):
        bit = rows[:, 1:n+1]
        up, down = rows[:, n+1:2*n+1], rows[:, 2*n+1:]
        chip = int(anchor != 0)
        entry, exit = (down, up) if chip else (up, down)
        prefix = np.c_[np.zeros(len(rows)), np.cumsum(np.column_stack((bit, bit)), axis=1)]
        baseline = rows[:, 0]+chip*bit.sum(axis=1)
        for first in range(0, len(masks), 512):
            part = slice(first, first+512)
            start, stop = starts[part], ends[part]
            change = (1-2*chip)*(prefix[:, stop]-prefix[:, start])
            change += entry[:, start]+exit[:, stop % n]
            scores[part] = np.abs(baseline[:, None]+change).max(axis=0)
    return masks, scores


def fixed_count_price(row, changes, first):
    """Price an affine row on the whole ring, including the forced last-to-first edge.

    Directed switches at i mean the bit just before i was 0 or 1, respectively.
    Downward rounding protects the lower certificate independently of the LP tolerance.
    """
    n=(len(row)-1)//3
    if len(row)!=3*n+1 or changes%2 or not 0<=changes<=n or first not in (0,1):
        raise ValueError("Invalid fixed-count pricing domain")
    if not np.isfinite(row).all() or np.max(np.abs(row))>10000 or n>192:
        raise ArithmeticError("Unbounded coefficient in the integer price")
    unit=10**10
    a=np.floor(row*unit).astype(np.int64)-1
    x,u,v=a[1:].reshape(3,n)
    inf=2**60
    dp=np.full((2,changes+1),inf,dtype=np.int64)
    dp[first,0]=a[0]+int(first)*x[0]
    for i in range(1,n):
        nxt=dp.copy()
        nxt[0,1:]=np.minimum(dp[0,1:],dp[1,:-1]+v[i])
        nxt[1,1:]=np.minimum(dp[1,1:],dp[0,:-1]+u[i])
        nxt[1]+=x[i]
        dp=nxt
    value=dp[first,changes]
    if changes:
        value=min(value,dp[1-first,changes-1]+(u[0] if first else v[0]))
    return float(value)/unit-1.e-8


def _layer_price(basis, cuts, k, details=None):
    """An LP supplies weights only. Minimize their convex combination on the integer ring."""
    from scipy.optimize import linprog

    n=(basis.shape[-1]-1)//3
    rows,_,right=movement_constraints(n,k)
    eq=np.vstack((rows[:n],rows[-1]))
    rhs=np.r_[np.zeros(n),k]
    cost=np.r_[np.zeros(3*n),1.]
    found=[]
    for first in (0,1):
        best=0.
        relaxation=0.
        dp_ns=0
        pool=cuts
        bounds=[(first,first)]+[(0.,1.)]*(3*n-1)+[(0.,None)]
        for _ in range(12):
            A=np.vstack((rows[n:-1],np.column_stack((pool[:,1:],-np.ones(len(pool))))))
            b=np.r_[right[n:-1],-pool[:,0]]
            q=linprog(cost,A,b,eq,rhs,bounds=bounds,method="highs-ds")
            if not q.success:
                raise ArithmeticError("The continuous relaxation lost a feasible switch layer")
            w=np.maximum(0.,-q.ineqlin.marginals[-len(pool):])
            # The all-zero cut can take the unused weight. A tiny inward slack covers summation.
            w/=max(float(w.sum()),1.)*(1.+1.e-12)
            relaxation=max(relaxation,float(q.fun))
            started=process_time_ns()
            best=max(best,fixed_count_price(w@pool,k,first))
            dp_ns+=process_time_ns()-started
            field=basis@np.r_[1.,q.x[:-1]]
            indices=np.ptp(field,axis=1)
            if float(indices.max())<=q.fun+1.e-8:
                break
            ids=np.argsort(-indices)[:6]
            extra=basis[ids,field[ids].argmax(axis=1)]-basis[ids,field[ids].argmin(axis=1)]
            pool=np.vstack((pool,extra))
        found.append(best)
        if details is not None:
            # Keep the two first-label problems separate. q.fun is a numerical
            # LP objective. Only a feasible integer price enters a certificate.
            details.append([relaxation,best,len(q.ineqlin.marginals)-len(rows[n:-1]),dp_ns])
    return min(found)


def _ring_fields(basis, bits):
    """Vectorized value and active cut. Keep at most 64 simultaneous histories."""
    x=np.asarray(bits,dtype=float)
    changes=x-np.roll(x,1,axis=1)
    z=np.column_stack((np.ones(len(x)),x,np.maximum(changes,0.),np.maximum(-changes,0.)))
    scores,rows=[],[]
    for i in range(0,len(x),64):
        block=z[i:i+64]
        wave=(block@basis.reshape(-1,len(z[0])).T).reshape(len(block),*basis.shape[:2])
        width=np.ptp(wave,axis=2)
        active=np.argmax(width,axis=1)
        take=np.arange(len(block))
        f=wave[take,active]
        rows.append(basis[active,f.argmax(axis=1)]-basis[active,f.argmin(axis=1)])
        scores.extend(width[take,active])
    return np.asarray(scores),np.vstack(rows),z


def _exact_two_layer(basis,n):
    i,j=np.triu_indices(n,1)
    x=(np.arange(n)[None,:]>=i[:,None]) & (np.arange(n)[None,:]<j[:,None])
    return float(_ring_fields(basis,np.concatenate([x,~x]))[0].min())


def _four_layer_interval(basis, pool, limit):
    """Enumerate each ordered a<b<c<d once per last label. Bound whole unsolved batches."""
    n=(basis.shape[-1]-1)//3
    s,t=np.triu_indices(n,1)
    p,q=np.nonzero(t[:,None]<s[None,:])
    def pair_table(rows,last):
        x,u,v=np.split(rows[:,1:],3,axis=1)
        prefix=np.column_stack((np.zeros(len(x)),np.cumsum(x,axis=1)))
        inc,dec=(v,u) if last else (u,v)
        return (rows[:,0]+last*prefix[:,-1],
                ((1-2*last)*(prefix[:,t]-prefix[:,s])+inc[:,s]+dec[:,t]).T.copy())
    unique=np.unique(pool,axis=0)
    cheap=[]
    for last in (0,1):
        c,d=pair_table(unique,last)
        bound=np.zeros(len(p))
        for i in range(0,len(p),8192):
            rows=slice(i,i+8192)
            bound[rows]=(c+d[p[rows]]+d[q[rows]]).max(axis=1)
        cheap.append(bound)
    low=np.concatenate(cheap)-1e-7
    order=np.argsort(low,kind="stable")
    evaluated=offset=0
    incumbent=float("inf")
    while offset<len(order) and evaluated<limit and low[order[offset]]<incumbent:
        ix=order[offset:offset+min(32,limit-evaluated)]
        offset+=len(ix)
        idx=ix%len(p)
        a,b=s[p[idx]],t[p[idx]]
        c,d=s[q[idx]],t[q[idx]]
        j=np.arange(n)[None,:]
        bits=((a[:,None]<=j)&(j<b[:,None]))|((c[:,None]<=j)&(j<d[:,None]))
        bits^=(ix>=len(p))[:,None]
        f,extra,_=_ring_fields(basis,bits)
        incumbent=min(incumbent,float(f.min()))
        evaluated+=len(ix)
        # Every unvisited assignment retains its previous certificate. Tighten only unresolved rows.
        tail=order[offset:]
        tail=tail[low[tail]<incumbent]
        if not len(tail):
            break
        for last in (0,1):
            keep=tail[(tail>=len(p))==last]
            base,lookup=pair_table(np.unique(extra,axis=0),last)
            for i in range(0,len(keep),8192):
                slot=keep[i:i+8192]
                sel=slot-last*len(p)
                estimate=(base+lookup[p[sel]]+lookup[q[sel]]).max(axis=1)
                low[slot]=np.maximum(low[slot],estimate-1e-7)
        order[offset:offset+len(tail)]=tail[np.argsort(low[tail],kind="stable")]
        order=order[:offset+len(tail)]
    tail=low[order[offset:]]
    unresolved=int((tail<incumbent).sum())
    bound=min(incumbent,float(tail.min(initial=np.inf)))
    return [len(low),evaluated,unresolved,bound,incumbent]


def _switch_choices(n, start, count, size):
    """Lexicographic blocks of all count-subsets of a consecutive n-edge half."""
    from itertools import combinations, islice
    if not 0 <= count <= n or size <= 0:
        raise ValueError("Invalid switch partition or block size")
    if not count:
        yield np.empty((1,0),dtype=np.int16)
        return
    it=combinations(range(start,start+n),count)
    while block:=list(islice(it,size)):
        yield np.array(block,dtype=np.int16)


def _switch_floor(a,b,width):
    """Row minima over an ordered half. Each row may have its own minimizer."""
    # a is indexed by sign, position and row. The next transition sign alternates.
    lo=np.full((width+1,a.shape[2]),2**58,dtype=np.int64)
    lo[0]=0
    parity=(b+np.arange(width))%2
    for i in range(a.shape[1]):
        lo[1:]=np.minimum(lo[1:],lo[:-1]+a[parity,i])
    return lo[-1]


def _switch_sum(a,phase,s):
    out=np.zeros((len(s),a.shape[-1]),dtype=np.int64)
    for i in range(s.shape[1]):
        out+=a[(phase+i)%2,s[:,i]]
    return out


def _join_masks(small,indices):
    """Exact include-by-rank with outward binning. Only the empty mask excludes a combination."""
    n=len(small)
    group=max(1,(n+127)//128)
    tables=[]
    ids=np.arange(n)
    for j in indices:
        order=np.argsort(small[:,j],kind="stable")
        table=np.zeros((1+(n+group-1)//group,(n+7)//8),dtype=np.uint8)
        np.bitwise_or.at(table,(1+ids//group,order//8),(1<<(order%8)).astype(np.uint8))
        np.bitwise_or.accumulate(table,axis=0,out=table)
        tables.append((j,small[order,j],table))
    return group,tables


def _join_survivors(masks,large,lim):
    group,tables=masks
    keep=None
    for j,ordered,table in tables:
        count=np.searchsorted(ordered,lim[j]-large[:,j],side="right")
        bits=table[(count+group-1)//group]
        if keep is None:
            keep=bits
        else:
            keep&=bits
        if not np.any(keep):
            return
    # At most 256k pairs per expansion. Trailing bits have never been set.
    width=max(1,262144//(keep.shape[1]*8))
    for i in range(0,len(large),width):
        block=keep[i:i+width]
        if np.any(block):
            p,q=np.nonzero(np.unpackbits(block,axis=1,bitorder="little"))
            yield p+i,q


def _partition_check():
    """Compare a small full Cartesian product and the actual integer rank filter, including ties."""
    from math import comb
    rng=np.random.default_rng(781)
    weights=rng.integers(-12,12,(2,24,5))
    count=0
    for s in (0,1):
        for k in (0,2,4):
            x,=list(_switch_choices(24,0,k,11000))
            vals=_switch_sum(weights,s,x)
            if len(x)!=comb(24,k) or not np.array_equal(vals.min(axis=0),_switch_floor(weights,s,k)):
                raise ArithmeticError("Incorrect completion minimum")
            large=rng.integers(-20,20,(21,5))
            lim=np.arange(5)
            mask=_join_masks(vals,range(5))
            oracle=np.all(large[:,None,:]+vals[None,:,:]<=lim,axis=2)
            found=np.zeros_like(oracle)
            for i,j in _join_survivors(mask,large,lim):
                if np.any(found[i,j]) or len(set((i*len(vals)+j).tolist()))!=len(i):
                    raise ArithmeticError("Repeated rank-filter candidate")
                found[i,j]=np.all(large[i]+vals[j]<=lim,axis=1)
            if not np.array_equal(found,oracle):
                raise ArithmeticError("Incorrect rejection in the fixed-count join")
            count+=oracle.size
    return count


def _edge_prices(rows,last):
    if not np.isfinite(rows).all() or np.max(np.abs(rows))>1.e4:
        raise ArithmeticError("Unbounded witness coefficient")
    unit=10**8
    a=np.floor(rows*unit).astype(np.int64)-1
    x,u,v=np.split(a[:,1:],3,axis=1)
    suffix=np.cumsum(x[:,::-1],axis=1)[:,::-1]
    origin=a[:,0]+last*suffix[:,0]
    steps=np.stack(((suffix+u).T,(v-suffix).T))
    return origin,steps


def _ring_samples(basis,k,plan):
    """Use good measured schedules and deterministic same-layer centres to expose active rows."""
    from random import Random
    rng=Random(plan["sampling"])
    bits=[]
    for t in plan["anchors"]:
        bits.append(tuple(int(c=="B") for c in t))
    for i in range(768):
        switches=set(rng.sample(range(48),k))
        x=rng.randrange(2)
        word=[]
        for j in range(48):
            x^=int(j in switches)
            word.append(x)
        bits.append(tuple(word))
    y,bank,z=_ring_fields(basis,bits)
    bank=np.unique(bank,axis=0)
    # Greedy order affects time only. No selected row is treated as an upper bound.
    mask=(z@bank.T)>plan["target"]+2.e-6
    use=[]
    covered=np.zeros(len(y),dtype=bool)
    while len(use)<min(64,len(bank)):
        votes=mask[~covered].sum(axis=0)
        if not np.any(votes):
            if np.any(covered):
                covered[:]=False
                mask[:,use]=False
            else:
                break
            continue
        j=int(votes.argmax())
        if j in use:
            raise ArithmeticError("Duplicate critical row")
        use.append(j)
        covered|=mask[:,j]
    use.extend(j for j in range(len(bank)) if j not in use)
    bank=bank[use]
    if len(bank)<1 or np.max(z@bank.T-y[:,None])>1.e-7:
        raise ArithmeticError("Invalid critical assignment or active row")
    return bank,bits[-32:]


def _bracket_one(basis,oracle,plan,progress):
    """Exhaustive fixed-count exclusion by a meet in the middle. Each job has one geometry."""
    from math import comb,ceil
    from hashlib import sha256

    n,k,layout=48,plan["k"],plan["layout"]
    # The short half must fit the rank table in a single block. Larger layers
    # stay open at preflight. Reject unsupported calls before drawing any rows.
    short_limit=50_000
    if type(k) is not int or k not in (6,8,10) or comb(n//2,k//2)>short_limit:
        raise ValueError("Unsupported exclusion layer for a 48-edge split")
    tested=_partition_check()
    target=plan["target"]+1.e-6
    # A discarded pair has a downward-rounded witness strictly above target + numerical guard.
    limit=ceil((target+1.e-7)*1.e8)
    start=process_time_ns()
    bank,examples=_ring_samples(basis,k,plan)
    bank_digest=sha256(bank.astype("<f8").tobytes()).hexdigest()
    stats=dict(excluded=0,full=0,joined=0,masked=0,halves=0,checked=tested,
               cuts=len(bank),witness_digest=bank_digest,check_error=0.,worst_margin=None)
    total=comb(n,k)*len(plan["labels"])
    def finish(reason,tag=None,value=None):
        return stats|dict(denominator=total,remaining=total-stats["excluded"],status=reason,
                          candidate=tag,score=value,cpu_ns=process_time_ns()-start)
    certified=[]
    def record(u):
        if u is not None and (stats["worst_margin"] is None or stats["worst_margin"]>u):
            stats["worst_margin"]=float(u)
    for last in plan["labels"]:
        base,steps=_edge_prices(bank[:64],last)
        lim=limit-base
        # Price both signs independently of the orientation of a training example.
        for word in examples[:8]:
            edges=np.flatnonzero(np.asarray(word)!=np.roll(word,1))
            if len(edges)!=k:
                raise ValueError("Incorrect number of training switches")
            bits=np.asarray(word)^(word[-1]^last)
            y=oracle((layout,*bits.tolist()))
            costs=base+_switch_sum(steps,last,edges[None,:])[0]
            expected=bank[:64]@np.r_[1.,schedule_vector(bits)]
            err=float(np.max(np.abs(costs/1.e8-expected)))
            stats["check_error"]=max(stats["check_error"],err)
            if err>2.e-6 or np.max(costs/1.e8-expected)>1.e-9 or expected.max()>y+1.e-7:
                raise ArithmeticError("Switch decomposition changed the affine row")
        for j in range(k+1):
            progress("edge-partition",10000*stats["excluded"]//total,10000,unit="basis-points")
            sides=[(0,j,last),(24,k-j,(last+j)%2)]
            (i0,m,b0),(i1,h,b1)=sorted(sides,key=lambda r:r[1])
            na,nb=comb(24,m),comb(24,h)
            group=na*nb
            before=stats["excluded"]
            bmin=_switch_floor(steps[:,i1:i1+24],b1,h)
            # Generate every short half only once. The worst case has C(24,5) rows.
            small=next(_switch_choices(24,i0,m,short_limit))
            sa=_switch_sum(steps,b0,small)
            if (len(small)!=na or not np.array_equal(sa.min(axis=0),_switch_floor(steps[:,i0:i0+24],b0,m))):
                raise ArithmeticError("Half price changed after enumeration")
            keep=np.all(sa+bmin<=lim,axis=1)
            small,sa=small[keep],sa[keep]
            stats["excluded"]+=(na-len(small))*nb
            if not len(small):
                continue
            floor=sa.min(axis=0)
            masks=_join_masks(sa,range(min(32,len(lim))))
            batch=max(512,min(8192,2**21//((len(sa)+7)//8)))
            for large in _switch_choices(24,i1,h,batch):
                if process_time_ns()-start>plan["cpu_s"]*10**9:
                    return finish("open")
                lb=_switch_sum(steps,b1,large)
                keep=np.all(lb+floor<=lim,axis=1)
                batch_total=len(large)*len(small)
                stats["halves"]+=len(large)
                large,lb=large[keep],lb[keep]
                if len(large):
                    for p,q in _join_survivors(masks,lb,lim):
                        stats["masked"]+=len(p)
                        for r in range(len(lim)):
                            keep=lb[p,r]+sa[q,r]<=lim[r]
                            if not np.all(keep):
                                p,q=p[keep],q[keep]
                            if not len(p):
                                break
                        stats["joined"]+=len(p)
                        for idx in range(0,len(p),512):
                            if process_time_ns()-start>plan["cpu_s"]*10**9:
                                return finish("open")
                            a,b=p[idx:idx+512],q[idx:idx+512]
                            bits=np.zeros((len(a),n),dtype=np.uint8)
                            row=np.arange(len(a))[:,None]
                            bits[row,small[b]]=1
                            bits[row,large[a]]=1
                            bits=np.bitwise_xor.accumulate(bits,axis=1)^last
                            if np.any(bits[:,-1]!=last) or np.any(np.count_nonzero(
                                    bits!=np.roll(bits,1,axis=1),axis=1)!=k):
                                raise ArithmeticError("Wrong handoff count in joined pair")
                            # Extra witnesses only prune. Keep all other full evaluations in this proof bill.
                            while len(bits):
                                if len(bank)>64 or certified:
                                    delta=bits.astype(float)-np.roll(bits,1,axis=1)
                                    features=np.column_stack((np.ones(len(bits)),bits,np.maximum(delta,0.),np.maximum(-delta,0.)))
                                    others=np.vstack([bank[64:],*certified]) if certified else bank[64:]
                                    coefficients=np.floor(others*1.e8)-1.
                                    bits=bits[(features@coefficients.T).max(axis=1)<=limit]
                                if not len(bits):
                                    break
                                y,rows,_=_ring_fields(basis,bits[:32])
                                stats["full"]+=len(y)
                                record(y.min()-target)
                                for ix in np.flatnonzero(y<=target+1.e-7):
                                    policy=bits[ix].tolist()
                                    value=oracle((layout,*policy))
                                    if abs(float(y[ix])-value)>1.e-7:
                                        raise ArithmeticError("The direct score differs from the basis")
                                    if value<=target:
                                        return finish("feasible",layout+":"+"".join("AB"[x] for x in policy),value)
                                    return finish("open")
                                certified.append(np.unique(rows,axis=0))
                                if len(certified)>8:
                                    certified.pop(0)
                                bits=bits[len(y):]
                stats["excluded"]+=batch_total
            if stats["excluded"]-before!=group:
                raise ArithmeticError("Lost a partition of switch subsets")
    if stats["excluded"]!=total:
        raise ArithmeticError("Incomplete two-half partition")
    progress("edge-partition",10000,10000,unit="basis-points")
    return finish("excluded")


def certify_budget_threshold(oracle, controls, plan, progress):
    from types import SimpleNamespace
    vertices=[list(b) for b in controls["boundaries"]]
    which=[vertices.index(pt) for pt in ([0.,0.],[1.,-.25],[1.,1.])]
    tri=oracle.mappings[which]
    weights=np.array([[1.-r,r*(1.-q)/1.25,r*(q+.25)/1.25] for r,q in vertices])
    if min(weights.ravel())<0 or len(weights)!=25 or float(np.abs(weights@tri-oracle.mappings).max())>1e-18:
        raise ValueError("Incomplete affine hull")
    ports=SimpleNamespace(kernels=oracle.kernels,bins=oracle.bins,mappings=tri)
    basis=strain_basis(ports,plan["layout"],power_basis(oracle.trace,oracle.dt))
    return _bracket_one(basis,oracle,plan,progress)


def _local_rank(basis,rows,tag,k,seed,expected,bank):
    """Disjoint evaluation: neighbours of a released prefix point, with no changes to that front."""
    from random import Random
    words=tuple(int(x=="B") for x in tag.split(":")[1])
    n=len(words)
    check=evaluate_basis(basis,words)
    if abs(check-expected)>1.e-6:
        raise ArithmeticError("The stored neighbourhood centre changed")
    # Every proper circular interval toggles exactly two edges. Keep only
    # those toggling one transfer and one non-transfer, in both directions.
    bits=[]
    for left in range(n):
        for right in range(n):
            if (words[left]!=words[left-1]) == (words[right]!=words[right-1]):
                continue
            z=tuple(x^int((i-left)%n < (right-left)%n) for i,x in enumerate(words))
            bits.append(z)
    if len(bits)!=2*k*(n-k) or len(set(bits))!=len(bits) or len(bits)<128:
        raise ValueError("Missing fixed-count neighbours")
    admissible=[x for x in bits if x not in bank]
    chosen=Random(seed).sample(admissible,min(128,len(admissible)))
    if len(chosen)<20:
        raise ArithmeticError("Insufficient unseen neighbours")
    vals,_,z=_ring_fields(basis,chosen)
    estimated=np.maximum(0.,np.max(z@rows[:256].T,axis=1))
    if np.any(estimated>vals+1e-7):
        raise ArithmeticError("Local score below its witness")
    hits=len(set(np.argsort(vals,kind="stable")[:20]).intersection(np.argsort(estimated,kind="stable")[:20]))
    return [hits,round(float((estimated/vals).mean()),9),int(np.count_nonzero(vals<check-1e-7)),len(chosen)]


def diagnose_witnesses(oracle, controls, plan, progress):
    """Independent cuts, holdout scores and ex post bounds. No original search is advanced."""
    from hashlib import sha256
    from random import Random
    from types import SimpleNamespace
    from math import comb

    n=len(oracle.trace["releases_ms"])
    cap=oracle.cap
    levels=range(2,cap+1,2)
    vertices=[list(b) for b in controls["boundaries"]]
    which=[vertices.index(pt) for pt in ([0.,0.],[1.,-.25],[1.,1.])]
    tri=oracle.mappings[which]
    weights=np.array([[1.-r,r*(1.-q)/1.25,r*(q+.25)/1.25] for r,q in vertices])
    residual=float(np.abs(weights@tri-oracle.mappings).max())
    if min(weights.ravel())<0 or len(weights)!=25 or residual>1e-18:
        raise ValueError("Incorrect restraint hull for the physical worker")
    powers=power_basis(oracle.trace,oracle.dt)
    ports=SimpleNamespace(kernels=oracle.kernels,bins=oracle.bins,mappings=tri)
    layout_stats={}
    matched=[]
    clock=process_time_ns()
    for index,layout in enumerate(("interior","edge")):
        basis=strain_basis(ports,layout,powers)
        zero=min(evaluate_basis(basis,(label,)*n) for label in (0,1))
        two=_exact_two_layer(basis,n)
        err=0.
        layers,lower={},[zero,two]
        diagnostic=plan.get("near")
        prices,near={},{}
        for k in levels:
            progress("lower-bounds",index*len(levels)+k//2-1,2*len(levels),unit="layers")
            rng=Random(int(sha256((plan["prefix"]+layout+"/"+str(k)).encode()).hexdigest(),16))
            draws={}
            while len(draws)<384:
                switches=set(rng.sample(range(n),k))
                value=rng.randrange(2)
                z=[value]
                for j in range(1,n):
                    value^=int(j in switches)
                    z.append(value)
                draws[tuple(z)]=None
            bits=np.asarray(list(draws))
            if (np.count_nonzero(bits!=np.roll(bits,1,axis=1),axis=1)!=k).any():
                raise ValueError("Sample was assigned to a different ring layer")
            vals,rows,z=_ring_fields(basis,bits)
            y=vals[256:]
            for j in (0,255,256,383):
                err=max(err,abs(oracle((layout,*bits[j].tolist()))-vals[j]))
            estimates=np.maximum.accumulate(z[256:]@rows[:256].T,axis=1)
            estimates=np.maximum(estimates,0.)
            if np.any(estimates>y[:,None]+1e-7):
                raise ArithmeticError("Held-out response below its affine lower bound")
            truth=set(np.argsort(y,kind="stable")[:20])
            four=[]
            for count in plan["sizes"]:
                a=estimates[:,count-1]
                four.append([round(float((a/y).mean()),9),
                             len(truth.intersection(np.argsort(a,kind="stable")[:20])),
                             int(np.count_nonzero(a>plan["upper"][k//2]+1e-7))])
            layers[str(k)]=four
            if diagnostic:
                for level,score,tag in diagnostic:
                    if level==k and tag.split(":")[0]==layout:
                        seed=plan["prefix"]+"local/"+tag
                        near[str(k)]=_local_rank(basis,rows,tag,k,seed,score,set(list(draws)[:256]))
            if k>=4:
                active=np.unique(rows[:256],axis=0)
                details=[] if diagnostic else None
                bound=_layer_price(basis,active,k,details)
                if diagnostic:
                    prices[str(k)]=[len(active),details]
                if bound>vals.min()+1.e-7:
                    raise ArithmeticError("Dual price exceeds an observed feasible point")
                lower.append(bound)
                if k==4:
                    proof=_four_layer_interval(basis,active,plan["verify_limit"])
                    if proof[0]!=2*comb(n,4) or proof[4]+1e-7<bound:
                        raise ArithmeticError("Inconsistent four-transfer pricing")
        if layout=="interior" and plan["draw"]:
            policies=[[int(x=="B") for x in tag.split(":")[1]] for tag in plan["draw"]]
            matched=_ring_fields(basis,policies)[0].tolist()
        layout_stats[layout]=dict(zero=zero,two=two,four=proof,lower=lower,layers=layers,check_error=float(err))
        if diagnostic:
            layout_stats[layout].update(prices=prices,near=near)
        del basis
    progress("lower-bounds",2*len(levels),2*len(levels),unit="layers")
    return dict(layouts=layout_stats,map_error=residual,nominal=matched,cpu_ns=process_time_ns()-clock)
