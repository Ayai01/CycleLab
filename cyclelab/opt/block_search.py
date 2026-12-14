from math import exp
from cyclelab.opt.affine import _two_switch_candidates


def _pack(bits):
    mask = 0
    for bit in bits:
        mask = (mask << 1) | bit
    return mask


def _balanced_ring(loads, runs, offset, first):
    """Alternate segments near equal cumulative compute-energy increments."""
    n = len(loads)
    bits = [0]*n
    mass, total = 0., sum(loads)
    for step in range(n):
        task = (offset+step) % n
        group = min(runs-1, int(runs*(mass+loads[task]*.5)/total))
        bits[task] = (first+group) % 2
        mass += loads[task]
    return _pack(bits)


def _hysteretic_ring(trace, loads, cap, offset, first, memory):
    """Place each task against the decayed imbalance, with a cyclic seam reserve."""
    n = len(loads)
    bits = [0]*n
    releases, period = trace["releases_ms"], trace["period_ms"]
    remaining = max(0, 2*(cap//2)-1)
    threshold = max(sum(loads)/(2*(remaining+1)), .75*sum(loads)/n)
    previous = (offset-1) % n
    imbalance, chip = 0., first
    for step in range(n):
        task = (offset+step) % n
        imbalance *= exp(-((releases[task]-releases[previous]) % period)/memory)
        sign = 1 if chip else -1
        if remaining and imbalance*sign > threshold:
            chip ^= 1
            sign = -sign
            remaining -= 1
        bits[task] = chip
        imbalance += sign*loads[task]
        previous = task
    return _pack(bits)


def _warm_nodes(oracle, start, layouts, loads, rng):
    n = len(loads)
    other = next(layout for layout in layouts if layout != start[0])
    yield (other, start[1]), "paired-layout"
    limit = min(n, oracle.cap)//2*2
    offset, polarity = rng.randrange(n), rng.randrange(2)
    balanced = sorted({2, min(4, limit), limit} - {0})
    for position, runs in enumerate(balanced):
        if runs <= limit:
            mask = _balanced_ring(loads, runs, (offset+position*n//3) % n, polarity ^ (position % 2))
            yield (layouts[position % 2], mask), "balanced-load"
    period = oracle.trace["period_ms"]
    for position, memory in enumerate((period/12., period/4., period/2.)):
        phase = (offset+(position+1)*n//3) % n
        mask = _hysteretic_ring(oracle.trace, loads, oracle.cap, phase, polarity ^ (position % 2), memory)
        yield (layouts[(position+1) % 2], mask), "thermal-hysteresis"
