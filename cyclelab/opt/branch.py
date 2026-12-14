from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction
from heapq import heappop, heappush, nsmallest
from math import comb, inf, isfinite, nextafter
from operator import index
from random import Random
from time import monotonic_ns, process_time_ns
import numpy as np
from scipy.fft import rfft
from cyclelab.opt.affine import power_basis
from cyclelab.opt.block_search import _two_switch_candidates, _warm_nodes
from cyclelab.opt.contract import candidate_id, task_compute_powers
from cyclelab.opt.implicit import _BOUND_PADDING_UE, _Neighborhood, _ROW_SCALE, _WEIGHT_SCALE, _conservative_price, _cyclic_span, _initial_node, _integer_row, _normal_weights, _price_fixed, _price_fixed_suffix, _relaxed_master, _row_arcs, _switch_count
from cyclelab.opt.mixed import _MIXTURE_SCALE, _mixed_replay, _mixture_weights, _pure_features
from cyclelab.opt.streamed import _design, _policy_vectors, _replay_peak_pairs, fixed_switch_search, peak_replay
from cyclelab.opt.witness import _WitnessRows
_TOLERANCE_UE = 1e-6
_RETENTION_ROWS = 128
_RETENTION_COLUMNS = 96
_NODE_COLUMNS = 24
_PAIRS_PER_SAMPLE = 4
_NODE_ROUNDS = 2
_HEURISTIC_REPLAYS_PER_NODE = 3


def build_pricing_groups(rows, weights):
    """Split nonzero integer LP masses without changing their combined row."""
    if not 1 <= len(rows) <= _RETENTION_ROWS:
        raise ValueError("Expected a bounded set of cyclic witness rows")
    width = len(rows[0])
    if not 7 <= width <= 193 or (width-1)%3 or any(len(row) != width for row in rows):
        raise ValueError("Expected one common cyclic witness width")
    masses = tuple(map(index, weights))
    if len(masses) != len(rows) or min(masses, default=0) < 0 or sum(masses) != _WEIGHT_SCALE:
        raise ValueError("Expected normalized integer LP simplex weights")
    active = sorted((i for i, mass in enumerate(masses) if mass), key=lambda i: (-masses[i], i))
    if len(active) < 2:
        return ()
    parts = ([], [])
    totals = [0, 0]
    for i in active:
        group = int(totals[0] > totals[1])
        parts[group].append(i)
        totals[group] += masses[i]
    groups = []
    for members, mass in zip(parts, totals, strict=True):
        coefficients = tuple(tuple(map(index, rows[i])) for i in members)
        numerator = tuple(sum(c*masses[i] for c, i in zip(column, members, strict=True))
                          for column in zip(*coefficients, strict=True))
        groups.append({"members": members, "weight": mass, "row": numerator})
    return tuple(groups)


def _nondominated(labels):
    result, best = {}, None
    for bucket, label in sorted(labels.items()):
        if best is None or label[0] < best:
            result[bucket] = label
            best = label[0]
    return result


def _pair_suffix(choices, first, cap, edges_a, edges_b, seam_a, seam_b, deadline):
    """Independent exact minima for both costs on every compatible continuation."""
    n = len(choices)
    cap = min(cap, n)
    tails = [{} for _ in choices]
    visits = 0
    for last in choices[-1]:
        arc = 2*last+first
        for used in range(min(n-1, cap-(last != first))+1):
            tails[-1][last, used] = seam_a[arc], seam_b[arc]
            visits += 1
    for task in range(n-2, -1, -1):
        if process_time_ns() >= deadline:
            return None, visits
        following = tails[task+1]
        for chip in choices[task]:
            for used in range(min(task, cap)+1):
                minimum = None
                for last in choices[task+1]:
                    rest = following.get((last, used+(chip != last)))
                    if rest is None:
                        continue
                    arc = 2*chip+last
                    a, b = edges_a[task][arc]+rest[0], edges_b[task][arc]+rest[1]
                    minimum = (a, b) if minimum is None else (min(a, minimum[0]), min(b, minimum[1]))
                if minimum is not None:
                    tails[task][chip, used] = minimum
                    visits += 1
    return tails, visits


def _pair_seed(mask, n, start_a, start_b, edges_a, edges_b, seam_a, seam_b, quantum, wa, wb):
    first = previous = (mask >> (n-1)) & 1
    a, b = start_a[first]//quantum, start_b[first]
    for task, (arc_a, arc_b) in enumerate(zip(edges_a, edges_b, strict=True), 1):
        chip = (mask >> (n-1-task)) & 1
        arc = 2*previous+chip
        a, b = a+arc_a[arc], b+arc_b[arc]
        previous = chip
    arc = 2*previous+first
    first_num, second_num = (a+seam_a[arc])*quantum, b+seam_b[arc]
    return max(first_num*wb, second_num*wa), mask, first_num, second_num


def _price_pair(groups, n, cap, fixed, values, quantum, max_labels, deadline, *, known_masks=None):
    """Minimize the maximum of the rounded first and exact second group costs."""
    a, b = (group["row"] for group in groups)
    wa, wb = (group["weight"] for group in groups)
    start_a, edges_a, seam_a = _row_arcs(a, n)
    start_b, edges_b, seam_b = _row_arcs(b, n)
    choices = [((int(bool(values & slot)),) if fixed & slot else (0, 1))
               for slot in (1 << (n-1-task) for task in range(n))]
    best, transitions, peak = None, 0, 0
    suffix_states = prefix_pruned = no_suffix = 0
    tails = None
    seed_upper = None

    if known_masks is not None:
        rounded_edges = tuple(tuple(cost//quantum for cost in arc) for arc in edges_a)
        rounded_seam = tuple(cost//quantum for cost in seam_a)
        best = min((_pair_seed(mask, n, start_a, start_b, rounded_edges, edges_b, rounded_seam, seam_b,
                               quantum, wa, wb) for mask in known_masks), default=None)
        seed_upper = best

    def result(status):
        row = {"status": status, "cost": best if status == "bounded" else None,
               "transitions": transitions, "peak_labels_per_layer": peak}
        if known_masks is not None:
            row.update(suffix_states=suffix_states, prefix_pruned=prefix_pruned, no_suffix=no_suffix,
                       seed_upper_numerator=None if seed_upper is None else seed_upper[0],
                       seed_upper_mask=None if seed_upper is None else seed_upper[1])
        return row

    for first in choices[0]:
        if process_time_ns() >= deadline:
            return result("cpu-budget")
        if known_masks is not None:
            tails, visited = _pair_suffix(choices, first, cap, rounded_edges, edges_b, rounded_seam, seam_b, deadline)
            suffix_states += visited
            if tails is None:
                return result("cpu-budget")
            initial_tail = tails[0].get((first, 0))
            if initial_tail is None:
                no_suffix += 1
                continue
            if best is not None and max((start_a[first]//quantum+initial_tail[0])*quantum*wb,
                                        (start_b[first]+initial_tail[1])*wa) > best[0]:
                prefix_pruned += 1
                continue
        states = {(first, 0): {start_a[first]//quantum: (start_b[first], first)}}
        peak = max(peak, 1)
        for task, (arc_a, arc_b) in enumerate(zip(edges_a, edges_b, strict=True), 1):
            following, count_labels = {}, 0
            for (prev, used), labels in states.items():
                for chip in choices[task]:
                    count = used+(chip != prev)
                    if count+(chip != first) > cap:
                        continue
                    arc = 2*prev+chip
                    delta_a, delta_b = arc_a[arc]//quantum, arc_b[arc]
                    rest = None
                    if tails is not None:
                        rest = tails[task].get((chip, count))
                        if rest is None:
                            no_suffix += len(labels)
                            continue
                    next_labels = following.setdefault((chip, count), {})
                    for bucket, (second, mask) in labels.items():
                        transitions += 1
                        if transitions % 64 == 0 and process_time_ns() >= deadline:
                            return result("cpu-budget")
                        new_bucket = bucket+delta_a
                        new_second = second+delta_b
                        if rest is not None and best is not None and max(
                                (new_bucket+rest[0])*quantum*wb, (new_second+rest[1])*wa) > best[0]:
                            prefix_pruned += 1
                            continue
                        prior = next_labels.get(new_bucket)
                        if prior is None:
                            if count_labels == max_labels:
                                peak = max(peak, count_labels)
                                return result("label-budget")
                            count_labels += 1
                        label = new_second, (mask << 1)|chip
                        if prior is None or label < prior:
                            next_labels[new_bucket] = label
            peak = max(peak, count_labels)
            for key, labels in following.items():
                if process_time_ns() >= deadline:
                    return result("cpu-budget")
                following[key] = _nondominated(labels)
            states = following
            if process_time_ns() >= deadline:
                return result("cpu-budget")
            if not states:
                break
        for (last, used), labels in states.items():
            if used+(last != first) > cap:
                continue
            arc = 2*last+first
            end_a, end_b = seam_a[arc]//quantum, seam_b[arc]
            for bucket, (second, mask) in labels.items():
                transitions += 1
                if transitions % 64 == 0 and process_time_ns() >= deadline:
                    return result("cpu-budget")
                first_num, second_num = (bucket+end_a)*quantum, second+end_b
                candidate = max(first_num*wb, second_num*wa), mask, first_num, second_num
                if best is None or candidate < best:
                    best = candidate
    if process_time_ns() >= deadline:
        return result("cpu-budget")
    return result("bounded" if best is not None else "infeasible")


def _pair_lower(numerator, denominator):
    exact = Fraction(numerator, denominator)-Fraction(str(_BOUND_PADDING_UE))
    rounded = float(exact)
    return max(0., nextafter(rounded, -inf) if Fraction(rounded) > exact else rounded)
_DENSE_COST_LIMIT = (1 << 61)-1
_DENSE_UNREACHED = 1 << 62


def _dense_quantum(spans, max_bins):
    """Smallest quantum satisfying the monotone ceiling bound on bucket width."""
    if 1+sum(span > 0 for span in spans) > max_bins:
        return None
    lo, hi = 1, max(1, max(spans, default=0))
    while lo < hi:
        step = (lo+hi)//2
        width = 1+sum((span+step-1)//step for span in spans)
        if width <= max_bins:
            hi = step
        else:
            lo = step+1
    return lo


def _dense_pair_price(groups, n, cap, fixed, values, max_bins, deadline):
    """Roll a minimum B price and feasible mask for each exact rounded A bucket."""
    a, b = (group["row"] for group in groups)
    wa, wb = (group["weight"] for group in groups)
    start_a, edges_a, seam_a = _row_arcs(a, n)
    start_b, edges_b, seam_b = _row_arcs(b, n)
    choices = [((int(bool(values & slot)),) if fixed & slot else (0, 1))
               for slot in (1 << (n-1-task) for task in range(n))]
    switch_rows = min(n, cap)+1
    quantum = bins = workspace = transitions = 0
    best = None

    def finish(status):
        return {"status": status, "cost": best if status == "bounded" else None,
                "quantum": quantum or None, "bins": bins, "workspace_bytes": workspace,
                "transitions": transitions}

    if process_time_ns() >= deadline:
        return finish("cpu-budget")
    # This also bounds B arc magnitudes. Adding any arc to the positive
    # sentinel in the vectorized kernel stays representable in int64.
    b_bound = sum(max(map(abs, arcs)) for arcs in (start_b, *edges_b, seam_b))
    if b_bound > _DENSE_COST_LIMIT:
        return finish("integer-overflow")
    domains = [tuple(arc[2*prev+chip] for prev in choices[task-1] for chip in choices[task])
               for task, arc in enumerate(edges_a, 1)]
    quantum = _dense_quantum(tuple(max(local)-min(local) for local in domains), max_bins)
    if quantum is None:
        return finish("bin-budget")
    origins = [min(local)//quantum for local in domains]
    spreads = [max(local)//quantum-origin for local, origin in zip(domains, origins, strict=True)]
    bins = 1+sum(spreads)
    if bins > max_bins:
        raise ArithmeticError("Rounded cyclic bucket width exceeds its ceiling bound")
    if process_time_ns() >= deadline:
        return finish("cpu-budget")

    shape = (2, 2, switch_rows, bins)
    costs = np.empty(shape, dtype=np.int64)
    masks = np.empty(shape, dtype=np.uint64)
    work_shape = (switch_rows, bins)
    trial_cost = np.empty(work_shape, dtype=np.int64)
    trial_mask = np.empty(work_shape, dtype=np.uint64)
    better = np.empty(work_shape, dtype=np.bool_)
    reached = np.empty(work_shape, dtype=np.bool_)
    workspace = sum(array.nbytes for array in (costs, masks, trial_cost, trial_mask, better, reached))

    for first in choices[0]:
        if process_time_ns() >= deadline:
            return finish("cpu-budget")
        layer, span = 0, 1
        origin = start_a[first]//quantum
        costs[layer, :, :1, :1] = _DENSE_UNREACHED
        costs[layer, first, 0, 0] = start_b[first]
        masks[layer, first, 0, 0] = first
        for task, (edge_a, edge_b, shift, spread) in enumerate(zip(edges_a, edges_b, origins, spreads, strict=True), 1):
            if process_time_ns() >= deadline:
                return finish("cpu-budget")
            target = 1-layer
            costs[target, :, :min(task+1, switch_rows), :span+spread] = _DENSE_UNREACHED
            for prev in choices[task-1]:
                for chip in choices[task]:
                    moved = int(prev != chip)
                    rows = min(task, switch_rows-moved-int(chip != first))
                    if rows <= 0:
                        continue
                    arc = 2*prev+chip
                    amount = edge_a[arc]//quantum-shift
                    source = costs[layer, prev, :rows, :span]
                    region = (target, chip, slice(moved, moved+rows), slice(amount, amount+span))
                    proposed, probe = trial_cost[:rows, :span], trial_mask[:rows, :span]
                    qualifies, finite = better[:rows, :span], reached[:rows, :span]
                    np.add(source, edge_b[arc], out=proposed)
                    np.less(proposed, costs[region], out=qualifies)
                    np.not_equal(source, _DENSE_UNREACHED, out=finite)
                    np.logical_and(qualifies, finite, out=qualifies)
                    np.copyto(costs[region], proposed, where=qualifies)
                    np.left_shift(masks[layer, prev, :rows, :span], np.uint64(1), out=probe, where=qualifies)
                    np.bitwise_or(probe, np.uint64(chip), out=probe, where=qualifies)
                    np.copyto(masks[region], probe, where=qualifies)
                    transitions += rows*span
            layer, span, origin = target, span+spread, origin+shift
        columns = np.arange(span)
        for last in choices[-1]:
            if process_time_ns() >= deadline:
                return finish("cpu-budget")
            rows = min(n, switch_rows-int(last != first))
            if rows <= 0:
                continue
            table = costs[layer, last, :rows, :span]
            used = table.argmin(axis=0)
            prices = table[used, columns]
            witnesses = masks[layer, last, used, columns]
            seam = 2*last+first
            offset = origin+seam_a[seam]//quantum
            for column, (price, mask) in enumerate(zip(prices, witnesses, strict=True)):
                if column % 64 == 0 and process_time_ns() >= deadline:
                    return finish("cpu-budget")
                if price == _DENSE_UNREACHED:
                    continue
                cost_a, cost_b = (offset+column)*quantum, int(price)+seam_b[seam]
                candidate = max(cost_a*wb, cost_b*wa), int(mask), cost_a, cost_b
                if best is None or candidate < best:
                    best = candidate
    if process_time_ns() >= deadline:
        return finish("cpu-budget")
    return finish("bounded" if best is not None else "infeasible")


def _pair_inputs(n, cap, fixed, values, max_labels, seconds):
    if (any(type(v) is not int for v in (n, cap, fixed, values, max_labels)) or not 2 <= n <= 64 or cap < 0
            or not 0 <= values <= fixed < 1 << n or values & ~fixed or not 1 <= max_labels <= 65_536
            or not isfinite(seconds) or seconds <= 0):
        raise ValueError("Invalid cyclic two-group domain or resource limit")


def _known_pair_masks(masks, n, cap, fixed, values):
    if len(masks) > 16:
        raise ValueError("Use at most sixteen candidate upper paths")
    masks = tuple(dict.fromkeys(map(index, masks)))
    if any(not 0 <= mask < 1 << n or mask & fixed != values or _switch_count(mask, n) > cap for mask in masks):
        raise ValueError("A two-group upper path does not belong to this cyclic subdomain")
    return masks


def _two_group_bound(rows, weights, n, cap, fixed, values, bin_width_ue, max_labels, seconds, known_masks):
    begin = process_time_ns()
    _pair_inputs(n, cap, fixed, values, max_labels, seconds)
    if not isfinite(bin_width_ue) or bin_width_ue <= 0:
        raise ValueError("Expected a positive first-group bin width")
    groups = build_pricing_groups(rows, weights)
    if not groups:
        return {"status": "single-positive-row", "lower_ue": None, "cpu_ns": process_time_ns()-begin}
    if not all(len(group["row"]) == 3*n+1 for group in groups):
        raise ValueError("A two-group witness has the wrong cyclic feature width")
    quantum = max(1, int(Fraction(float(bin_width_ue))*_ROW_SCALE*groups[0]["weight"]))
    deadline = begin+int(seconds*1e9)
    if known_masks is not None:
        known_masks = _known_pair_masks(known_masks, n, cap, fixed, values)
        if not known_masks:
            fill = values|(((1 << n)-1)^fixed)
            known_masks = tuple(mask for mask in dict.fromkeys((values, fill)) if _switch_count(mask, n) <= cap)
        attempts = []
        for step in (quantum, 2*quantum, 4*quantum):
            priced = _price_pair(groups, n, cap, fixed, values, step, max_labels, deadline, known_masks=known_masks)
            attempts.append({"quantum": step, **{key: item for key, item in priced.items() if key != "cost"}})
            if priced["status"] != "label-budget":
                break
        quantum = attempts[-1]["quantum"]
        metrics = {key: sum(a[key] for a in attempts) for key in ("transitions", "suffix_states", "prefix_pruned", "no_suffix")}
        priced = {**priced, **metrics, "peak_labels_per_layer": max(a["peak_labels_per_layer"] for a in attempts),
                  "strategy": "suffix-pruned", "known_masks": known_masks, "attempts": attempts}
    else:
        priced = _price_pair(groups, n, cap, fixed, values, quantum, max_labels, deadline)
    certificate = {**priced, "n": n, "cap": cap, "fixed": fixed, "values": values, "groups": groups,
                   "quantum": quantum, "max_labels": max_labels, "lower_ue": None,
                   "denominator": _ROW_SCALE*groups[0]["weight"]*groups[1]["weight"],
                   "quantization_loss_ue": (n+1)*(quantum-1)/(_ROW_SCALE*groups[0]["weight"]),
                   "cpu_ns": process_time_ns()-begin}
    if priced["status"] == "bounded":
        certificate["lower_ue"] = _pair_lower(priced["cost"][0], certificate["denominator"])
    return certificate


def two_group_bound(rows, weights, n, cap, *, fixed=0, values=0, bin_width_ue=.02,
                    max_labels=2048, seconds=.10):
    """Bound an integer subdomain using two groups of its original signed peak rows."""
    return _two_group_bound(rows, weights, n, cap, fixed, values, bin_width_ue, max_labels, seconds, None)


def adaptive_two_group_bound(rows, weights, n, cap, *, fixed=0, values=0, bin_width_ue=.02,
                             max_labels=2048, seconds=.10, known_masks=()):
    """Filter by exact suffix prices and coarsen at most twice under one time limit."""
    if known_masks is None:
        raise ValueError("Expected a sequence of upper paths")
    return _two_group_bound(rows, weights, n, cap, fixed, values, bin_width_ue, max_labels, seconds, known_masks)


def dense_two_group_bound(rows, weights, n, cap, *, fixed=0, values=0, max_bins=384, seconds=.10):
    """Finish integer pair pricing over a provably bounded first-group grid."""
    begin = process_time_ns()
    _pair_inputs(n, cap, fixed, values, max_bins, seconds)
    if max_bins > 512:
        raise ValueError("Use at most 512 dense first-group bins")
    groups = build_pricing_groups(rows, weights)
    if not groups:
        return {"status": "single-positive-row", "lower_ue": None, "cpu_ns": process_time_ns()-begin}
    if not all(len(group["row"]) == 3*n+1 for group in groups):
        raise ValueError("A two-group witness has the wrong cyclic feature width")
    priced = _dense_pair_price(groups, n, cap, fixed, values, max_bins, begin+int(seconds*1e9))
    denominator = _ROW_SCALE*groups[0]["weight"]*groups[1]["weight"]
    cost = priced["cost"]
    quantum = priced["quantum"]
    loss = ((n+1)*(quantum-1)/(_ROW_SCALE*groups[0]["weight"])) if quantum is not None else None
    return {**priced, "strategy": "dense", "n": n, "cap": cap, "fixed": fixed, "values": values, "groups": groups,
            "max_bins": max_bins, "denominator": denominator, "quantization_loss_ue": loss,
            "lower_ue": _pair_lower(cost[0], denominator) if cost is not None else None,
            "cpu_ns": process_time_ns()-begin}


def _identifier(layout, mask, n):
    return candidate_id(_design(layout, mask, n))


def _pin_pattern(fixed, values, n):
    return "".join(("B" if values & (1 << i) else "A") if fixed & (1 << i) else "-"
                   for i in range(n-1, -1, -1))


@dataclass(frozen=True, slots=True)
class _Node:
    layout: str
    path: int
    fixed: int = 0
    values: int = 0
    lower: float = 0.
    proof: int | None = None
    pair_proof: int | None = None


class _Model:
    """Maintain a bounded working set of exact sampled rows and compatible columns."""

    def __init__(self, oracle, layout, spectrum):
        self.layout = layout
        self.n = len(oracle.trace["releases_ms"])
        self.witnesses = _WitnessRows(oracle, layout, spectrum)
        self.rows, self.columns = OrderedDict(), OrderedDict()
        self.objective = np.empty((0, 3*self.n+1))
        self.rows_added = 0

    def remember_column(self, mask):
        if mask not in self.columns:
            self.columns[mask] = _pure_features(self.layout, mask, self.n)
        self.columns.move_to_end(mask)
        if len(self.columns) > _RETENTION_COLUMNS:
            self.columns.popitem(last=False)

    def separate(self, scores, extrema, vector, source, level=None):
        corners, peaks, troughs = extrema
        added = 0
        for b in np.argsort(-scores[:-1], kind="stable"):
            if added >= 2*_PAIRS_PER_SAMPLE or level is not None and scores[b] <= level+2*_BOUND_PADDING_UE:
                break
            boundary, corner = int(b), int(corners[b])
            first, last = sorted((int(peaks[b]), int(troughs[b])))
            key = (boundary, corner, first, last)
            if first == last or (*key, 1) in self.rows:
                continue
            row = self.witnesses.mappings[b] @ self.witnesses.port_difference((corner, first, last))
            if not np.isfinite(row).all() or abs(abs(row @ vector)-scores[b]) > _BOUND_PADDING_UE:
                raise ArithmeticError("A branch witness differs from the complete source waveform")
            for sign in (1, -1):
                self.rows[(*key, sign)] = (_integer_row(sign*row), source)
                added += 1
            while len(self.rows) > _RETENTION_ROWS:
                self.rows.popitem(last=False)
        self.rows_added += added
        if added:
            self.objective = np.asarray([record[0] for record in self.rows.values()], dtype=float)/_ROW_SCALE
        return added

    def support(self, node, fresh):
        masks = [fresh]
        for mask in reversed(self.columns):
            if mask != fresh and mask & node.fixed == node.values:
                masks.append(mask)
                if len(masks) == _NODE_COLUMNS:
                    break
        return masks, np.stack([self.columns[mask] for mask in masks])


class _Search:
    def __init__(self, oracle, start, seed, budget, seconds, begin, wall, pair_pricing=False,
                 adaptive_pair_pricing=False, dense_pair_pricing=False, dense_max_bins=384, shared_strata=False,
                 shared_strata_fallback=False, suffix_pricing=False):
        self.oracle, self.begin, self.wall = oracle, begin, wall
        self.layouts = tuple(oracle.kernels)
        self.n = len(oracle.trace["releases_ms"])
        self.cap = oracle.cap
        self.width = 3*self.n+1
        self.start, self.budget = start, budget
        self.deadline = None if seconds is None else begin+int(seconds*1e9)
        self.rng = Random(seed)
        self.observed = {layout: {} for layout in self.layouts}
        self.layout_best = {}
        self.history, self.proofs = [], []
        self.pair_pricing = pair_pricing or adaptive_pair_pricing or dense_pair_pricing
        self.adaptive_pair_pricing = adaptive_pair_pricing
        self.dense_pair_pricing = dense_pair_pricing
        self.dense_max_bins = dense_max_bins
        self.shared_strata = shared_strata
        self.shared_strata_fallback = shared_strata_fallback
        self.suffix_pricing = suffix_pricing
        self.pair_roots, self.pair_proofs = set(), []
        self.adaptive_pair_calls = []
        self.dense_pair_calls = []
        self.frontier, self.terminal = [], []
        self.best, self.upper = None, inf
        self.peak_replay = None
        self.counts, self.move_counts, self.clocks = Counter(), Counter(), Counter()
        self.models = {}
        self.zero_row = (0,)*self.width
        for layout in self.layouts:
            self.push(_Node(layout, 1))

    def push(self, node):
        heappush(self.frontier, (node.lower, node.fixed.bit_count(), node.layout, node.path, node))

    def cpu(self):
        return self.deadline is None or process_time_ns() < self.deadline

    def available(self):
        return len(self.history) < self.budget and self.cpu()

    def remaining(self):
        return .1 if self.deadline is None else max(0., min(.1, (self.deadline-process_time_ns())/1e9))

    def replay(self, node, method, lower=None, *, learn_below=None):
        layout, mask = node
        if mask in self.observed[layout]:
            raise ArithmeticError("Attempted a duplicate branch full replay")
        design = _design(layout, mask, self.n)
        at = process_time_ns()
        scores, extrema = (_replay_peak_pairs(self.oracle, design) if self.peak_replay is None
                           else self.peak_replay(design))
        self.clocks["full_replay"] += process_time_ns()-at
        value = float(scores[-1])
        if (not np.isfinite(scores).all() or value < 0
                or lower is not None and lower > value+_BOUND_PADDING_UE):
            raise ArithmeticError("A branch full replay disagrees with its witnessed lower bound")
        self.observed[layout][mask] = value
        if layout not in self.layout_best or value < self.observed[layout][self.layout_best[layout]]:
            self.layout_best[layout] = mask
        if value < self.upper:
            if method == "shared-stratum-price":
                self.counts["shared_stratum_improvements"] += 1
            self.best, self.upper = node, value
        self.move_counts[method] += 1
        replays = len(self.history)+1
        self.history.append({"replays": replays, "cpu_ns": process_time_ns()-self.begin,
                             "charged_full_ffts": replays+self.counts["mixed_fft_separations"],
                             "best_ue": self.upper, "candidate": candidate_id(design), "strain_ue": value})
        if self.models and self.cpu() and (learn_below is None or value < learn_below):
            self.learn(layout, mask, scores, extrema)
        return scores, extrema

    def learn(self, layout, mask, scores, extrema):
        at = process_time_ns()
        model = self.models[layout]
        model.remember_column(mask)
        source = {"kind": "pure", "candidate": _identifier(layout, mask, self.n)}
        self.counts["pure_witness_rows_added"] += model.separate(scores, extrema, model.columns[mask], source)
        self.clocks["witness"] += process_time_ns()-at

    def prepare(self, initial, source=None):
        at = process_time_ns()
        self.spectrum = rfft(power_basis(self.oracle.trace, self.oracle.dt), axis=1)
        self.models = {layout: _Model(self.oracle, layout, self.spectrum) for layout in self.layouts}
        self.neighborhood = _Neighborhood(self.n, self.cap, self.layouts)
        self.shifts = np.arange(self.n-1, -1, -1, dtype=np.int64).astype(np.uint64)
        self.clocks["preparation"] += process_time_ns()-at
        if initial is not None and self.cpu():
            self.learn(*(self.start if source is None else source), *initial)

    def warm(self):
        full = (1 << self.n)-1
        for mask in (0, full):
            for layout in self.layouts:
                if self.available() and mask not in self.observed[layout]:
                    self.replay((layout, mask), "constant-chip")
        if self.cap >= 2:
            for layout in self.layouts:
                if not self.available():
                    break
                at = process_time_ns()
                model = self.models[layout]
                masks, estimated = _two_switch_candidates(0, self.n, model.objective)
                rank = np.argsort(estimated, kind="stable")
                self.clocks["heuristic"] += process_time_ns()-at
                self.counts["heuristic_proxy_candidates"] += len(masks)
                replayed = 0
                for position in rank:
                    mask = int(masks[position])
                    if replayed >= 2 or not self.available():
                        break
                    if mask not in self.observed[layout]:
                        lower = max(float(estimated[position])-2*_BOUND_PADDING_UE, 0.)
                        self.replay((layout, mask), "low-switch", lower)
                        replayed += 1
        durations = np.broadcast_to(np.asarray(self.oracle.trace["compute_ms"], dtype=float), (self.n,))
        energy = durations*task_compute_powers(self.oracle.trace, self.n)
        if np.isfinite(energy).all() and np.all(energy > 0.):
            for node, method in _warm_nodes(self.oracle, self.start, self.layouts, energy, self.rng):
                if not self.available():
                    break
                if node[1] not in self.observed[node[0]] and _switch_count(node[1], self.n) <= self.cap:
                    self.replay(node, method)

    def warm_high_strata(self, seed, *, adaptive=False):
        started = process_time_ns()
        self.peak_replay = peak_replay(self.oracle)
        self.clocks["preparation"] += process_time_ns()-started

        def replay(layout, mask):
            self.replay((layout, mask), "high-stratum-warm", learn_below=self.upper)

        try:
            return fixed_switch_search(self.oracle, self.observed, replay, self.available, lambda: self.upper,
                                       begin=self.begin, deadline=self.deadline, first_nfe=len(self.history), seed=seed, adaptive=adaptive)
        finally:
            self.peak_replay = None

    def rank(self, proposals):
        at = process_time_ns()
        by_layout = {}
        for node, method in proposals:
            if node[1] not in self.observed[node[0]] and _switch_count(node[1], self.n) <= self.cap:
                by_layout.setdefault(node[0], {}).setdefault(node[1], method)
        ranked = []
        for layout, masks in by_layout.items():
            if not masks:
                continue
            rows = self.models[layout].objective
            vectors = _policy_vectors(np.fromiter(masks, dtype=np.uint64 if self.n <= 64 else object), self.shifts)
            raw = (rows @ vectors).max(axis=0) if len(rows) else np.zeros(len(masks))
            scores = np.maximum(raw-_BOUND_PADDING_UE, 0.)
            ranked.extend((float(score), layout, mask, method)
                          for score, (mask, method) in zip(scores, masks.items(), strict=True))
        self.counts["heuristic_proxy_candidates"] += len(ranked)
        self.clocks["heuristic"] += process_time_ns()-at
        return sorted(ranked)

    def heuristic(self, step):
        layout = self.best[0] if step % 4 != 3 else next(name for name in self.layouts if name != self.best[0])
        observed = self.observed[layout]
        center = self.layout_best.get(layout, self.start[1])
        elites = nsmallest(6, observed, key=lambda mask: (observed[mask], mask))
        if len(elites) > 1 and step % 7 == 6:
            center = self.rng.choice(elites)
        full = (1 << self.n)-1

        def proposals():
            yield from self.neighborhood.proposals((layout, center), self.rng)
            for _ in range(16):
                width = self.rng.randint(2, min(8, self.n))
                changed = sum(1 << task for task in self.rng.sample(range(self.n), width))
                yield (layout, center ^ changed), "multi-point"
                if elites:
                    span = _cyclic_span(self.rng.randrange(self.n), self.rng.randint(2, self.n), self.n)
                    donor = self.rng.choice(elites)
                    yield (layout, (center & (full ^ span)) | (donor & span)), "interval-insertion"
            for _ in range(8):
                yield (layout, self.neighborhood.random_policy(self.rng)), "random-ring"

        ranked = self.rank(proposals())
        if not ranked and self.available():
            ranked = self.rank(((name, self.neighborhood.random_policy(self.rng)), "random-ring")
                               for name in self.layouts for _ in range(32))
        if ranked and self.available():
            score, name, mask, method = ranked[0] if step % 6 != 5 else ranked[self.rng.randrange(min(4, len(ranked)))]
            self.replay((name, mask), method, score)
            return True
        return False

    def price(self, row, node, purpose, *, layer_prices=None):
        at = process_time_ns()
        if self.suffix_pricing and layer_prices is None:
            result, used = _price_fixed_suffix(row, self.n, self.cap, node.fixed, node.values)
            elapsed = process_time_ns()-at
            self.counts["suffix_pricing_calls" if used else "suffix_overflow_fallback"] += 1
            self.clocks["suffix_pricing"] += elapsed
            audit = f"suffix_audit_{purpose}"
            if used and self.counts[audit] < 3:
                started = process_time_ns()
                reference = _price_fixed(row, self.n, self.cap, node.fixed, node.values)
                self.clocks["suffix_audit_reference"] += process_time_ns()-started
                self.clocks["suffix_audit_vector"] += elapsed
                self.counts[audit] += 1
                self.counts["suffix_audited_calls"] += 1
                if result != reference:
                    raise ArithmeticError("The cyclic suffix table changed an exact price or tie-breaking path")
        else:
            result = _price_fixed(row, self.n, self.cap, node.fixed, node.values, layer_prices=layer_prices)
        self.clocks["pricing"] += process_time_ns()-at
        self.counts["pricing_calls"] += 1
        self.counts[purpose+"_pricing_calls"] += 1
        return result

    def add_stratum_proposals(self, node, priced, layers, suggestions):
        at = process_time_ns()
        finite = [price for price in layers.values() if price is not None]
        if not finite or min(finite) != priced:
            raise ArithmeticError("The switch strata do not partition the exact node price")
        self.counts["shared_stratum_pricings"] += 1
        self.counts["shared_stratum_paths"] += len(finite)
        observed = self.observed[node.layout]
        for (first, switches), pair in layers.items():
            if pair is None:
                continue
            cost, mask = pair
            if ((mask >> (self.n-1)) != first or _switch_count(mask, self.n) != switches
                    or mask & node.fixed != node.values):
                raise ArithmeticError("The node price returned a path outside its switch stratum")
            if _conservative_price(cost) >= self.upper-_TOLERANCE_UE:
                self.counts["shared_stratum_pruned"] += 1
            elif mask not in observed:
                key = node.layout, mask
                if key not in suggestions:
                    self.counts["shared_stratum_proposals"] += 1
                    suggestions[key] = "shared-stratum-price"
        self.clocks["shared_strata"] += process_time_ns()-at

    def record_price(self, node, price, mask, combination, weights, row_entries):
        lower = _conservative_price(price)
        if lower <= node.lower:
            return node
        self.proofs.append({
            "layout": node.layout, "path": node.path, "pin_pattern": _pin_pattern(node.fixed, node.values, self.n),
            "lower_ue": lower, "price_integer": price, "weighted_row_integer": combination.tolist(),
            "pricing_candidate": _identifier(node.layout, mask, self.n),
            "weights": [{"boundary": key[0], "corner": key[1], "first_sample": key[2], "last_sample": key[3],
                         "sign": key[4], "source": source, "weight_numerator": int(weights[i])}
                        for i, (key, (_, source)) in enumerate(row_entries) if weights[i]],
        })
        return replace(node, lower=lower, proof=len(self.proofs)-1, pair_proof=None)

    def price_groups(self, node, rows, weights, row_entries, scalar_mask, support):
        if node.fixed or node.layout in self.pair_roots:
            return node, None
        active = np.flatnonzero(weights)
        seconds = self.remaining()
        if len(active) < 2 or seconds <= .001:
            return node, None
        self.pair_roots.add(node.layout)
        at = process_time_ns()
        arguments = {"fixed": node.fixed, "values": node.values, "seconds": seconds}
        if self.dense_pair_pricing:
            proof = dense_two_group_bound(rows[active], weights[active], self.n, self.cap,
                                          max_bins=self.dense_max_bins, **arguments)
            fields = ("status", "quantum", "bins", "max_bins", "workspace_bytes", "transitions", "cpu_ns", "lower_ue")
            self.dense_pair_calls.append({"layout": node.layout, "scalar_lower_ue": node.lower,
                                          **{key: proof[key] for key in fields}})
        elif self.adaptive_pair_pricing:
            witnessed = self.layout_best.get(node.layout)
            upper_paths = (scalar_mask, *support[:6]) if witnessed is None else (witnessed, scalar_mask, *support[:6])
            proof = adaptive_two_group_bound(rows[active], weights[active], self.n, self.cap,
                                             known_masks=upper_paths, **arguments)
            self.counts["pair_pricing_attempts"] += len(proof["attempts"])
            self.counts["pair_pricing_prefix_pruned"] += proof["prefix_pruned"]
            self.counts["pair_pricing_suffix_states"] += proof["suffix_states"]
            self.adaptive_pair_calls.append({"layout": node.layout, "status": proof["status"],
                                             "attempts": proof["attempts"], "cpu_ns": proof["cpu_ns"]})
        else:
            proof = two_group_bound(rows[active], weights[active], self.n, self.cap, **arguments)
        self.clocks["pair_pricing"] += process_time_ns()-at
        self.counts["pair_pricing_calls"] += 1
        self.counts["pair_pricing_transitions"] += proof["transitions"]
        self.counts["pair_pricing_"+proof["status"]] += 1
        if proof["status"] == "infeasible":
            raise ArithmeticError("Integer pair pricing contradicted fixed-domain feasibility")
        if proof["status"] != "bounded":
            return node, None
        lower = proof["lower_ue"]
        proposal = proof["cost"][1] if self.adaptive_pair_pricing or self.dense_pair_pricing else None
        witnesses = []
        for i, original in enumerate(active):
            key, (_, source) = row_entries[original]
            witnesses.append({"row_index": i, "weight_numerator": int(weights[original]), "boundary": key[0],
                              "corner": key[1], "first_sample": key[2], "last_sample": key[3],
                              "sign": key[4], "source": source})
        self.pair_proofs.append({**proof, "layout": node.layout, "path": node.path,
                                 "scalar_lower_ue": node.lower,
                                 "pricing_candidate": _identifier(node.layout, proof["cost"][1], self.n),
                                 "witnesses": witnesses})
        if lower > node.lower:
            self.counts["pair_pricing_improved"] += 1
            node = replace(node, lower=lower, proof=None, pair_proof=len(self.pair_proofs)-1)
        return node, proposal

    def finish(self, node, reason, value=None, candidate=None):
        self.terminal.append((node, reason, value, candidate))
        self.counts[reason+"_nodes"] += 1

    def advance(self):
        if not self.frontier or not self.available():
            return False
        *_, node = heappop(self.frontier)
        self.counts["visited_nodes"] += 1
        if node.lower >= self.upper-_TOLERANCE_UE:
            self.finish(node, "pruned")
            return True
        feasible = self.price(self.zero_row, node, "feasibility")
        if feasible is None:
            self.finish(node, "infeasible")
            return True
        _, fresh = feasible
        if node.fixed.bit_count() == self.n:
            if fresh not in self.observed[node.layout]:
                if not self.available():
                    self.push(node)
                    return False
                self.replay((node.layout, fresh), "branch-leaf", node.lower)
            self.finish(node, "exhausted", self.observed[node.layout][fresh], _identifier(node.layout, fresh, self.n))
            return True

        model = self.models[node.layout]
        model.remember_column(fresh)
        fractional = None
        pair_proposal = None
        suggestions = {}
        stratum_suggestions = {} if self.shared_strata_fallback else suggestions
        for _ in range(_NODE_ROUNDS):
            if not self.cpu() or not model.rows:
                break
            row_entries = tuple(model.rows.items())
            integer = np.asarray([item[1][0] for item in row_entries], dtype=np.int64)
            policies, features = model.support(node, fresh)
            remaining = self.remaining()
            if remaining <= .001:
                break
            at = process_time_ns()
            result = _relaxed_master(integer/_ROW_SCALE, features, remaining)
            self.clocks["restricted_lp"] += process_time_ns()-at
            self.counts["master_calls"] += 1
            if result.x is None or result.status not in (0, 1) or not self.cpu():
                break
            marginal = getattr(getattr(result, "ineqlin", None), "marginals", None)
            added_column = False
            if marginal is not None and np.any(np.asarray(marginal) < 0):
                weights = _normal_weights(-np.asarray(marginal))
                combination = weights @ integer
                layers = ({(first, k): None for first in (0, 1) for k in range(0, min(self.cap, self.n)+1, 2)}
                          if self.shared_strata else None)
                priced = self.price(combination, node, "bound", layer_prices=layers)
                if priced is None:
                    raise ArithmeticError("Two exact pricing calls disagree on fixed-domain feasibility")
                cost, mask = priced
                node = self.record_price(node, cost, mask, combination, weights, row_entries)
                if self.pair_pricing and node.lower < self.upper-_TOLERANCE_UE:
                    node, proposal = self.price_groups(node, integer, weights, row_entries, mask, policies)
                    if proposal is not None:
                        pair_proposal = proposal
                if node.lower >= self.upper-_TOLERANCE_UE:
                    self.finish(node, "pruned")
                    return True
                suggestions[(node.layout, mask)] = "node-pricing"
                if layers is not None:
                    self.add_stratum_proposals(node, priced, layers, stratum_suggestions)
                added_column = mask not in policies
                model.remember_column(mask)
                fresh = mask
            if not self.cpu():
                break
            at = process_time_ns()
            probabilities = _mixture_weights(result.x[:-1])
            numerators = probabilities @ features
            vector = numerators/_MIXTURE_SCALE
            fractional = vector[1:self.n+1]
            scores, extrema = _mixed_replay(self.oracle, node.layout, self.spectrum, vector)
            self.counts["mixed_fft_separations"] += 1
            added_rows = model.separate(scores, extrema, vector,
                                        {"kind": "mixed", "path": node.path, "master": self.counts["master_calls"]},
                                        level=float(result.x[-1]))
            self.counts["mixed_witness_rows_added"] += added_rows
            self.clocks["mixed_separation"] += process_time_ns()-at
            suggestions[(node.layout, policies[int(probabilities.argmax())])] = "mixture-support"
            # Project the mixed occupancies by exact cap-aware cyclic pricing.
            if self.cpu():
                projected = self.price(np.r_[0, np.rint(1_000_000*(1.-2.*fractional)).astype(np.int64),
                                            np.zeros(2*self.n, dtype=np.int64)], node, "projection")
                if projected is not None:
                    suggestions[(node.layout, projected[1])] = "projected-mixture"
            if not added_column and not added_rows:
                break

        if pair_proposal is not None:
            suggestions.setdefault((node.layout, pair_proposal), "node-pair-pricing")
        if suggestions and self.available():
            ranked = self.rank(suggestions.items())
        else:
            ranked = []
        if self.shared_strata_fallback and stratum_suggestions and self.available():
            if not ranked or ranked[0][0] >= self.upper+_BOUND_PADDING_UE:
                self.counts["shared_stratum_fallbacks"] += 1
                ranked = self.rank(stratum_suggestions.items())
        if ranked and self.available():
            score, layout, mask, method = ranked[0]
            if score < self.upper+_BOUND_PADDING_UE:
                self.replay((layout, mask), method, score)
        if node.lower >= self.upper-_TOLERANCE_UE:
            self.finish(node, "pruned")
            return True
        if not self.cpu():
            self.push(node)
            return False

        free_tasks = [task for task in range(self.n) if not node.fixed & (1 << (self.n-1-task))]
        if fractional is not None:
            task = max(free_tasks, key=lambda i: (min(fractional[i], 1.-fractional[i]), -i))
        elif len(model.objective):
            influences = np.abs(model.objective[:, 1:self.n+1]).max(axis=0)
            task = max(free_tasks, key=lambda i: (influences[i], -i))
        else:
            task = free_tasks[0]
        slot = 1 << (self.n-1-task)
        for bit in (0, 1):
            child = replace(node, path=2*node.path+bit, fixed=node.fixed | slot, values=node.values | (slot if bit else 0))
            if child.lower >= self.upper-_TOLERANCE_UE:
                self.finish(child, "pruned")
            else:
                self.push(child)
        self.counts["branched_nodes"] += 1
        return True

    def bounds(self):
        layout_rows = []
        for layout in self.layouts:
            leaves = [(item[-1], "pending", None, None) for item in self.frontier if item[-1].layout == layout]
            leaves.extend(leaf for leaf in self.terminal if leaf[0].layout == layout)
            coverage = sum(1 << (self.n-node.fixed.bit_count()) for node, _, _, _ in leaves)
            if coverage != 1 << self.n:
                raise ArithmeticError("The retained branch leaves do not cover the complete binary layout")
            partitions = []
            for node, state, value, candidate in sorted(leaves, key=lambda item: item[0].path):
                floor = None if state == "infeasible" else value if state == "exhausted" else node.lower
                partitions.append({"path": node.path, "pins": _pin_pattern(node.fixed, node.values, self.n),
                                   "state": state, "lower_ue": floor, "pricing_proof": node.proof,
                                   "candidate": candidate})
                if node.pair_proof is not None:
                    partitions[-1]["pair_pricing_proof"] = node.pair_proof
            lower = min((p["lower_ue"] for p in partitions if p["lower_ue"] is not None), default=None)
            mask = self.layout_best.get(layout)
            upper = self.observed[layout].get(mask)
            if lower is not None and upper is not None and lower > upper+_BOUND_PADDING_UE:
                raise ArithmeticError("A partition lower bound exceeds a complete feasible replay")
            by_state = Counter(row["state"] for row in partitions)
            layout_rows.append({"layout": layout, "lower_ue": lower, "upper_ue": upper,
                                "candidate": _identifier(layout, mask, self.n) if mask is not None else None,
                                "partition": partitions, "partition_counts": dict(by_state), "covered_binary_patterns": coverage,
                                "feasible_count": 2*sum(comb(self.n, k) for k in range(0, min(self.n, self.cap)+1, 2))})
        lower = min(row["lower_ue"] for row in layout_rows if row["lower_ue"] is not None)
        return min(lower, self.upper), layout_rows


def _validate(oracle, *, max_tasks=64):
    n = len(oracle.trace["releases_ms"])
    if (len(oracle.kernels) != 2 or len(oracle.mappings) != 25 or not 2 <= n <= max_tasks
            or type(oracle.cap) is not int or oracle.cap < 0):
        raise ValueError("Expected two layouts and a bounded cyclic binary service domain")
    return n


def _verify_suffix_pricing():
    checked = 0
    for row in ((0,)*16, tuple((i*13)%11-5 for i in range(16)), (1 << 62,)+(0,)*15):
        for cap in (0, 2, 4):
            for fixed, values in ((0, 0), (17, 16)):
                reference = _price_fixed(row, 5, cap, fixed, values)
                actual, used = _price_fixed_suffix(row, 5, cap, fixed, values)
                if actual != reference or used != (row[0] != 1 << 62):
                    raise ArithmeticError("The suffix fixture changed a tied, pinned, or wide-integer price")
                checked += 1
    return checked


def solve(oracle, start, seed, budget, seconds, *, pair_pricing=False, adaptive_pair_pricing=False,
          dense_pair_pricing=False, dense_max_bins=384, shared_strata=False, shared_strata_fallback=False,
          suffix_pricing=False, high_bridge=False):
    """Run unique-replay primal search alongside a disjoint full-domain proof partition."""
    begin, wall = process_time_ns(), monotonic_ns()
    modes = pair_pricing, adaptive_pair_pricing, dense_pair_pricing
    n = _validate(oracle, max_tasks=64 if any(modes) else 192)
    if (type(budget) is not int or budget < 1 or any(type(mode) is not bool for mode in modes)
            or sum(modes) > 1 or type(dense_max_bins) is not int or not 1 <= dense_max_bins <= 512
            or shared_strata_fallback and not shared_strata
            or high_bridge and (not suffix_pricing or seconds is None or n <= 64)
            or seconds is not None and (not isfinite(seconds) or seconds <= 0)):
        raise ValueError("Expected a positive branch replay and CPU budget")
    initial = _initial_node(start, tuple(oracle.kernels), n)
    if _switch_count(initial[1], n) > oracle.cap:
        raise ValueError("The shared branch start violates the cyclic migration cap")
    engine = _Search(oracle, initial, seed, budget, seconds, begin, wall, pair_pricing, adaptive_pair_pricing,
                     dense_pair_pricing, dense_max_bins, shared_strata=shared_strata,
                     shared_strata_fallback=shared_strata_fallback, suffix_pricing=suffix_pricing)
    if suffix_pricing:
        engine.counts["suffix_fixture_checks"] = _verify_suffix_pricing()
    first = engine.replay(initial, "initial")
    max_domain = 4*sum(comb(n, k) for k in range(0, min(n, oracle.cap)+1, 2))
    high_work = None
    if engine.available():
        engine.prepare(first)
        engine.warm()
        if high_bridge and high_bridge != "adaptive" and engine.available():
            high_work = engine.warm_high_strata(seed ^ 0x53545241)
        step, empty = 0, 0
        while engine.available():
            if high_bridge == "adaptive" and high_work is None and process_time_ns()-begin >= 2_000_000_000:
                high_work = engine.warm_high_strata(seed ^ 0x53545241, adaptive=True)
            before = len(engine.history)
            changed = False
            if engine.frontier and (step % (_HEURISTIC_REPLAYS_PER_NODE+1) == 0 or empty):
                changed = engine.advance()
            if engine.available() and (step % (_HEURISTIC_REPLAYS_PER_NODE+1) != 0 or not engine.frontier):
                changed |= engine.heuristic(step)
            if not engine.frontier or not engine.cpu() or len(engine.history) == max_domain:
                break
            empty = empty+1 if before == len(engine.history) else 0
            if not changed and empty >= 6:
                break
            step += 1
    lower, layouts = engine.bounds()
    gap = engine.upper-lower
    if len(engine.history) >= budget:
        termination = "replay-budget"
    elif not engine.cpu():
        termination = "cpu-budget"
    elif len(engine.history) == max_domain:
        termination = "domain-exhausted"
    elif gap <= _TOLERANCE_UE:
        termination = "global-gap-closed"
    else:
        termination = "no-unvisited-proposal"
    scored = [row for row in engine.history if engine.deadline is None or row["cpu_ns"] <= engine.deadline-begin]
    best_scored = min(scored, key=lambda row: row["strain_ue"]) if scored else None
    result = {"candidate": _identifier(*engine.best, n), "best_ue": engine.upper,
            "start_candidate": engine.history[0]["candidate"], "start_ue": engine.history[0]["strain_ue"],
            "unique_replays": len(engine.history), "history": engine.history, "scored_history": scored,
            "scored_unique_replays": len(scored), "scored_candidate": best_scored["candidate"] if best_scored else None,
            "scored_best_ue": best_scored["strain_ue"] if best_scored else None,
            "lower_ue": lower, "upper_ue": engine.upper, "gap_ue": gap, "global_closed": gap <= _TOLERANCE_UE,
            "layouts": layouts, "pricing_proofs": engine.proofs, "feasible_count": max_domain,
            "branch_counts": dict(engine.counts), "frontier_nodes": len(engine.frontier),
            "pricing_calls": engine.counts["pricing_calls"], "mixed_fft_separations": engine.counts["mixed_fft_separations"],
            "charged_full_ffts": len(engine.history)+engine.counts["mixed_fft_separations"],
            "replays_by_move": dict(engine.move_counts), "cpu_by_phase_ns": dict(engine.clocks),
            "affine_padding_ue": _BOUND_PADDING_UE, "coefficient_scale": _ROW_SCALE, "weight_scale": _WEIGHT_SCALE,
            "certificate_tolerance_ue": _TOLERANCE_UE,
            "cpu_ns": process_time_ns()-begin, "elapsed_ns": monotonic_ns()-wall,
            "termination": termination, "replay_budget": budget, "cpu_seconds_limit": seconds, "seed": seed}
    if shared_strata:
        result["shared_strata"] = {"pricings": engine.counts["shared_stratum_pricings"],
                                  "paths": engine.counts["shared_stratum_paths"],
                                  "pruned": engine.counts["shared_stratum_pruned"],
                                  "proposals": engine.counts["shared_stratum_proposals"],
                                  "replays": engine.move_counts["shared-stratum-price"],
                                  "improvements": engine.counts["shared_stratum_improvements"],
                                  "cpu_ns": engine.clocks["shared_strata"]}
        if shared_strata_fallback:
            result["shared_strata"]["fallbacks"] = engine.counts["shared_stratum_fallbacks"]
    if suffix_pricing:
        result["suffix_pricing"] = {"calls": engine.counts["suffix_pricing_calls"], "fallbacks": engine.counts["suffix_overflow_fallback"],
                                    "audited": engine.counts["suffix_audited_calls"], "fixture_checks": engine.counts["suffix_fixture_checks"],
                                    "cpu_ns": engine.clocks["suffix_pricing"], "audit_vector_cpu_ns": engine.clocks["suffix_audit_vector"],
                                    "audit_reference_cpu_ns": engine.clocks["suffix_audit_reference"]}
    if high_bridge:
        result["high_bridge"] = high_work
    if any(modes):
        result["pair_pricing_proofs"] = engine.pair_proofs
    if adaptive_pair_pricing:
        result["adaptive_pair_calls"] = engine.adaptive_pair_calls
    if dense_pair_pricing:
        result["dense_pair_calls"] = engine.dense_pair_calls
    return result
