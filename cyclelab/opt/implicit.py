from fractions import Fraction
from math import comb, gcd, inf, nextafter
from operator import index
import numpy as np
_RESTART_TRIALS = 16
_BOUND_PADDING_UE = 1e-6
_INTERVAL_PROPOSALS = 128
_EXCHANGE_PROPOSALS = 128


def _initial_node(start, layouts, n):
    if isinstance(start, str):
        layout, delimiter, chips = start.partition(":")
        if not delimiter or set(chips)-{"A", "B"}:
            raise ValueError("The initial candidate must be a layout and A/B schedule")
        bits = [int(chip == "B") for chip in chips]
    else:
        layout, *bits = start
    if layout not in layouts or len(bits) != n or any(bit not in (0, 1) for bit in bits):
        raise ValueError("The initial candidate is outside the fixed service contract")
    return layout, int("".join(str(int(bit)) for bit in bits), 2)


def _switch_count(mask, n):
    previous = (mask >> 1) | ((mask & 1) << (n-1))
    return (mask ^ previous).bit_count()


def _cyclic_span(first, length, n):
    span = (1 << length)-1
    return (span << first | span >> (n-first)) & ((1 << n)-1)


class _Neighborhood:
    """Draw bounded, length-stratified assignment moves on the fixed task ring."""

    def __init__(self, n, cap, layouts):
        self.n, self.cap, self.layouts = n, cap, layouts
        self.full = (1 << n)-1
        self.cyclic_steps = tuple(step for step in range(1, n) if gcd(step, n) == 1) or (1,)
        self.transitions = tuple(range(0, min(cap, n)+1, 2))
        self.transition_weights = tuple(comb(n, count) for count in self.transitions)

    def feasible(self, mask):
        return _switch_count(mask, self.n) <= self.cap

    def _sample_intervals(self, rng, lengths, limit):
        order = list(lengths)
        if not order:
            return
        rng.shuffle(order)
        step = rng.choice(self.cyclic_steps)
        offsets = [rng.randrange(self.n) for _ in order]
        for proposal in range(min(limit, len(order)*self.n)):
            lap, position = divmod(proposal, len(order))
            yield (offsets[position]+lap*step) % self.n, order[position]

    def proposals(self, node, rng):
        layout, mask = node
        for alternate in self.layouts:
            if alternate != layout:
                yield (alternate, mask), "layout"
        for first in range(self.n):
            yield (layout, mask ^ (1 << first)), "point"
        if self.n > 1:
            yield (layout, mask ^ self.full), "interval"
        for first, length in self._sample_intervals(rng, range(2, self.n), _INTERVAL_PROPOSALS-1):
            yield (layout, mask ^ _cyclic_span(first, length, self.n)), "interval"
        # Align each right segment with its partner, then flip the differing
        # bits in both segments. Distance in [length, n-length] keeps them disjoint.
        right_aligned = [(mask >> shift | mask << (self.n-shift)) & self.full for shift in range(self.n)]
        for first, length in self._sample_intervals(rng, range(1, self.n//2+1), _EXCHANGE_PROPOSALS):
            left = _cyclic_span(first, length, self.n)
            shift = rng.randint(length, self.n-length)
            difference = (mask ^ right_aligned[shift]) & left
            if difference:
                right = (difference << shift | difference >> (self.n-shift)) & self.full
                yield (layout, mask ^ difference ^ right), "exchange"

    def random_policy(self, rng):
        count = rng.choices(self.transitions, weights=self.transition_weights, k=1)[0]
        changes = set(rng.sample(range(self.n), count))
        chip = rng.randrange(2)
        mask = 0
        for position in range(self.n):
            chip ^= position in changes
            mask = (mask << 1) | chip
        return mask

    def restart_proposals(self, rng, best, layout_best):
        elites = [best, *layout_best.values()]
        for trial in range(_RESTART_TRIALS):
            if trial % 2:
                _, pivot = rng.choice(elites)
                width = rng.randint(1, min(self.n, 5))
                mask = pivot ^ sum(1 << i for i in rng.sample(range(self.n), width))
                yield (rng.choice(self.layouts), mask), "perturbation"
            else:
                yield (rng.choice(self.layouts), self.random_policy(rng)), "random-ring"
_ROW_SCALE = 1_000_000_000
_WEIGHT_SCALE = 1_000_000


def _integer_row(row):
    # Multiply the exact binary floating representation by the coefficient
    # scale before flooring. Every cyclic schedule feature is nonnegative.
    result = []
    for coefficient in row:
        numerator, denominator = float(coefficient).as_integer_ratio()
        result.append(numerator*_ROW_SCALE//denominator)
    if max(map(abs, result)) > np.iinfo(np.int64).max//_WEIGHT_SCALE:
        raise ArithmeticError("Witness coefficient is too large for exact integer pricing")
    return result


def _normal_weights(solution):
    positive = np.maximum(np.asarray(solution), 0.)
    if not np.isfinite(positive).all() or positive.sum() <= 0.:
        raise ArithmeticError("The restricted LP returned invalid convex weights")
    compact = np.floor(positive/positive.sum()*_WEIGHT_SCALE).astype(np.int64)
    compact[positive.argmax()] += _WEIGHT_SCALE-int(compact.sum())
    if np.any(compact < 0) or int(compact.sum()) != _WEIGHT_SCALE:
        raise ArithmeticError("Cannot normalize the pricing weights on the integer simplex")
    return compact


def _price_fixed(row, n, cap, fixed, values, *, layer_prices=None):
    """Exactly price every feasible cyclic path compatible with the fixed bits."""
    constant, *terms = map(int, row)
    bit, up, down = terms[:n], terms[n:2*n], terms[2*n:]
    choices = []
    for task in range(n):
        slot = 1 << (n-1-task)
        choices.append((int(bool(values & slot)),) if fixed & slot else (0, 1))
    result = None
    for first in choices[0]:
        states = {(first, 0): (bit[0]*first, first)}
        for task in range(1, n):
            following = {}
            for (previous, used), (cost, mask) in states.items():
                for chip in choices[task]:
                    moved = chip != previous
                    count = used+moved
                    if count+(chip != first) > cap:
                        continue
                    direction = (up[task] if chip else down[task]) if moved else 0
                    candidate = cost+bit[task]*chip+direction, (mask << 1) | chip
                    key = chip, count
                    if key not in following or candidate < following[key]:
                        following[key] = candidate
            states = following
            if not states:
                break
        for (last, used), (cost, mask) in states.items():
            switches = used+(last != first)
            if switches <= cap:
                seam = (up[0] if first else down[0]) if last != first else 0
                candidate = constant+cost+seam, mask
                if layer_prices is not None:
                    key = first, switches
                    previous = layer_prices[key]
                    if previous is None or candidate < previous:
                        layer_prices[key] = candidate
                if result is None or candidate < result:
                    result = candidate
    return result


def _price_fixed_suffix(row, n, cap, fixed, values):
    """Price a capped cyclic path exactly with an integer suffix cost table."""
    constant, *terms = map(int, row)
    bit, up, down = terms[:n], terms[n:2*n], terms[2*n:]
    infinity = 1 << 62
    finite_limit = infinity//2
    magnitude = (abs(constant)+abs(bit[0])+max(abs(up[0]), abs(down[0]))
                 + sum(max(abs(bit[i]), abs(bit[i]+up[i]), abs(down[i])) for i in range(1, n)))
    if magnitude >= finite_limit:
        return _price_fixed(row, n, cap, fixed, values), False

    cap = min(cap, n)
    choices = _layer_choices(n, fixed, values)
    suffix = np.empty((n+1, 2, cap+1), dtype=np.int64)
    result = None
    for first in choices[0]:
        suffix[-1].fill(infinity)
        suffix[-1, first].fill(0)
        suffix[-1, 1-first, 1:].fill(up[0] if first else down[0])
        for task in range(n-1, 0, -1):
            current, following = suffix[task], suffix[task+1]
            current.fill(infinity)
            if 0 in choices[task]:
                current[0] = following[0]
                current[1, 1:] = following[0, :-1]+down[task]
            if 1 in choices[task]:
                np.minimum(current[1], following[1]+bit[task], out=current[1])
                np.minimum(current[0, 1:], following[1, :-1]+(bit[task]+up[task]), out=current[0, 1:])

        future = int(suffix[1, first, cap])
        if future >= finite_limit:
            continue
        cost = constant+bit[0]*first+future
        if result is not None and cost >= result[0]:
            continue  # The smaller first chip wins every equal-cost tie.
        mask, previous, remaining = first, first, cap
        for task in range(1, n):
            price = int(suffix[task, previous, remaining])
            for chip in choices[task]:
                moved = chip != previous
                if moved and remaining == 0:
                    continue
                transition = (up[task] if chip else down[task]) if moved else 0
                if bit[task]*chip+transition+int(suffix[task+1, chip, remaining-moved]) == price:
                    mask, previous, remaining = (mask << 1)|chip, chip, remaining-moved
                    break
            else:
                raise ArithmeticError("A cyclic suffix price has no exact reconstruction")
        result = cost, mask
    return result, True


def _row_arcs(row, n):
    constant, *terms = row
    bit, up, down = terms[:n], terms[n:2*n], terms[2*n:]
    initial = constant, constant+bit[0]
    edges = tuple((0, bit[i]+up[i], down[i], bit[i]) for i in range(1, n))
    return initial, edges, (0, up[0], down[0], 0)


def _layer_domain(row, n, cap, fixed, values, allowed_arcs):
    n, cap, fixed, values = map(index, (n, cap, fixed, values))
    if not 1 <= n <= 64 or cap < 0 or not 0 <= values <= fixed < 1 << n or values & ~fixed:
        raise ValueError("Invalid cyclic layer domain or pinned task bits")
    if len(row) != 3*n+1:
        raise ValueError("Expected an integer row in (1, x, up, down) order")
    coefficients = tuple(map(index, row))
    arcs = None
    if allowed_arcs is not None:
        if len(allowed_arcs) != n:
            raise ValueError("Expected an allowed-arc mask at each task, starting at the seam")
        arcs = tuple(map(index, allowed_arcs))
        if any(not 0 <= mask <= 15 for mask in arcs):
            raise ValueError("An allowed-arc mask has bits outside the four directed arcs")
    return coefficients, n, min(n, cap), fixed, values, arcs


def _layer_choices(n, fixed, values):
    return [(int(bool(values & slot)),) if fixed & slot else (0, 1)
            for slot in (1 << (n-1-task) for task in range(n))]


def _price_restricted_layers(row, n, cap, fixed, values, arcs, center, radius, minimum, layers):
    initial, costs, seam = _row_arcs(row, n)
    choices = _layer_choices(n, fixed, values)
    reference = None if center is None else tuple((center >> (n-1-task)) & 1 for task in range(n))
    for first in choices[0]:
        distance = int(reference is not None and first != reference[0])
        if distance > radius or distance+n-1 < minimum:
            continue
        states = {(first, 0, distance): (initial[first], first)}
        for task, edge in enumerate(costs, 1):
            following = {}
            for (previous, used, count), (cost, mask) in states.items():
                for chip in choices[task]:
                    arc = 2*previous+chip
                    switches = used+(previous != chip)
                    if not arcs[task] & (1 << arc) or switches+(chip != first) > cap:
                        continue
                    distance = count+(reference is not None and chip != reference[task])
                    if distance > radius or distance+n-1-task < minimum:
                        continue
                    key = chip, switches, distance
                    candidate = cost+edge[arc], (mask << 1)|chip
                    previous_best = following.get(key)
                    if previous_best is None or candidate < previous_best:
                        following[key] = candidate
            states = following
            if not states:
                break
        for (last, used, _), (cost, mask) in states.items():
            switches = used+(last != first)
            wrap = 2*last+first
            if switches <= cap and arcs[0] & (1 << wrap):
                key = first, switches
                candidate = cost+seam[wrap], mask
                previous_best = layers[key]
                if previous_best is None or candidate < previous_best:
                    layers[key] = candidate


def price_switch_layers(row, n, cap, *, fixed=0, values=0, first=None, allowed_arcs=None,
                        center=None, radius=None, min_hamming=1):
    """Exact prices by (first chip, cyclic switches), with None for empty layers.

    Masks put task zero at the high bit. At task i, allowed_arcs[i] uses bit
    2*previous+chip, with i=0 denoting the cyclic seam. A supplied center and
    radius restrict the path to min_hamming <= Hamming distance <= radius.
    """
    row, n, cap, fixed, values, arcs = _layer_domain(row, n, cap, fixed, values, allowed_arcs)
    if first is not None:
        first = index(first)
        if first not in (0, 1):
            raise ValueError("The first chip must be A (0) or B (1)")
    if (center is None) != (radius is None):
        raise ValueError("Specify both a Hamming center and a radius")
    if center is None:
        maximum, minimum = 0, 0
    else:
        center, maximum, minimum = map(index, (center, radius, min_hamming))
        if not 0 <= center < 1 << n or maximum < 0 or minimum < 0:
            raise ValueError("Invalid Hamming center or distance limits")
        maximum = min(n, maximum)
    starts = (0, 1) if first is None else (first,)
    layers = {(chip, switches): None for chip in starts for switches in range(0, cap+1, 2)}
    if minimum > maximum:
        return layers
    if first is not None:
        high = 1 << (n-1)
        if fixed & high and bool(values & high) != first:
            return layers
        fixed |= high
        values |= first*high
    if arcs is None and center is None:
        _price_fixed(row, n, cap, fixed, values, layer_prices=layers)
    else:
        _price_restricted_layers(row, n, cap, fixed, values, arcs if arcs is not None else (15,)*n,
                                 center, maximum, minimum, layers)
    return layers


def _relaxed_master(rows, features, seconds):
    from warnings import catch_warnings, filterwarnings

    from scipy.optimize import linprog

    rows_by_policy = rows @ features.T
    matrix = np.column_stack((rows_by_policy, -np.ones(len(rows))))
    simplex = np.r_[np.ones(len(features)), 0.][None, :]
    objective = np.r_[np.zeros(len(features)), 1.]
    options = {"threads": 1}
    if seconds is not None:
        options["time_limit"] = seconds
    with catch_warnings():
        filterwarnings("ignore", message="Unrecognized options detected:.*")
        return linprog(objective, A_ub=matrix, b_ub=np.zeros(len(rows)), A_eq=simplex, b_eq=[1.],
                       bounds=(0., None), method="highs", options=options)


def _conservative_price(integer_value):
    exact = Fraction(integer_value, _ROW_SCALE*_WEIGHT_SCALE)-Fraction(1, 1_000_000)
    rounded = float(exact)
    if Fraction(rounded) > exact:
        rounded = nextafter(rounded, -inf)
    return max(0., rounded)
