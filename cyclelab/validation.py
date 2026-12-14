def inverted_generational_distance_plus(front, reference):
    """IGD+ for two normalized minimization objectives and a frozen reference."""
    import numpy as np

    obtained, target = (np.asarray(points, dtype=float) for points in (front, reference))
    if any(points.ndim != 2 or points.shape[1] != 2 or not len(points)
           or not np.isfinite(points).all() for points in (obtained, target)):
        raise ValueError("IGD+ needs nonempty, finite two-objective fronts")
    shortfall = np.maximum(obtained[:, None, :]-target[None, :, :], 0.)
    return float(np.linalg.norm(shortfall, axis=2).min(axis=0).mean())


def _sign_flip_probability(values):
    """Count flips whose loss from the observed sum is at most 1e-12."""
    from bisect import bisect_right

    # Binary floats have power-of-two denominators. Compare twice the sum of
    # flipped effects with the tolerance using integers, including the empty set.
    ratios = [float(x).as_integer_ratio() for x in values]
    num, den = (1e-12).as_integer_ratio()
    scale = max(den, *(d for _, d in ratios))
    limit = num * (scale // den)
    costs = [2 * x * (scale // d) for x, d in ratios]

    def sums(items):
        totals = [0]
        for item in items:
            totals += [total + item for total in totals]
        return totals

    middle = len(costs) // 2
    right = sorted(sums(costs[middle:]))
    count = sum(bisect_right(right, limit - left) for left in sums(costs[:middle]))
    return count / (1 << len(costs))
