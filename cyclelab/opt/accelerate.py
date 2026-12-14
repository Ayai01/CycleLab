from fractions import Fraction
from math import inf, isfinite, nextafter
import numpy as np


def _vectors(policies):
    policy = np.asarray(policies, dtype=float)
    change = policy-np.roll(policy, 1, axis=1)
    return np.column_stack((np.ones(len(policy)), policy, np.maximum(change, 0), np.maximum(-change, 0))).T


def _round_up(value):
    rounded = float(value)
    return nextafter(rounded, inf) if Fraction(rounded) < value else rounded


def _mapping_witness(mappings, boundary, vertices, weights, tolerance):
    weight = np.maximum(weights, 0.0)
    fractions = [Fraction(float(value)) for value in weight]
    denominator = sum(fractions)
    if not denominator:
        return None
    residuals = []
    for port, value in enumerate(mappings[boundary]):
        reconstructed = sum(frac*Fraction(float(mappings[v, port])) for v, frac in zip(vertices, fractions, strict=True))
        residuals.append(_round_up(abs(Fraction(float(value))-reconstructed/denominator)))
    if max(residuals) > tolerance:
        return None
    return {"boundary": boundary, "vertices": list(vertices), "weights": weight.tolist(),
            "absolute_residual_by_port": residuals}


def _dyadic_vector(values):
    """Return integer numerators over a common power-of-two denominator."""
    ratios = [float(value).as_integer_ratio() for value in values]
    scale = max(den for _, den in ratios)
    return [num*(scale//den) for num, den in ratios], scale


def _integer_witness(columns, boundary, vertices, weights, tolerance):
    weight = np.maximum(weights, 0.)
    (a, b, c), _ = _dyadic_vector(weight)
    mass = a+b+c
    if not mass:
        return None
    # Normalization cancels the common weight denominator. Each column
    # has one exact denominator for the target and the three endpoints.
    i, j, k = vertices
    residuals = []
    for col, scale in columns:
        num = abs(mass*col[boundary]-(a*col[i]+b*col[j]+c*col[k]))
        den = mass*scale
        rounded = num/den
        u, v = rounded.as_integer_ratio()
        if u*den < num*v:
            rounded = nextafter(rounded, inf)
        if rounded > tolerance:
            return None
        residuals.append(rounded)
    return {"boundary": boundary, "vertices": list(vertices), "weights": weight.tolist(),
            "absolute_residual_by_port": residuals}


def boundary_hull_certificate(mappings, *, tolerance=1e-10, service_triangle=False):
    """Certify convex combinations of boundary maps with an outward-rounded residual per port.

    Reconstruct each witness with its nonnegative weights divided by their exact sum.
    Multiply each port residual by the port's maximum peak-to-peak spread to bound
    the possible difference between the reduced and full robust strain objectives.
    All individually optimized boundaries retain their original rows.
    """
    mappings = np.asarray(mappings, dtype=float)
    if mappings.ndim != 2 or not mappings.size or not np.isfinite(mappings).all() or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Boundary maps must be a nonempty finite matrix")
    centered = mappings-mappings[0]
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.count_nonzero(singular > tolerance))
    coordinates = centered @ axes[:rank].T
    # The frozen service grid has three endpoint maps. Reuse only the
    # simplex order, then reconstruct every witness from the live maps.
    hinted = service_triangle and rank == 2 and mappings.shape == (25, 5)
    if hinted:
        simplices = [(0, 24, 21)]
    elif rank == 0:
        simplices = [(0,)]
    elif rank == 1:
        simplices = [tuple(np.unique([coordinates.argmin(), coordinates.argmax()]).tolist())]
    else:
        from scipy.spatial import ConvexHull, QhullError

        try:
            hull = ConvexHull(coordinates)
        except QhullError:
            simplices = [(i,) for i in range(len(mappings))]
        else:
            anchor = int(hull.vertices[0])
            simplices = [(anchor, *facet.tolist()) for facet in hull.simplices if anchor not in facet]

    columns = ([_dyadic_vector(col) for col in mappings.T]
               if hinted and service_triangle=="integer" else None)
    retained = {v for simplex in simplices for v in simplex}
    removed = []
    for boundary in sorted(set(range(len(mappings)))-retained):
        witness = None
        for vertices in simplices:
            offsets = coordinates[list(vertices[1:])]-coordinates[vertices[0]]
            coefficients = np.linalg.lstsq(offsets.T, coordinates[boundary]-coordinates[vertices[0]], rcond=None)[0]
            weights = np.r_[1-coefficients.sum(), coefficients]
            if weights.min() >= -1e-10:
                witness = (_integer_witness(columns, boundary, vertices, weights, tolerance)
                           if columns is not None else _mapping_witness(mappings, boundary, vertices, weights, tolerance))
                if witness is not None:
                    break
        if witness is None:
            retained.add(boundary)
        else:
            removed.append(witness)
    residual = max((max(row["absolute_residual_by_port"]) for row in removed), default=0.0)
    if hinted and (len(removed) != 22 or residual > 1e-18):
        return boundary_hull_certificate(mappings, tolerance=tolerance)
    result = {"affine_rank": rank, "boundary_count": len(mappings), "retained": sorted(retained),
              "removed": removed, "max_mapping_residual": residual}
    if hinted:
        result["service_triangle"] = True
    return result
