import math
import numpy as np
R = 8.31446261815324
RATE = .002
CYCLE = 20


def loop_metrics(strain, up, down):
    return {"positive_peak_MPa": float(max(up.max(), down.max())), "negative_peak_MPa": float(min(up.min(), down.min())),
            "work_kJ_m3": float(np.trapezoid(up - down, strain) * 1000)}


def stress_root(load, k, a, n):
    if not load:
        return 0.
    target = abs(load) / 30
    high = min(target / k, (target / a)**(1 / n)) if a else target / k
    estimate = high
    for _ in range(14):
        positive = estimate**(n - 1)
        residual = estimate * (k + a * positive) - target
        if abs(residual) <= max(1e-13, target * 1e-10):
            break
        estimate -= residual / (k + a * n * positive)
    return math.copysign(30 * estimate, load)


def unpack(x, transient):
    E, rate, n = (math.exp(x[0]), math.exp(x[1]), x[2])
    compliance, tau = (math.exp(x[3]), math.exp(x[4])) if transient else (0., 1.)
    return E, rate, n, compliance, tau


def simulate(x, amplitude, transient, steps):
    """Implicit midpoint within each ramp, with actual endpoint stresses at reversal."""
    modulus, rate, exponent, compliance, tau = unpack(x, transient)
    step = 2 * amplitude / steps
    dt = step / RATE
    flow = dt * rate
    z = dt / (2 * tau)
    retain = 1 / (1 + z)
    mobility = compliance * z * retain
    k = 1 + modulus * mobility
    a = modulus * flow / 60
    rise = np.linspace(-amplitude, amplitude, steps + 1)
    up = rise.tolist()
    down = up[::-1]
    steady, primary = 0., 0.

    def advance(strains, increment):
        nonlocal steady, primary
        half_increment = increment / 2
        stresses = [modulus * (strains[0] - (steady + primary))]
        for end in strains[1:]:
            middle = end - half_increment
            load = modulus * (middle - steady - retain * primary)
            stress = stress_root(load, k, a, exponent)
            steady += math.copysign(flow * (abs(stress) / 30)**exponent, stress)
            primary = (2 * retain - 1) * primary + 2 * mobility * stress
            stresses.append(modulus * (end - (steady + primary)))
        return np.asarray(stresses)

    advance(up[steps // 2:], step)
    for _ in range(CYCLE):
        unloading = advance(down, -step)
        loading = advance(up, step)
    return rise, loading, unloading[::-1]


def prediction(curve, x, transient, steps):
    observed = np.asarray(curve["points_strain_loading_unloading"])
    grid, up, down = simulate(x, float(observed[-1, 0]), transient, steps)
    stress = np.column_stack([np.interp(observed[:, 0], grid, branch) for branch in (up, down)])
    return stress, loop_metrics(grid, up, down)
