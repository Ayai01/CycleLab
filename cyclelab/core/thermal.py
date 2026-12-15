import math
from dataclasses import dataclass
from operator import index
import numpy as np
from scipy.fft import rfft
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu


def interpolate(points, step, nx, ny):
    coords = np.clip(np.array(points) / step - .5, 0, [nx - 1, ny - 1])
    base = np.minimum(coords.astype(int), [nx - 2, ny - 2])
    f = coords - base
    weights = np.zeros((len(coords), nx * ny))
    for x in (0, 1):
        for y in (0, 1):
            index = (base[:, 1] + y) * nx + base[:, 0] + x
            weights[np.arange(len(coords)), index] = (f[:, 0] if x else 1 - f[:, 0]) * (f[:, 1] if y else 1 - f[:, 1])
    return weights


def slip_weights(width_mm, inset_mm, Si, section, material, fraction, segments=96):
    dz = np.array(section["post_stack_um"]) * 1e-6
    G = [material[m][0] * 1e6 / (2 * (1 + material[m][1])) for m in ("cu", "ni", "imc", "snag")]
    E = Si[0] * 1e6
    top, base = section["die_thickness_um"] * 1e-6, section["carrier_thickness_um"] * 1e-6
    axial = E * top * base / (top + base)
    W = material["wluf"]
    shear = fraction / sum(dz / G) + (1 - fraction) * W[0] * 1e6 / (2 * (1 + W[1]) * dz.sum())
    dx = width_mm * 1e-3 / segments
    difference = np.diff(np.eye(segments + 1), axis=0)
    node_weights = np.ones(segments + 1)
    node_weights[[0, -1]] = .5
    stiffness = axial / dx * (difference.T @ difference) + np.diag(dx * shear * node_weights)
    x_mm = np.linspace(0, width_mm, segments + 1)
    index = inset_mm / width_mm * segments
    lower = math.floor(index)
    sample = np.zeros(segments + 1)
    sample[[lower, lower + 1]] = [lower + 1 - index, index - lower]
    displacement = np.linalg.solve(stiffness, sample)
    weights = displacement @ difference.T @ (abs(difference) / 2) * axial * Si[2]
    return x_mm, weights


class Package:
    def __init__(self, experiment, layout, dx_mm):
        section, config = experiment["section"], experiment["pilot_assumptions"]
        self.experiment = experiment
        self.dx_mm = dx_mm
        nx, ny = (round(d / dx_mm) for d in config["carrier_mm"])
        self.nx, self.ny = nx, ny
        nxy = nx * ny
        self.nxy = nxy
        area = (dx_mm * 1e-3)**2
        axis = [(np.arange(n) + .5) * dx_mm for n in (nx, ny)]
        xi, yi = np.meshgrid(*axis)
        width = section["die_width_mm"]
        masks = np.array([((xi >= x) & (xi < x + width) & (yi >= y) & (yi < y + width)).ravel()
                          for x, y in config["layouts_chip_origins_mm"][layout]])
        assert np.allclose(masks.sum(axis=1) * dx_mm**2, width**2)
        self.origin = np.array(config["layouts_chip_origins_mm"][layout][1])
        post_height = np.array(section["post_stack_um"]) * 1e-6
        thickness = np.array([section["carrier_thickness_um"] * .5e-6] * 2
                             + [post_height.sum(), section["die_thickness_um"] * 1e-6])
        fraction = config["effective_post_area_fraction"]
        k_fill = config["underfill_thermal_conductivity_W_mK"]
        k_post = post_height.sum() / sum(post_height / config["post_thermal_conductivity_W_mK"])
        chip = masks.any(axis=0)
        vertical = np.stack([np.full(nxy, 125.), np.full(nxy, 125.),
                             np.where(chip, fraction * k_post + (1 - fraction) * k_fill, k_fill),
                             np.where(chip, 125., k_fill)])
        horizontal = vertical.copy()
        horizontal[2] = k_fill
        rho_c = np.stack([np.full(nxy, 1.63e6), np.full(nxy, 1.63e6),
                          np.where(chip, 1.5e6 * (1 - fraction) + 3e6 * fraction, 1.5e6),
                          np.where(chip, 1.63e6, 1.5e6)])
        self.capacity = (rho_c * thickness[:, None] * area).ravel()
        rows, cols, values = [], [], []

        def connect(i, j, conductance):
            rows.extend((i, j, i, j))
            cols.extend((i, j, j, i))
            values.extend((conductance, conductance, -conductance, -conductance))

        indices = np.arange(nxy).reshape(ny, nx)
        a = np.arange(nxy)
        for layer, height in enumerate(thickness):
            k = horizontal[layer]
            for i, j in ((indices[:, :-1], indices[:, 1:]), (indices[:-1, :], indices[1:, :])):
                i, j = i.ravel(), j.ravel()
                connect(layer * nxy + i, layer * nxy + j, 2 * height / (1 / k[i] + 1 / k[j]))
            if layer:
                conductance = area / (thickness[layer - 1] / (2 * vertical[layer - 1]) + height / (2 * vertical[layer]))
                connect((layer - 1) * nxy + a, layer * nxy + a, conductance)
        rows.append(a)
        cols.append(a)
        values.append(area / (1 / config["bottom_h_W_m2K"] + thickness[0] / (2 * vertical[0])))
        self.conductance = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                                     shape=(4 * nxy, 4 * nxy)).tocsc()
        self.power = np.zeros(4 * nxy)
        self.power[-nxy:] = experiment["trace"]["compute_extra_W"] * masks[1] / masks[1].sum()

    def observe(self, states, material):
        section, config = self.experiment["section"], self.experiment["pilot_assumptions"]
        width, inset = section["die_width_mm"], section["corner_inset_mm"]
        x, y = self.origin
        n = self.nxy
        clamp_lo = self.origin + self.dx_mm / 2
        clamp_hi = clamp_lo + width - self.dx_mm
        coord, weights = slip_weights(width, inset, material["si"], section, material,
                                      config["effective_post_area_fraction"])
        carrier = (states[:, :n] + states[:, n:2*n]) / 2
        die = states[:, 3*n:]
        slip = []
        for X, Y in ((x + coord, np.full(len(coord), y + inset)),
                     (np.full(len(coord), x + inset), y + coord)):
            points = np.c_[X, Y]
            base = interpolate(points, self.dx_mm, self.nx, self.ny)
            top = interpolate(np.clip(points, clamp_lo, clamp_hi), self.dx_mm, self.nx, self.ny)
            slip.append(die @ (weights @ top) - carrier @ (weights @ base))
        joint_corner = np.clip([[x + inset, y + inset]], clamp_lo, clamp_hi)
        top = interpolate(joint_corner, self.dx_mm, self.nx, self.ny).ravel()
        base = interpolate([[x + inset, y + inset]], self.dx_mm, self.nx, self.ny).ravel()
        return np.c_[carrier @ base, states[:, 2*n:3*n] @ top, die @ top, *slip]

    def pulse(self, length_ms, dt_ms):
        # First use a uniform grid through turn-off; grow step lengths during the long tail.
        active = np.linspace(0, length_ms, round(length_ms / dt_ms) + 1)
        intervals = (dt_ms, .125, .5, 2., 10.)
        stops = (max(length_ms, 12), 24., 64., 200., 1200.)
        time = [0., *active[1:]]
        for step, stop in zip(intervals, stops, strict=True):
            if stop > time[-1]:
                time.extend(np.linspace(time[-1], stop, math.ceil((stop - time[-1]) / step) + 1)[1:])
        time = np.array(time) * 1e-3
        state = np.zeros(len(self.power))
        states = [state.copy()]
        solvers = {}
        for previous, after in zip(time, time[1:]):
            dt = round(float(after - previous), 12)
            cache_key = dt
            if cache_key not in solvers:
                # L-stable implicit midpoint extrapolation (TR-BDF2 uses the same solve twice).
                gamma = 2 - math.sqrt(2)
                diagonal = 2 * self.capacity / (gamma * dt)
                factor = splu(self.conductance + diags(diagonal, format="csc"))
                solvers[cache_key] = (factor, diagonal)
            factor, diagonal = solvers[cache_key]
            power = self.power if previous + 1e-13 < length_ms / 1000 else 0.
            stage = factor.solve(diagonal * state - self.conductance @ state + 2 * power)
            state = factor.solve((math.sqrt(2) + 1) / 2 * diagonal * stage
                                 - (math.sqrt(2) - 1) / 2 * diagonal * state + power)
            states.append(state.copy())
        return time, np.array(states)


def periodic_impulses(package, drives, observed, ports, bins, dt, *, check_phase=False):
    conductance = package.conductance
    cdt = package.capacity[:, None]/dt
    factor = splu(conductance + diags(1.5*cdt[:, 0], format="csc"), permc_spec="MMD_AT_PLUS_A")
    n, channels = drives.shape
    history = np.empty((bins, len(observed)+ports.shape[1], channels))
    sink = np.asarray(conductance.sum(axis=0)).ravel()
    project = csr_matrix(ports.T)

    def advance(initial, *, impulse=False, capture=False):
        prev, older = initial.reshape(2, n, channels)
        integral = np.zeros(channels)
        for i in range(bins):
            power = drives if impulse and i == 0 else 0
            state = factor.solve(cdt*(2*prev-0.5*older) + power)
            older, prev = prev, state
            if capture:
                history[i, :len(observed)] = state[observed]
                history[i, len(observed):] = project @ state
                integral += sink @ state
        return np.stack([prev, older]).ravel(), integral

    zero = np.zeros(2*n*channels)
    end, _ = advance(zero, impulse=True)
    cycle = LinearOperator((len(zero), len(zero)), matvec=lambda s: s-advance(s)[0], dtype=float)
    calls = 0

    def count(_):
        nonlocal calls
        calls += 1

    initial, status = gmres(cycle, end, rtol=2e-12, atol=1e-13, restart=20, maxiter=4,
                            callback=count, callback_type="pr_norm")
    closing, energy = advance(initial, impulse=True, capture=True)
    closure = float(np.max(abs(initial-closing)))
    if status or closure > 1e-9 or not np.allclose(energy, 1, atol=1e-8, rtol=0):
        raise ArithmeticError(f"Periodic BDF2 failed closure or conservation: {status}, {closure}, {energy}")
    response = rfft(history, axis=0)
    diagnostics = {"closure_K": closure, "integrated_sink_W_samples_per_impulse": energy.tolist(),
                   "gmres_steps": calls, "factorizations": 1}
    if check_phase:
        errors = {}
        for k in (0, 1, bins//4+1):
            z = np.exp(-2j*np.pi*k/bins)
            matrix = conductance + diags(((3-4*z+z*z)/(2*dt))*package.capacity, format="csc")
            state = splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(drives.astype(complex))
            reference = np.concatenate([state[observed], ports.T @ state])
            errors[str(k)] = float(abs(response[k]-reference).max())
        if max(errors.values()) > 1e-7:
            raise ArithmeticError(f"Complex frequency anchor mismatch: {errors}")
        diagnostics["frequency_anchor_error_K_W"] = errors
    return response, diagnostics


def periodic_trbdf2_witnesses(package, drives, observed, bins, dt, *, certified_history=False, ports=None):
    """Return periodic spectra, or impulse histories with a residual-based temperature error bound."""
    conductance = package.conductance
    gamma = 2-math.sqrt(2)
    leading = (math.sqrt(2)+1)/2
    rate = 2/(gamma*dt)
    diagonal = (2*package.capacity/(gamma*dt))[:, None]
    factor = splu(conductance+diags(diagonal[:, 0], format="csc"), permc_spec="MMD_AT_PLUS_A")
    sink = np.asarray(conductance.sum(axis=0)).ravel()
    # The residual bound below covers only observed thermal nodes. Optional
    # projected ports share the solve but carry no temperature certificate.
    project = None if ports is None else csr_matrix(ports.T)
    width = len(observed)+(0 if project is None else project.shape[0])
    history = np.empty((bins, 2, width, drives.shape[1]))
    residuals = np.zeros((2, drives.shape[1]))
    if certified_history:
        capacity_root = np.sqrt(package.capacity)[:, None]
        absolute_conductance = abs(conductance)
        rounding = 64*np.finfo(float).eps

        def solve_error(residual, scale):
            return np.linalg.norm((abs(residual)+rounding*scale)/capacity_root, axis=0)/rate

    def advance(initial, *, impulse=False, capture=False):
        state = initial.reshape(drives.shape)
        energy = np.zeros(drives.shape[1])
        for i in range(bins):
            heat = drives if impulse and i == 0 else 0.
            stage = factor.solve(diagonal*state-conductance @ state+2*heat)
            future = factor.solve(diagonal*(leading*stage-(leading-1)*state)+heat)
            if capture:
                history[i, 0, :len(observed)], history[i, 1, :len(observed)] = stage[observed], future[observed]
                if project is not None:
                    history[i, 0, len(observed):] = project @ stage
                    history[i, 1, len(observed):] = project @ future
                energy += (gamma/2)*(leading*(sink @ state+sink @ stage)+sink @ future)
                if certified_history:
                    stage_residual = diagonal*(stage-state)+conductance @ (stage+state)-2*heat
                    stage_scale = diagonal*(abs(stage)+abs(state))+absolute_conductance @ (abs(stage)+abs(state))+2*abs(heat)
                    end_residual = diagonal*(future-leading*stage+(leading-1)*state)+conductance @ future-heat
                    end_scale = (diagonal*(abs(future)+leading*abs(stage)+(leading-1)*abs(state))
                                 +absolute_conductance @ abs(future)+abs(heat))
                    np.maximum(residuals[0], solve_error(stage_residual, stage_scale), out=residuals[0])
                    np.maximum(residuals[1], solve_error(end_residual, end_scale), out=residuals[1])
            state = future
        return state.ravel(), energy

    zero = np.zeros(drives.size)
    driven, _ = advance(zero, impulse=True)
    cycle = LinearOperator((zero.size, zero.size), matvec=lambda initial: initial-advance(initial)[0], dtype=float)
    initial, status = gmres(cycle, driven, rtol=2e-12, atol=1e-13, restart=20, maxiter=4)
    closing, energy = advance(initial, impulse=True, capture=True)
    closure = float(np.max(abs(initial-closing)))
    if status or closure > 1e-9 or not np.allclose(energy, 1., atol=1e-8, rtol=0):
        raise ArithmeticError(f"TR-BDF2 witness failed closure or energy balance: {status}, {closure:g}, {energy}")
    diagnostics = {"closure_K": closure, "sink_error": float(abs(energy-1.).max())}
    if not certified_history:
        return rfft(history, axis=0), diagnostics

    # Positive diagonal scaling bounds the spectrum of C^-1 K by its minimum row sum.
    scale = splu(conductance, permc_spec="MMD_AT_PLUS_A").solve(package.capacity)
    row_sum = conductance @ scale-rounding*(absolute_conductance @ abs(scale))
    if np.any(scale <= 0) or np.any(row_sum <= 0):
        raise ArithmeticError("The TR-BDF2 contraction bound requires positive scaled row sums")
    lowest = float(np.min(row_sum/(package.capacity*scale)))*(1-rounding)
    # |(1-sqrt(2)*q)/(1+q)^2| <= max(1/(1+q), sqrt(2)/4) for q >= lowest/rate.
    rho = max(1/(1+lowest/rate), (2*leading-1)/4)+rounding
    if not 0 < rho < 1:
        raise ArithmeticError("The TR-BDF2 witness does not have a usable contraction bound")
    starting = initial.reshape(drives.shape)
    ending = closing.reshape(drives.shape)
    jump = np.linalg.norm(capacity_root*(abs(starting-ending)+rounding*(abs(starting)+abs(ending))), axis=0)
    error = (leading*residuals[0]+residuals[1])/(1-rho)+jump/(-math.expm1(bins*math.log(rho)))+residuals[0]
    error *= 1+rounding*len(package.capacity)
    return history, diagnostics | {"node_error_K_per_sample_W": error/capacity_root[observed], "step_contraction": rho}


def periodic_trbdf2(package, drives, observed, ports, powers, dt, *, workers=1):
    """Solve periodic, piecewise-constant power histories with two TR-BDF2 stages."""
    from functools import partial
    from operator import index

    workers = index(workers)
    if workers < 1:
        raise ValueError("TR-BDF2 requires at least one worker")
    conductance = package.conductance
    gamma = 2-math.sqrt(2)
    leading = (math.sqrt(2)+1)/2
    diagonal = (2*package.capacity/(gamma*dt))[:, None]
    stage_matrix = conductance+diags(diagonal[:, 0], format="csc")
    powers = np.asarray(powers)
    periods, _, count = powers.shape
    width = max(1, min(workers, count))
    factors = [splu(stage_matrix, permc_spec="MMD_AT_PLUS_A") for _ in range(width)]
    project = csr_matrix(ports.T)
    sink = np.asarray(conductance.sum(axis=0)).ravel()
    force = drives @ powers.mean(axis=0)
    steady = splu(conductance, permc_spec="MMD_AT_PLUS_A").solve(force)
    dt_weight = gamma*dt/2

    def advance_columns(initial, samples, factor, *, capture=False):
        state = initial
        columns = initial.shape[1]
        peaks = np.full(columns, -np.inf)
        energy = np.zeros(columns)
        histories = np.empty((2*periods, ports.shape[1], columns)) if capture else None
        for i, sample in enumerate(samples):
            heat = drives @ sample
            stage = factor.solve(diagonal*state-conductance @ state+2*heat)
            future = factor.solve(diagonal*(leading*stage-(leading-1)*state)+heat)
            if capture:
                peaks = np.maximum(peaks, np.maximum(stage[observed].max(axis=0), future[observed].max(axis=0)))
                energy += dt_weight*(leading*(sink @ state+sink @ stage)+sink @ future)
                histories[2*i], histories[2*i+1] = project @ stage, project @ future
            state = future
        return state, peaks, energy, histories

    def solve_periodic(advance):
        state, previous_change = steady, None
        for cycles in range(1, 41):
            end, _, _, _ = advance(state)
            change = end-state
            if abs(change).max() <= 1e-8:
                closing, peaks, losses, history = advance(end, capture=True)
                closure = float(abs(closing-end).max())
                input_energy = dt*powers.sum(axis=(0, 1))
                storage = package.capacity @ (closing-end)
                balance = float(np.max(abs(input_energy-losses-storage)/input_energy))
                if closure > 1e-8 or balance > 1e-8:
                    raise ArithmeticError(f"TR-BDF2 cycle failed closure or energy conservation: {closure:g}, {balance:g}")
                return peaks, history, {"closure_K": closure, "energy_relative_error": balance, "cycles": cycles}
            if previous_change is None:
                state, previous_change = end, change
            else:
                numerator = np.sum(change*previous_change, axis=0)
                denominator = np.maximum(np.sum(previous_change**2, axis=0), np.finfo(float).tiny)
                factor_guess = np.clip(numerator/denominator, 0., .9)
                state, previous_change = end+change*(factor_guess/(1.-factor_guess)), None
        raise ArithmeticError("TR-BDF2 periodic state failed to close after 40 periods")

    if width == 1:
        return solve_periodic(partial(advance_columns, samples=powers, factor=factors[0]))

    from concurrent.futures import ThreadPoolExecutor

    groups = [slice(i*count//width, (i+1)*count//width) for i in range(width)]
    with ThreadPoolExecutor(max_workers=width) as executor:
        def advance(initial, *, capture=False):
            # Each column group owns its factor for the entire periodic iteration.
            pending = [executor.submit(advance_columns, initial[:, group], powers[:, :, group], factor,
                                       capture=capture)
                       for group, factor in zip(groups, factors, strict=True)]
            states, peaks, losses, histories = zip(*(future.result() for future in pending), strict=True)
            state = np.empty_like(initial, order="F")
            np.concatenate(states, axis=1, out=state)
            if not capture:
                return state, None, None, None
            return state, np.concatenate(peaks), np.concatenate(losses), np.concatenate(histories, axis=2)

        return solve_periodic(advance)


@dataclass(frozen=True)
class ThermalHistory3D:
    """Cell-center temperature rise in K, stored in (time, z, y, x) order."""

    x_mm: np.ndarray
    y_mm: np.ndarray
    z_mm: np.ndarray
    x_faces_mm: np.ndarray
    y_faces_mm: np.ndarray
    z_faces_mm: np.ndarray
    time_s: np.ndarray
    rise_K: np.ndarray
    active_si: np.ndarray
    chip_bounds_mm: np.ndarray
    sink_K: float
    peak_K: np.ndarray
    diagnostics: dict
    vertical_W_mK: np.ndarray
    bottom_h_W_m2K: float

    def temperature_sampler(self, points_mm, *, times_s=None):
        """Return rise in K as (time, point) for points in (x, y, z) mm.

        The default evaluates every saved time, including both cycle endpoints.
        Intermediate times use linear interpolation. The vertical reconstruction
        apportions each center-to-center drop by resistance and includes the
        bottom film and the insulated top face.
        """
        points = np.asarray(points_mm, dtype=float).reshape(-1, 3)
        centers = (self.x_mm, self.y_mm, self.z_mm)
        faces = (self.x_faces_mm, self.y_faces_mm, self.z_faces_mm)
        upper = [axis[-1] for axis in faces]
        if not np.isfinite(points).all() or np.any(points < -1e-12) or np.any(points > np.asarray(upper)+1e-12):
            raise ValueError("Temperature sample points must lie in the package")
        x, y, z = np.clip(points, 0., upper).T

        def bracket(values, axis):
            if len(axis) == 1:
                only = np.zeros(len(values), dtype=int)
                return only, only, np.zeros(len(values))
            values = np.clip(values, axis[0], axis[-1])
            lo = np.clip(np.searchsorted(axis, values, side="right")-1, 0, len(axis)-2)
            hi = lo+1
            return lo, hi, (values-axis[lo])/(axis[hi]-axis[lo])

        ix, ix_next, fx = bracket(x, self.x_mm)
        iy, iy_next, fy = bracket(y, self.y_mm)
        iz, iz_next, _ = bracket(z, self.z_mm)
        interface_z = self.z_faces_mm[iz_next]
        lo_z, hi_z = self.z_mm[iz], self.z_mm[iz_next]
        dz_lo, dz_hi = interface_z-lo_z, hi_z-interface_z
        used_lo = np.clip(z-lo_z, 0., dz_lo)
        used_hi = np.clip(z-interface_z, 0., dz_hi)
        nx, ny, nz = map(len, centers)
        columns, weights = [], []
        for j, wy in ((iy, 1-fy), (iy_next, fy)):
            for i, wx in ((ix, 1-fx), (ix_next, fx)):
                k_lo, k_hi = self.vertical_W_mK[iz, j, i], self.vertical_W_mK[iz_next, j, i]
                fz = (used_lo/k_lo+used_hi/k_hi)/(dz_lo/k_lo+dz_hi/k_hi)
                film = 1/self.bottom_h_W_m2K
                film_factor = ((film+np.minimum(z, self.z_mm[0])*1e-3/k_lo)
                               / (film+self.z_mm[0]*1e-3/k_lo))
                columns.extend(((iz*ny+j)*nx+i, (iz_next*ny+j)*nx+i))
                weights.extend((wx*wy*(1-fz)*film_factor, wx*wy*fz))
        projection = csr_matrix((np.concatenate(weights), (np.tile(np.arange(len(points)), len(weights)),
                                                            np.concatenate(columns))),
                                shape=(len(points), nz*ny*nx))
        states = self.rise_K.reshape(len(self.time_s), -1)
        times = self.time_s if times_s is None else np.atleast_1d(np.asarray(times_s, dtype=float))
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0.) or np.any(times > self.time_s[-1]):
            raise ValueError("Temperature sample times must lie in the cycle")
        readings = np.empty((len(times), len(points)))
        for start in range(0, len(times), 32):
            stop = min(start+32, len(times))
            if times_s is None:
                frame = states[start:stop]
            else:
                lo, hi, weight = bracket(times[start:stop], self.time_s)
                frame = (1-weight[:, None])*states[lo]+weight[:, None]*states[hi]
            readings[start:stop] = (projection @ frame.T).T
        return readings


def _fvm_faces_mm(length, chip_faces, spacing):
    cuts = np.unique(np.r_[0., length, chip_faces])
    cells = [max(1, math.ceil((hi-lo)/spacing-1e-10)) for lo, hi in zip(cuts[:-1], cuts[1:])]
    return np.concatenate([np.linspace(lo, hi, count, endpoint=False)
                           for lo, hi, count in zip(cuts[:-1], cuts[1:], cells, strict=True)] + [cuts[-1:]])


def _fvm_conduction(width_m, conductivity, h_bottom):
    """Conservative cell energy balance, with conductance in W/K."""
    dimensions = conductivity[0].shape
    cells = np.arange(np.prod(dimensions)).reshape(dimensions)
    volume = np.prod(width_m, axis=0)
    bottom = (volume/width_m[0])[0]/(1/h_bottom+width_m[0][0]/(2*conductivity[0][0]))
    diagonal = np.zeros(dimensions)
    diagonal[0] = bottom
    diagonal = diagonal.ravel()
    rows, columns, values = [], [], []
    for axis in range(3):
        lo = [slice(None)]*3
        hi = lo.copy()
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        a, b = cells[lo].ravel(), cells[hi].ravel()
        half_resistance = width_m[axis]/(2*conductivity[axis])
        area = volume[lo]/width_m[axis][lo]
        g = (area/(half_resistance[lo]+half_resistance[hi])).ravel()
        diagonal[a] += g
        diagonal[b] += g
        rows.extend((a, b))
        columns.extend((b, a))
        values.extend((-g, -g))
    rows.append(cells.ravel())
    columns.append(cells.ravel())
    values.append(diagonal)
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                        shape=(cells.size, cells.size)).tocsc()
    return matrix, volume, bottom.ravel()


def _collocation_peak(start, stage, end):
    first, last = stage-start, end-start
    linear, quadratic = (9*first-last)/2, (3*last-9*first)/2
    interior = (linear > 0.) & (linear+2*quadratic < 0.)
    turning = start[interior]-linear[interior]**2/(4*quadratic[interior])
    return max(float(np.max(start)), float(np.max(end)), float(np.max(turning, initial=-math.inf)))


def solve_periodic_fvm(experiment, layout, power_W, dt_ms, *, dx_mm, z_subdivisions=(4, 2, 2), capacity_scale=1., double_history=False,
                       shift_equilibrium=False):
    """Independent 3D finite volumes and two-stage, third-order Radau IIA.

    The inputs are one period of piecewise-constant chip powers in W, one row
    per interval, and the time step in ms. The chip index follows the input
    layout. Subdivide carrier, joint and die separately, keeping the frozen
    effective joint conductivities. Heat is uniform through each active die
    volume. The package bottom is z=0, with a Robin sink, and all other faces
    are insulated. Per-chip peak_K uses all active silicon cell centers and
    the maximum of their collocation polynomials over each time step.
    """
    power = np.asarray(power_W, dtype=float)
    if (power.ndim != 2 or not len(power) or not np.isfinite(power).all() or np.any(power < 0.)
            or not math.isfinite(dt_ms) or dt_ms <= 0. or not math.isfinite(dx_mm) or dx_mm <= 0.):
        raise ValueError("Expected finite nonnegative interval powers and positive thermal steps")
    nzs = tuple(map(index, z_subdivisions))
    if len(nzs) != 3 or min(nzs) < 1:
        raise ValueError("Expected positive carrier, joint and die subdivisions")
    section, config = experiment["section"], experiment["pilot_assumptions"]
    footprint = np.asarray(config["carrier_mm"], dtype=float)
    origins = np.asarray(config["layouts_chip_origins_mm"][layout], dtype=float)
    die_width = section["die_width_mm"]
    bounds = np.stack((origins, origins+die_width), axis=-1)
    if (footprint.shape != (2,) or origins.shape != (power.shape[1], 2) or not len(origins)
            or not np.isfinite(bounds).all() or not np.isfinite(footprint).all() or np.any(footprint <= 0.)
            or die_width <= 0. or np.any(origins < 0.) or np.any(bounds[:, :, 1] > footprint+1e-10)):
        raise ValueError("Chip footprints must fit the package and match the input powers")
    bounds[:, :, 1] = np.minimum(bounds[:, :, 1], footprint)
    xface, yface = (_fvm_faces_mm(length, bounds[:, axis, :].ravel(), dx_mm)
                    for axis, length in enumerate(footprint))
    post_mm = np.asarray(section["post_stack_um"], dtype=float)*1e-3
    post_k = np.asarray(config["post_thermal_conductivity_W_mK"], dtype=float)
    dzs = np.array([section["carrier_thickness_um"]*1e-3, post_mm.sum(), section["die_thickness_um"]*1e-3])
    h, sink = config["bottom_h_W_m2K"], config["bottom_sink_K"]
    fill, fraction = config["underfill_thermal_conductivity_W_mK"], config["effective_post_area_fraction"]
    parameters = np.r_[dzs, post_mm, post_k, h, sink, fill]
    if (not np.isfinite(parameters).all() or np.any(parameters <= 0.) or post_mm.shape != post_k.shape
            or not 0. <= fraction <= 1.):
        raise ValueError("Invalid section or thermal material inputs")
    cuts_z = np.r_[0., dzs.cumsum()]
    zface = np.concatenate([np.linspace(lo, hi, count, endpoint=False)
                           for lo, hi, count in zip(cuts_z[:-1], cuts_z[1:], nzs, strict=True)] + [cuts_z[-1:]])
    x, y, z = ((a[:-1]+a[1:])/2 for a in (xface, yface, zface))
    chip_xy = ((x[None, None, :] >= bounds[:, 0, 0, None, None])
               & (x[None, None, :] < bounds[:, 0, 1, None, None])
               & (y[None, :, None] >= bounds[:, 1, 0, None, None])
               & (y[None, :, None] < bounds[:, 1, 1, None, None]))
    if np.any(chip_xy.sum(axis=0) > 1) or not np.all(chip_xy.any(axis=(1, 2))):
        raise ValueError("Chip footprints must be distinct and nonempty")
    carrier = (z < cuts_z[1])[:, None, None]
    joint = ((z >= cuts_z[1]) & (z < cuts_z[2]))[:, None, None]
    die = (z >= cuts_z[2])[:, None, None]
    active = die[None, :, :, :] & chip_xy[:, None, :, :]
    die_si = active.any(axis=0)
    joint_posts = joint & chip_xy.any(axis=0)
    silicon = carrier | die_si
    post_equivalent = post_mm.sum()/np.sum(post_mm/post_k)
    horizontal = np.where(silicon, 125., fill)
    vertical = np.where(joint_posts, fraction*post_equivalent+(1-fraction)*fill, horizontal)
    rho_cp = np.where(silicon, 1.63e6, 1.5e6*(1+fraction*joint_posts))
    width_m = np.broadcast_arrays(np.diff(zface)[:, None, None]*1e-3,
                                  np.diff(yface)[None, :, None]*1e-3,
                                  np.diff(xface)[None, None, :]*1e-3)
    matrix, volume, bottom = _fvm_conduction(width_m, (vertical, horizontal, horizontal), h)
    capacity = (volume*rho_cp).ravel()
    if not math.isfinite(capacity_scale) or capacity_scale <= 0.:
        raise ValueError("Volumetric heat capacity must have a positive scale")
    capacity *= capacity_scale
    source_weights = (active*volume).reshape(len(origins), -1)
    source_weights /= source_weights.sum(axis=1, keepdims=True)
    observed = [np.flatnonzero(mask) for mask in active]

    # The inverse Radau tableau has eigenvalues 2 ± i*sqrt(2). Combining
    # the two stage equations with the left eigenvector (-1+2i*sqrt(2), 1)
    # gives one complex shifted conduction solve and two real stage fields.
    dt = dt_ms*1e-3
    sqrt2 = math.sqrt(2)
    mass_rate = capacity/dt
    factor = splu(matrix+diags((2+1j*sqrt2)*mass_rate, format="csc"), permc_spec="MMD_AT_PLUS_A")
    state_coefficient = (-4+4j*sqrt2)*mass_rate
    source_coefficient = 2j*sqrt2
    cycles = 0

    def advance(initial, *, driven, history=None):
        nonlocal cycles
        cycles += 1
        state = initial
        heat_loss = 0.
        peaks = np.full(len(origins), -math.inf)
        if history is not None:
            history[0] = state.reshape(volume.shape)
        for i, watts in enumerate(power):
            rhs = state_coefficient*state
            if driven:
                rhs += source_coefficient*np.einsum("c,cn->n", watts, source_weights)
            combined = factor.solve(rhs)
            stage = combined.imag/(2*sqrt2)
            end = combined.real+stage
            if history is not None:
                n_bottom = len(bottom)
                heat_loss += dt*(bottom @ (3*stage[:n_bottom]+end[:n_bottom]))/4
                history[i+1] = end.reshape(volume.shape)
                for chip, cells in enumerate(observed):
                    peaks[chip] = max(peaks[chip], _collocation_peak(state[cells], stage[cells], end[cells]))
            state = end
        return state, heat_loss, peaks

    center = np.zeros(capacity.size)
    if shift_equilibrium:
        # Solve for the AC correction about a fixed equilibrium. For the full
        # affine period map F(s)=Ps+b, (I-P)u=F(center)-center is equivalent
        # to F(center+u)=center+u. Do not center the physical input or history.
        watts = np.einsum("c,cn->n", power.mean(axis=0), source_weights)
        center = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(watts)
        if not np.isfinite(center).all() or np.max(abs(matrix@center-watts))>1.e-10:
            raise ArithmeticError("Invalid equilibrium in the shifted period solve")
    driven_end, _, _ = advance(center, driven=True)
    cycle = LinearOperator(matrix.shape, matvec=lambda initial: initial-advance(initial, driven=False)[0], dtype=float)
    if shift_equilibrium:
        correction, status = gmres(cycle, driven_end-center, rtol=0., atol=1e-11, restart=48, maxiter=2)
        initial = center+correction
    else:
        initial, status = gmres(cycle, driven_end, rtol=0., atol=1e-11 if double_history else 1e-9, restart=12, maxiter=3)
    if status:
        raise ArithmeticError(f"Radau IIA periodic solve failed with GMRES status {status}")
    history = np.empty((len(power)+1, *volume.shape), dtype=np.float64 if double_history else np.float32)
    end, heat_loss, peaks = advance(initial, driven=True, history=history)
    input_energy = float(dt*power.sum())
    storage = float(capacity @ (end-initial))
    energy_error = abs(input_energy-heat_loss-storage)
    relative_error = energy_error/max(input_energy, np.finfo(float).tiny)
    closure = float(np.max(abs(end-initial)))
    if (not np.isfinite([closure, relative_error, *peaks]).all()
            or closure > 1e-8 or relative_error > 1e-8):
        raise ArithmeticError(f"Radau IIA failed closure or energy balance: {closure:g} K, {relative_error:g}")
    audit = {"closure_K": closure, "input_energy_J": input_energy, "bottom_loss_J": float(heat_loss),
             "storage_change_J": storage, "energy_residual_J": energy_error, "energy_relative_error": relative_error,
             "period_advances": cycles, "finite_volumes_zyx": list(volume.shape), "history_bytes": history.nbytes}
    return ThermalHistory3D(x, y, z, xface, yface, zface, dt*np.arange(len(power)+1), history,
                            active, bounds, sink, sink+peaks, audit, vertical, h)
