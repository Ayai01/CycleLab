import math
import numpy as np


def switches(policy):
    return sum(chip != policy[i-1] for i, chip in enumerate(policy))


def candidate_id(design):
    return design[0] + ":" + "".join("AB"[chip] for chip in design[1:])


def fixed_heat_power(trace, dt_ms):
    """Schedule-independent companion heat in the two die columns."""
    heat = trace["fixed_heat"]
    period, amplitude = trace["period_ms"], heat["extra_W"]

    def ticks(value):
        index = round(value/dt_ms)
        if not math.isclose(index*dt_ms, value, rel_tol=0., abs_tol=1e-10):
            raise ValueError("Fixed heat event is off the service grid")
        return index

    bins, delay = ticks(period), ticks(heat["delay_ms"])
    if not 0 <= delay < bins or not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Invalid fixed heat phase or amplitude")
    power = np.zeros((bins, 2))
    previous_end = 0
    for begin, end in heat["windows_ms"]:
        start, finish = ticks(begin), ticks(end)
        if not previous_end <= start < finish <= bins:
            raise ValueError("Fixed heat windows must be ordered and nonoverlapping")
        power[start:finish, 0] = amplitude
        previous_end = finish
    if not previous_end:
        raise ValueError("Fixed heat has no active windows")
    if heat.get("steady"):
        power.fill(float(np.mean(power[:, 0])))
    else:
        power[:, 1] = np.roll(power[:, 0], delay)
    return power


def task_compute_powers(trace, count):
    levels = trace.get("task_compute_extra_W")
    if levels is None:
        return (trace["compute_extra_W"],)*count
    if len(levels) != count or any(not math.isfinite(value) or value <= 0. for value in levels):
        raise ValueError("Expected one positive compute power per task")
    return levels


def schedule(trace, policy, dt_ms, *, chips=2, service_grid=None):
    def ticks(value):
        count = round(value/dt_ms)
        if not math.isclose(count*dt_ms, value, abs_tol=1e-10):
            raise ValueError("A service event does not align with the thermal grid")
        return count

    bins = ticks(trace["period_ms"])
    powers = np.full((bins, chips), trace["idle_W_per_chip"])
    durations = trace["compute_ms"]
    if isinstance(durations, (int, float)):
        durations = [durations]*len(policy)
    reservation = trace["setup_slot_ms"]
    minimum_slack, last_finish, switches = math.inf, 0, 0
    levels = task_compute_powers(trace, len(policy))
    for i, (release, compute, due, chip, watts) in enumerate(
            zip(trace["releases_ms"], durations, trace["deadlines_ms"], policy, levels, strict=True)):
        start, finish = release+reservation, release+reservation+compute
        if not last_finish <= release <= start < finish <= due <= trace["period_ms"]:
            raise ValueError("Equal service or deadline violated")
        s, f = ticks(start), ticks(finish)
        powers[s:f, chip] += watts
        if service_grid is not None:
            tasks,kinds = service_grid
            r = ticks(release)
            tasks[r:f] = i
            kinds[r:s] = 2
            kinds[s:f] = 1
        if chip != policy[i-1]:
            powers[r if service_grid is not None else ticks(release):s, chip] += trace["setup_energy_mJ"]/reservation
            switches += 1
        minimum_slack, last_finish = min(minimum_slack, due-finish), finish
    if "fixed_heat" in trace:
        if chips != 2:
            raise ValueError("The frozen companion heating trace requires two chips")
        powers += fixed_heat_power(trace, dt_ms)
    return powers, {"completed_jobs": len(policy), "jobs_per_s": 1000*len(policy)/trace["period_ms"],
                    "minimum_deadline_slack_ms": minimum_slack, "migrations_per_period": switches,
                    "input_energy_mJ": float(powers.sum()*dt_ms)}
