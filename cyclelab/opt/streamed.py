from collections import OrderedDict
from math import exp, inf, isclose, isfinite, log2
from random import Random
from time import process_time_ns
import numpy as np
from scipy.fft import irfft, rfft
from cyclelab.opt.accelerate import _vectors
from cyclelab.opt.affine import power_basis
from cyclelab.opt.contract import fixed_heat_power, schedule, task_compute_powers
_SCAN_TIE_UE = 1e-12
_TOTAL_SPECTRUM_BYTES = 8*1024**2


def _cycle_seams(mask, n):
    return mask ^ ((mask >> 1) | ((mask & 1) << (n-1)))


def _cycle_mask(seams, n, first):
    bit, mask = first, first
    for index in range(n-1):
        bit ^= (seams >> index) & 1
        mask |= bit << (index+1)
    return mask


def fixed_switch_search(oracle, observed, replay, available_replay, incumbent, *, begin, deadline, first_nfe, seed,
                        restart=False, adaptive=False):
    """Keep the seam count fixed and score every admitted move by its complete waveform."""
    n = len(oracle.trace["releases_ms"])
    cap = min(oracle.cap, n)//2*2
    levels = tuple(sorted({max(0, cap-2), cap}))
    if restart:
        levels = tuple(sorted({*levels, cap//4*2, cap//3*2}))
    started = process_time_ns()
    limit = started+9_000_000_000
    deadline = limit if deadline is None else min(deadline, limit)
    work = dict(first_nfe=first_nfe, first_cpu_ns=started-begin, draws=0,
                replays=0, improvements=0, cpu_ns=0, quota_replays={str(k): 0 for k in levels},
                quota_best_ue={}, max_hamming=0)
    trace = oracle.trace
    energy = np.broadcast_to(np.asarray(trace["compute_ms"], dtype=float), (n,))*task_compute_powers(trace, n)
    priority = list(map(int, np.argsort(energy[::-1], kind="stable")))
    edge = [1 << i for i in range(n)]
    task_pair = [edge[i] | edge[i-1] for i in range(n)]
    full = (1 << n)-1
    rng = Random(seed)
    last_improvement = 0
    stop = "budget"

    def project(mask, target, order):
        seams = _cycle_seams(mask, n)
        while seams.bit_count() != target:
            available = full ^ seams if seams.bit_count() < target else seams
            pair = next((task_pair[i] for i in order if task_pair[i] & available == task_pair[i]), None)
            if pair is None:
                free = [i for i in order if edge[i] & available][:2]
                pair = edge[free[0]] | edge[free[1]]
            seams ^= pair
        return _cycle_mask(seams, n, mask & 1)

    def evaluate(layout, mask, quota):
        nonlocal last_improvement
        if _cycle_seams(mask, n).bit_count() != quota:
            raise ArithmeticError("A fixed-stratum trial changed the cyclic switch count")
        if mask not in observed[layout]:
            upper = incumbent()
            replay(layout, mask)
            work["replays"] += 1
            work["quota_replays"][str(quota)] += 1
            if incumbent() < upper-1e-6:
                work["improvements"] += 1
                last_improvement = work["replays"]
        value = observed[layout][mask]
        key = str(quota)
        work["quota_best_ue"][key] = min(value, work["quota_best_ue"].get(key, inf))
        return value

    # Keep the first pass unchanged. Restarts use distinct measured basins.
    streams = []
    for layout in observed:
        pool = sorted(observed[layout], key=observed[layout].get)[:24 if restart else 3]
        incumbents = pool[:3]
        if restart and pool:
            incumbents = [pool.pop(0)]
            while pool and len(incumbents) < 3:
                diverse = max(pool, key=lambda mask: min((mask ^ base).bit_count() for base in incumbents))
                incumbents.append(diverse)
                pool.remove(diverse)
        for quota in levels:
            masks = []
            for index, mask in enumerate(incumbents):
                offset = index*n//3
                candidate = project(mask, quota, priority[offset:]+priority[:offset])
                if available_replay() and process_time_ns() < deadline:
                    value = evaluate(layout, candidate, quota)
                    masks.append((value, candidate))
            if masks:
                value, candidate = min(masks)
                streams.append([layout, quota, candidate, value, candidate])

    while streams and available_replay() and process_time_ns() < deadline and work["draws"] < 8192 and work["replays"] < 4096:
        if adaptive and work["replays"] >= 512:
            if not last_improvement:
                stop = "probe"
                break
            if work["replays"]-last_improvement >= 1024:
                stop = "patience"
                break
        stream = streams[work["draws"] % len(streams)]
        layout, quota, center, value, origin = stream
        work["draws"] += 1
        seams = _cycle_seams(center, n)
        if not 0 < quota < n:
            continue
        occupied = [i for i, bit in enumerate(edge) if bit & seams]
        leaving = rng.choice(occupied)
        nearby = [(leaving+i) % n for i in (-4, -3, -2, -1, 1, 2, 3, 4)]
        available = [i for i in nearby if not edge[i] & seams]
        if not available or rng.randrange(4) == 0:
            available = [i for i, bit in enumerate(edge) if not bit & seams]
        entering = rng.choice(available)
        trial = _cycle_mask(seams^edge[leaving]^edge[entering], n, (center & 1) ^ int(rng.randrange(8) == 0))
        if trial in observed[layout]:
            continue
        proposed = evaluate(layout, trial, quota)
        work["max_hamming"] = max(work["max_hamming"], (origin ^ trial).bit_count())
        temperature = max(.001, .003*value*(1-work["replays"]/4096)**2)
        if proposed <= value or rng.random() < exp((value-proposed)/temperature):
            stream[2:4] = [trial, proposed]
    work["cpu_ns"] = process_time_ns()-started
    if adaptive:
        work.update(stop=stop, last_improvement_replay=last_improvement)
    return work


def _policy_vectors(masks, shifts):
    n = len(shifts)
    if n > 64:
        width = (n+7)//8
        packed = b"".join(int(mask).to_bytes(width, "big") for mask in masks)
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8).reshape(len(masks), width), axis=1)
        return _vectors(bits[:, -n:])
    return _vectors((masks[:, None] >> shifts) & np.uint64(1))


def _design(layout, mask, n):
    return (layout, *(int(bit) for bit in f"{int(mask):0{n}b}"))


def _replay_peak_pairs(oracle, design):
    """Use the complete physical replay and identify the worst corner per boundary."""
    layout, *policy = design
    power, _ = schedule(oracle.trace, policy, oracle.dt)
    response = np.einsum("foc,fc->fo", oracle.kernels[layout], rfft(power, axis=0))
    samples = irfft(response, n=oracle.bins, axis=0).reshape(oracle.bins, 8, 5)
    history = np.einsum("tpc,bc->bpt", samples, oracle.mappings)
    spread = np.ptp(history, axis=2)
    corners = spread.argmax(axis=1)
    scores = spread.max(axis=1)*1e6
    extrema = history[np.arange(len(corners)), corners]
    return np.r_[scores, scores.max()], (corners, extrema.argmax(axis=1), extrema.argmin(axis=1))


class _FastPeakReplay:
    """Compile a fixed service grid and replay the full physical strain history."""

    def __init__(self, oracle, *, single_grid=False):
        self._oracle = oracle
        trace, dt = oracle.trace, oracle.dt
        releases = trace["releases_ms"]
        self._jobs = len(releases)
        if self._jobs < 1 or oracle.mappings.shape != (25, 5):
            raise ValueError("Expected an occupied service ring with 25 boundary mappings")
        reservation = trace["setup_slot_ms"]
        self._has_setup = reservation != 0
        anchor_policy = tuple(task % 2 if self._has_setup else 0 for task in range(self._jobs))
        self._sample_task = np.zeros(oracle.bins, dtype=np.intp)
        self._sample_kind = np.zeros(oracle.bins, dtype=np.uint8)
        grid = (self._sample_task,self._sample_kind) if single_grid else None
        anchor, _ = schedule(trace, anchor_policy, dt, service_grid=grid)
        if anchor.shape != (oracle.bins, 2):
            raise ValueError("The scheduled power grid differs from the thermal grid")

        def ticks(time):
            tick = round(time/dt)
            if not isclose(tick*dt, time, abs_tol=1e-10):
                raise ValueError("A service event does not align with the thermal grid")
            return tick

        durations = trace["compute_ms"]
        if isinstance(durations, (int, float)):
            durations = (durations,)*self._jobs
        if not single_grid:
            for task, (release, duration) in enumerate(zip(releases, durations, strict=True)):
                start = release+reservation
                r, s, f = ticks(release), ticks(start), ticks(start+duration)
                self._sample_task[r:f] = task
                self._sample_kind[r:s] = 2
                self._sample_kind[s:f] = 1
            self.separate_grid_tasks = task+1
        self._levels = np.full((3, 4, 2), trace["idle_W_per_chip"], dtype=anchor.dtype)
        self._compute_samples = None
        if "task_compute_extra_W" in trace:
            rows = np.flatnonzero(self._sample_kind == 1)
            tasks = self._sample_task[rows]
            self._compute_samples = rows, tasks, np.asarray(task_compute_powers(trace, self._jobs))[tasks]
        self._fixed_heat = fixed_heat_power(trace, dt) if "fixed_heat" in trace else None
        for state in range(4):
            chip = state % 2
            if self._compute_samples is None:
                self._levels[1, state, chip] += trace["compute_extra_W"]
            if state >= 2 and self._has_setup:
                self._levels[2, state, chip] += trace["setup_energy_mJ"]/reservation
        self._previous = np.roll(np.arange(self._jobs, dtype=np.intp), 1)
        self._maps = np.ascontiguousarray(oracle.mappings.T)
        self._boundaries = np.arange(len(oracle.mappings))
        if not np.array_equal(self._power(anchor_policy), anchor):
            raise ArithmeticError("Compiled service powers differ from contract.schedule")

    def _power(self, policy):
        bits = np.asarray(policy)
        if (bits.shape != (self._jobs,) or bits.dtype.kind not in "iu"
                or int(np.bitwise_or.reduce(bits)) & ~1):
            raise ValueError("Expected one binary chip for each service window")
        migrated = bits != bits[self._previous]
        if not self._has_setup and np.any(migrated):
            raise ZeroDivisionError("A migration requires a nonzero setup window")
        state = bits+2*migrated
        power = self._levels[self._sample_kind, state[self._sample_task]]
        if self._compute_samples is not None:
            rows, tasks, levels = self._compute_samples
            power[rows, bits[tasks]] += levels
        if self._fixed_heat is not None:
            power += self._fixed_heat
        return power

    def compile_power(self):
        """Cyclic two-bit lookup, shared by full-boundary and projected replays."""
        exact = self
        n = exact._jobs
        if n>64 or not exact._has_setup:
            raise ValueError("Packed score requires a short service ring with setup slots")
        indices = np.arange(exact._oracle.bins,dtype=np.intp)*4
        table = exact._levels[exact._sample_kind[:,None],np.arange(4)]
        if exact._compute_samples is not None:
            samples,_,levels = exact._compute_samples
            for state in range(4):
                table[samples,state,state%2] += levels
        if exact._fixed_heat is not None:
            table += exact._fixed_heat[:,None,:]
        # Two adjacent bits encode current + 2*previous. The power table
        # originally uses current + 2*transition. Task zero wraps to bit 0.
        table = table[:,(0,3,2,1)].reshape(-1,2)
        power = np.empty((exact._oracle.bins,2),dtype=table.dtype)
        tasks = exact._sample_task
        shifts = (n-1-tasks).astype(np.uint64)
        bases = indices, indices+2*(tasks==0)
        full = (1<<n)-1

        def packed_power(mask):
            prior = (mask>>1)|((mask&1)<<(n-1))
            if not 0<=mask<=full or (prior^mask).bit_count()>exact._oracle.cap:
                raise ValueError("Invalid cyclic mask")
            pair = (np.uint64(mask) >> shifts).view(np.int64) & 3
            table.take(bases[mask & 1]+pair,axis=0,mode="clip",out=power)
            return power

        return packed_power

    def _ports(self, design, *, time_last=False):
        spectrum = rfft(self._power(design[1:]), axis=0)
        return self._ports_from_spectrum(design[0], spectrum, time_last=time_last)

    def _ports_from_spectrum(self, layout, spectrum, *, time_last=False):
        oracle = self._oracle
        response = np.einsum("foc,fc->fo", oracle.kernels[layout], spectrum)
        if time_last:
            ports = irfft(np.ascontiguousarray(response.T), n=oracle.bins, axis=-1)
            return np.ascontiguousarray(ports.T).reshape(-1, 5)
        return irfft(response, n=oracle.bins, axis=0).reshape(-1, 5)

    def __call__(self, design):
        return self._summarize_ports(self._ports(design))

    def constant_anchors(self, layouts):
        """Reuse the two constant policies' power spectra across all placements."""
        power = np.stack([self._power((chip,)*self._jobs) for chip in (0, 1)], axis=1)
        spectrum = rfft(power, axis=0)
        full = (1 << self._jobs)-1
        anchors = {}
        for layout in layouts:
            response = np.einsum("foc,fkc->kof", self._oracle.kernels[layout], spectrum)
            ports = irfft(np.ascontiguousarray(response), n=self._oracle.bins, axis=-1)
            for index, mask in enumerate((0, full)):
                wave = np.ascontiguousarray(ports[index].T).reshape(-1, 5)
                anchors[layout, mask] = self._summarize_ports(wave)
        return anchors

    def _summarize_ports(self, ports, *, guard=False, skip_extrema_above=None):
        oracle = self._oracle
        history = (ports @ self._maps).reshape(oracle.bins, 8, len(self._boundaries))
        return self._summarize_history(history, guard=guard, skip_extrema_above=skip_extrema_above)

    def _boundary_scores(self, history):
        spread = history.max(axis=0)-history.min(axis=0)
        corners = spread.argmax(axis=0)
        scores = np.empty(len(corners)+1)
        scores[:-1] = spread[corners, self._boundaries]*1e6
        scores[-1] = scores[:-1].max()
        return scores, corners, spread

    def _summarize_history(self, history, *, guard=False, skip_extrema_above=None):
        scores, corners, spread = self._boundary_scores(history)
        if skip_extrema_above is not None and not guard and scores[-1] > skip_extrema_above:
            return scores, None
        extrema = np.ascontiguousarray(history[:, corners, self._boundaries].T)
        positions = corners, extrema.argmax(axis=1), extrema.argmin(axis=1)
        if guard:
            return scores, positions, spread, extrema
        return scores, positions

    def restricted_witness_replay(self, design, elite, learn_below, eligible, limit, work):
        """Score all boundaries and locate only the peaks consumed by an unretained replay."""
        ports = self._ports(design)
        history = (ports @ self._maps).reshape(self._oracle.bins, 8, len(self._boundaries))
        scores, corners, _ = self._boundary_scores(history)
        work["seam_sweep_replays"] += 1
        if scores[-1] > elite:
            if learn_below is not None and scores[-1] >= learn_below:
                work["seam_sweep_score_only"] += 1
                return scores, None, None
            if limit <= 2:
                order = np.argsort(-scores[:-1], kind="stable")[:6]
                histories = np.ascontiguousarray(history[:, corners[order], order].T)
                highs, lows = histories.argmax(axis=1), histories.argmin(axis=1)
                chosen = [i for i, b in enumerate(order) if eligible(b, corners[b], highs[i], lows[i])][:limit]
                if len(chosen) == limit:
                    used = order[chosen]
                    peaks, troughs = np.zeros_like(corners), np.zeros_like(corners)
                    peaks[used], troughs[used] = highs[chosen], lows[chosen]
                    work["seam_sweep_witness_only"] += 1
                    return scores, None, (scores, (corners, peaks, troughs), used)
        waves = np.ascontiguousarray(history[:, corners, self._boundaries].T)
        return scores, (corners, waves.argmax(axis=1), waves.argmin(axis=1)), None


class _MeasuredPortReplay:
    """Time the original port stages and opt in to a different spectral path."""

    @staticmethod
    def counters():
        return dict.fromkeys((
            "calls", "power_cpu_ns", "forward_cpu_ns", "mix_cpu_ns", "inverse_cpu_ns",
            "cache_cpu_ns", "guard_cpu_ns", "fallback_cpu_ns", "prepared_cache_bytes",
            "cache_hits", "cache_misses", "bypasses", "fallbacks", "exact_hits",
            "swapped_hits", "reconstructed_hits", "reconstructed_ffts", "collision_misses",
            "fallback_margin", "fallback_incumbent", "fallback_rank", "fallback_position",
            "layout_calls", "layout_setup_cpu_ns", "layout_kernel_bytes", "layout_buffer_bytes",
            "layout_max_guard_ue",
        ), 0)

    def __init__(self, exact, mode, work):
        self.exact, self.mode, self.work = exact, mode, work
        self.last_score_margin_ue = 0.
        self.oracle = exact._oracle
        self.work["kernel_distinct_ports"] = [
            len({kernel[:, port, :].tobytes() for port in range(kernel.shape[1])})
            for kernel in self.oracle.kernels.values()
        ]
        self.cache = OrderedDict()
        self.cache_bytes = 0
        if mode in ("sum", "layout"):
            clock = process_time_ns()
            bins = self.oracle.bins
            weights = np.full(bins//2+1, 2./bins)
            weights[0] = 1./bins
            if bins % 2 == 0:
                weights[-1] = 1./bins
            # L1 gain of the actual inverse-FFT kernels. The conservative
            # margin covers the transform chains and the sum/subtraction.
            eps = 64e6*np.finfo(float).eps*(1+log2(bins))
            self.gain = {}
            for layout, kernel in self.oracle.kernels.items():
                ports = (weights @ np.abs(kernel).sum(axis=2)).reshape(8, 5)
                self.gain[layout] = eps*float((ports @ np.abs(exact._maps)).max())
            if mode == "layout":
                self.layout_kernels = {key: np.ascontiguousarray(kernel.transpose(2, 1, 0))
                                       for key, kernel in self.oracle.kernels.items()}
                prototype = next(iter(self.layout_kernels.values()))[0]
                self.layout_response = np.empty_like(prototype)
                self.layout_product = np.empty_like(prototype)
                self.layout_output = np.empty((bins, len(prototype)), dtype=prototype.real.dtype)
                self.work["layout_kernel_bytes"] = sum(kernel.nbytes for kernel in self.layout_kernels.values())
                self.work["layout_buffer_bytes"] = (
                    self.layout_response.nbytes+self.layout_product.nbytes+self.layout_output.nbytes)
                self.work["layout_setup_cpu_ns"] = process_time_ns()-clock

    def _forward(self, power):
        clock = process_time_ns()
        result = rfft(power, axis=0)
        self.work["forward_cpu_ns"] += process_time_ns()-clock
        return result

    def _ports(self, layout, spectrum):
        clock = process_time_ns()
        response = np.einsum("foc,fc->fo", self.oracle.kernels[layout], spectrum)
        forward = process_time_ns()
        ports = irfft(response, n=self.oracle.bins, axis=0).reshape(-1, 5)
        self.work["mix_cpu_ns"] += forward-clock
        self.work["inverse_cpu_ns"] += process_time_ns()-forward
        return ports

    def _layout_ports(self, layout, spectrum):
        clock = process_time_ns()
        kernel = self.layout_kernels[layout]
        first, second = spectrum.T
        np.multiply(kernel[0], first, out=self.layout_response)
        np.multiply(kernel[1], second, out=self.layout_product)
        np.add(self.layout_response, self.layout_product, out=self.layout_response)
        inverse_clock = process_time_ns()
        ports = irfft(self.layout_response, n=self.oracle.bins, axis=-1)
        # The original boundary GEMM still receives time then corner as its
        # row order, with the same five contiguous physical ports per row.
        np.copyto(self.layout_output, ports.T)
        self.work["mix_cpu_ns"] += inverse_clock-clock
        self.work["inverse_cpu_ns"] += process_time_ns()-inverse_clock
        self.work["layout_calls"] += 1
        return self.layout_output.reshape(-1, 5)

    @staticmethod
    def _sum_tail(power, total):
        first, second = power.T
        large = np.abs(first) >= np.abs(second)
        head = np.where(large, first, second)
        small = np.where(large, second, first)
        # FastTwoSum also checks equal rounded-key totals that are not equal
        # as exact binary sums, e.g. due to asymmetric fixed heat.
        return small-(total-head)

    def _spectrum(self, power, layout):
        if self.mode != "sum":
            self.work["bypasses"] += 1
            return self._forward(power), None
        clock = process_time_ns()
        total = power[:, 0]+power[:, 1]
        key, raw = total.tobytes(), power.tobytes()
        entry = self.cache.get(key)
        if entry is not None:
            direct, swapped, spectrum, size = entry
            self.cache.move_to_end(key)
            if raw in (direct, swapped):
                self.work["cache_hits"] += 1
                self.work["exact_hits"] += 1
                if raw != direct:
                    # Keep the original two-column stride order for the mix.
                    swapped_spectrum = np.empty_like(spectrum, order="K")
                    swapped_spectrum[:] = spectrum[:, ::-1]
                    spectrum = swapped_spectrum
                    self.work["swapped_hits"] += 1
                self.work["cache_cpu_ns"] += process_time_ns()-clock
                return spectrum, None
            earlier = np.frombuffer(direct, dtype=power.dtype).reshape(power.shape)
            if np.array_equal(self._sum_tail(power, total), self._sum_tail(earlier, total)):
                self.work["cache_hits"] += 1
                self.work["reconstructed_hits"] += 1
                margin = self.gain[layout]*(np.abs(power).sum()+np.abs(earlier).sum())
                self.work["cache_cpu_ns"] += process_time_ns()-clock
                if not isfinite(margin) or 2*margin > _SCAN_TIE_UE:
                    # A certified same total does not by itself bound the
                    # finite-precision reconstruction tightly enough.
                    return None, "fallback_margin"
                first = self._forward(power[:, 0])
                self.work["reconstructed_ffts"] += 1
                clock = process_time_ns()
                reconstructed = np.empty_like(spectrum, order="K")
                reconstructed[:, 0] = first
                reconstructed[:, 1] = (spectrum[:, 0]+spectrum[:, 1])-first
                self.work["cache_cpu_ns"] += process_time_ns()-clock
                return reconstructed, margin
            self.work["collision_misses"] += 1
            self.cache_bytes -= size
            del self.cache[key]
        self.work["cache_cpu_ns"] += process_time_ns()-clock
        self.work["cache_misses"] += 1
        spectrum = self._forward(power)
        clock = process_time_ns()
        swapped = power[:, ::-1].tobytes()
        size = len(key)+len(raw)+len(swapped)+spectrum.nbytes+512
        if size <= _TOTAL_SPECTRUM_BYTES:
            while self.cache_bytes+size > _TOTAL_SPECTRUM_BYTES:
                _, evicted = self.cache.popitem(last=False)
                self.cache_bytes -= evicted[-1]
            self.cache[key] = raw, swapped, spectrum, size
            self.cache_bytes += size
            self.work["prepared_cache_bytes"] = max(self.work["prepared_cache_bytes"], self.cache_bytes)
        self.work["cache_cpu_ns"] += process_time_ns()-clock
        return spectrum, None

    @staticmethod
    def _guard(result, margin, full, eligible, needed, incumbents):
        scores, (corners, peaks, troughs), spreads, waves = result
        span_error = 2*margin
        if full or any(scores[-1] <= value+_SCAN_TIE_UE+span_error for value in incumbents):
            return "fallback_incumbent"
        order = np.argsort(-scores[:-1], kind="stable")
        if scores[order[0]]-scores[order[1]] <= 2*span_error:
            return "fallback_rank"
        if eligible is None:
            return None
        live = [b for b in order if eligible(b, int(corners[b]), int(peaks[b]), int(troughs[b]))]
        prefix = live[:needed]
        if (np.any(scores[prefix[:-1]]-scores[prefix[1:]] <= 2*span_error)
                or (len(live) > needed and scores[prefix[-1]]-scores[live[needed]] <= 2*span_error)):
            return "fallback_rank"
        # Test stale as well as eligible boundaries if their key could enter
        # the old prefix. Learning still receives all 25 scores and extrema.
        relevant = order if len(prefix) < needed else order[scores[order] >= scores[prefix[-1]]-2*span_error]
        if np.any(np.count_nonzero(spreads[:, relevant]*1e6 >= scores[relevant]-2*span_error, axis=0) != 1):
            return "fallback_position"
        margin *= 2e-6
        selected = waves[relevant]
        if (np.any(np.count_nonzero(selected >= waves[relevant, peaks[relevant], None]-margin, axis=1) != 1)
                or np.any(np.count_nonzero(selected <= waves[relevant, troughs[relevant], None]+margin, axis=1) != 1)):
            return "fallback_position"
        return None

    def __call__(self, design, full, eligible, needed, incumbents):
        self.work["calls"] += 1
        self.last_score_margin_ue = 0.
        clock = process_time_ns()
        layout = design[0]
        power = self.exact._power(design[1:])
        self.work["power_cpu_ns"] += process_time_ns()-clock
        spectrum, guard = self._spectrum(power, layout)
        packed = self.mode == "layout"
        if packed:
            result = self.exact._summarize_ports(self._layout_ports(layout, spectrum), guard=True)
            clock = process_time_ns()
            margin = self.gain[layout]*float(np.abs(power).sum())
            if isfinite(margin):
                self.work["layout_max_guard_ue"] = max(self.work["layout_max_guard_ue"], margin)
                reason = self._guard(result, max(_SCAN_TIE_UE/2, margin), full, eligible, needed, incumbents)
            else:
                reason = "fallback_margin"
            self.work["guard_cpu_ns"] += process_time_ns()-clock
        elif guard is None:
            return self.exact._summarize_ports(self._ports(layout, spectrum))
        elif spectrum is None:
            reason = guard
        else:
            result = self.exact._summarize_ports(self._ports(layout, spectrum), guard=True)
            clock = process_time_ns()
            reason = self._guard(result, guard, full, eligible, needed, incumbents)
            self.work["guard_cpu_ns"] += process_time_ns()-clock
        if reason is None:
            error = max(_SCAN_TIE_UE, 2*margin) if packed else 2*guard
            self.last_score_margin_ue = float(np.nextafter(error, inf))
            return result[:2]
        self.work["fallbacks"] += 1
        self.work[reason] += 1
        clock = process_time_ns()
        original_spectrum = spectrum if packed else self._forward(power)
        result = self.exact._summarize_ports(self._ports(layout, original_spectrum))
        self.work["fallback_cpu_ns"] += process_time_ns()-clock
        return result


class _BoundaryBasisReplay:
    """Reconstruct all boundaries from fewer inverse transforms, with exact fallback."""

    def __init__(self, exact, work):
        self.exact, self.work = exact, work
        self.bins = int(exact._oracle.bins)
        self.projected = {}
        maps = exact._maps.T
        eps = np.finfo(float).eps
        try:
            _, singular, basis = np.linalg.svd(maps, full_matrices=False)
        except np.linalg.LinAlgError:
            singular, basis = np.ones(maps.shape[1]), None
        self.rank = int(np.count_nonzero(singular > 32*eps*singular[0]))
        work["basis_replay_rank"] = self.rank
        if not 0 < self.rank < maps.shape[1]:
            return
        self.basis = basis[:self.rank]
        weights = maps @ self.basis.T
        self.weights = np.ascontiguousarray(weights.T)
        # Bound the map reconstruction and both evaluation orderings in
        # L1 operator norm, including finite-precision projection and FFT.
        residual = float(np.abs(maps-weights @ self.basis).sum(axis=1).max())
        old_norm = np.abs(maps).sum(axis=1).max()
        new_norm = np.abs(weights).sum(axis=1).max()*np.abs(self.basis).sum(axis=1).max()
        self.relative_error = residual+128*eps*(1+self.bins.bit_length())*(old_norm+new_norm)

    def witness_order(self, scores):
        return np.argsort(-scores[:-1], kind="stable")

    def _prepare_layout(self, layout):
        if layout not in self.projected:
            bins = self.bins
            kernel = self.exact._oracle.kernels[layout].reshape(-1, 8, 5, 2)
            weights = np.full(len(kernel), 2./bins)
            weights[0] = 1./bins
            if bins % 2 == 0:
                weights[-1] = 1./bins
            norm = float(np.einsum("f,fcpi->cp", weights, np.abs(kernel)).max())
            margin = np.nextafter(norm*self.relative_error*1e6, np.inf)
            projected = np.einsum("fcpi,rp->fcri", kernel, self.basis)
            self.projected[layout] = projected, margin
        return self.projected[layout]

    def __call__(self, design, full, eligible, needed, incumbents, *, learn_below=None):
        self.work["basis_replay_calls"] += 1
        layout = design[0]
        spectrum = rfft(self.exact._power(design[1:]), axis=0)
        if not full and 0 < self.rank < self.exact._maps.shape[0]:
            start = process_time_ns()
            kernel, coefficient = self._prepare_layout(layout)
            margin = float(np.nextafter(coefficient*np.abs(spectrum).max(), np.inf))
            if isfinite(margin) and 0. <= margin <= 5.e-8:
                response = np.einsum("fcri,fi->fcr", kernel, spectrum)
                history = irfft(response, n=self.bins, axis=0) @ self.weights
                self.work["basis_replay_transforms"] += 1
                self.work["basis_replay_max_margin_ue"] = max(self.work["basis_replay_max_margin_ue"], margin)
                if learn_below is not None:
                    threshold = max(learn_below, max(incumbents, default=-inf)+_SCAN_TIE_UE)+2*margin
                    scores, extrema = self.exact._summarize_history(history, skip_extrema_above=threshold)
                    accepted = extrema is None and np.isfinite(scores).all()
                else:
                    result = self.exact._summarize_history(history, guard=True)
                    scores, extrema = result[:2]
                    accepted = np.isfinite(scores).all() and _MeasuredPortReplay._guard(
                        result, margin, False, eligible, needed, incumbents) is None
                if accepted:
                    self.work["basis_replay_used"] += 1
                    self.work["basis_replay_cpu_ns"] += process_time_ns()-start
                    return scores, extrema, None
            self.work["basis_replay_cpu_ns"] += process_time_ns()-start
        self.work["basis_replay_full"] += 1
        scores, extrema = self.exact._summarize_ports(self.exact._ports_from_spectrum(layout, spectrum))
        return scores, extrema, None


class _SelectiveWitnessReplay:
    """Restore the FFT score and the exact eligible witness prefix on demand."""

    @staticmethod
    def counters():
        return dict.fromkeys((
            "calls", "partial_replays", "full_replays", "full_required", "fallback_bound",
            "fallback_order", "fallback_position", "fallback_incumbent", "restored_boundaries",
            "full_boundaries", "ports_cpu_ns", "partial_cpu_ns", "full_cpu_ns",
        ), 0)

    def __init__(self, exact, work):
        from cyclelab.opt.accelerate import boundary_hull_certificate

        self.exact, self.work = exact, work
        self.bins, self.maps = exact._oracle.bins, exact._maps
        self.limit = min(12, self.maps.shape[1]-1)
        self.absolute = np.abs(self.maps.T)
        hull = boundary_hull_certificate(self.maps.T)
        self.vertices = np.asarray(hull["retained"], dtype=np.intp)
        self.vertex_maps = np.ascontiguousarray(self.maps[:, self.vertices])
        vertex_index = dict(zip(self.vertices, range(len(self.vertices)), strict=True))
        self.weights = np.zeros((len(self.absolute), len(self.vertices)))
        self.weights[self.vertices, np.arange(len(self.vertices))] = 1.
        self.residuals = np.zeros_like(self.absolute)
        for item in hull["removed"]:
            weights = np.asarray(item["weights"])
            self.weights[item["boundary"], [vertex_index[i] for i in item["vertices"]]] = weights/weights.sum()
            self.residuals[item["boundary"]] = item["absolute_residual_by_port"]

    def _restore(self, ports, boundaries, maps, scores, spreads, extrema, waves):
        corners, peaks, troughs = extrema
        history = (ports @ maps).reshape(self.bins, 8, len(boundaries))
        span = history.max(axis=0)-history.min(axis=0)
        chosen = span.argmax(axis=0)
        columns = np.arange(len(boundaries))
        chosen_wave = np.ascontiguousarray(history[:, chosen, columns].T)
        scores[boundaries] = span[chosen, columns]*1e6
        spreads[boundaries] = span.T*1e6
        corners[boundaries] = chosen
        peaks[boundaries], troughs[boundaries] = chosen_wave.argmax(axis=1), chosen_wave.argmin(axis=1)
        waves.update(zip(boundaries, chosen_wave, strict=True))
        self.work["restored_boundaries"] += len(boundaries)

    def _choose(self, scores, spreads, extrema, waves, upper, rounding, eligible, needed, incumbents):
        order = np.argsort(-scores[:-1], kind="stable")
        present = order[np.isfinite(scores[order])]
        winner = present[0]
        score = scores[winner]
        lo, hi = scores[:-1]-rounding, scores[:-1]+rounding
        # A promoted or near-tied incumbent always keeps the original FFT
        # restoration, including the full data required by a Pareto elite.
        if any(lo[winner] <= value+_SCAN_TIE_UE for value in incumbents):
            return None, "fallback_incumbent"
        unavailable = ~np.isfinite(scores[:-1])
        unseen_upper = float(upper[unavailable].max(initial=-np.inf))
        if lo[winner] <= unseen_upper:
            return None, "fallback_bound"
        if np.any(hi[present[1:]] >= lo[winner]):
            return None, "fallback_order"
        picked = []
        if eligible is not None:
            corners, peaks, troughs = extrema
            live = [b for b in present if eligible(b, int(corners[b]), int(peaks[b]), int(troughs[b]))]
            if len(live) < needed or lo[live[needed-1]] <= unseen_upper:
                return None, "fallback_bound"
            picked = live[:needed]
            if (np.any(lo[picked[:-1]] <= hi[picked[1:]])
                    or (len(live) > needed and np.any(hi[live[needed:]] >= lo[picked[-1]]))):
                return None, "fallback_order"
            # A currently stale boundary could enter the emitted prefix if
            # rounding changed any part of its corner/time key.
            relevant = present[hi[present] >= lo[picked[-1]]]
            for b in relevant:
                margin = 2*rounding[b]
                if np.count_nonzero(spreads[b] >= scores[b]-margin) != 1:
                    return None, "fallback_position"
                wave = waves[b]
                margin *= 1e-6
                if (np.count_nonzero(wave >= wave[peaks[b]]-margin) != 1
                        or np.count_nonzero(wave <= wave[troughs[b]]+margin) != 1):
                    return None, "fallback_position"
        scores[-1] = score
        return (np.array([score]), None, (scores, extrema, picked)), None

    def _select(self, ports, eligible, needed, incumbents):
        count = self.maps.shape[1]
        if len(self.vertices) > self.limit:
            return None, "fallback_bound"
        grid = ports.reshape(self.bins, 8, 5)
        high, low = grid.max(axis=0), grid.min(axis=0)
        per_port = (high-low).T
        magnitude = np.maximum(np.abs(high), np.abs(low)).max(axis=0)
        rounding = 64e6*np.finfo(float).eps*(self.absolute @ magnitude)
        padding = max(float(rounding.max())*4, np.finfo(float).tiny)
        scores = np.full(count+1, -np.inf)
        spreads = np.empty((count, 8))
        extrema = tuple(np.zeros(count, dtype=np.intp) for _ in range(3))
        waves = {}
        self._restore(ports, self.vertices, self.vertex_maps, scores, spreads, extrema, waves)
        upper_port = (self.absolute @ per_port)*1e6
        upper_hull = self.weights @ spreads[self.vertices] + (self.residuals @ per_port)*1e6
        # Include the certified exact-map residual, and round up for both
        # projection shapes, span arithmetic and normalized convex weights.
        upper = np.nextafter(np.minimum(upper_port, upper_hull).max(axis=1)+padding, np.inf)
        if not np.isfinite(upper).all():
            return None, "fallback_bound"
        result, reason = self._choose(scores, spreads, extrema, waves, upper, rounding, eligible, needed, incumbents)
        if reason != "fallback_bound" or len(self.vertices) == self.limit:
            return result, reason
        # At most one further narrow projection. Recover the highest upper
        # endpoints first; an unproved remainder uses the already computed ports.
        order = np.argsort(-upper, kind="stable")
        limit = self.limit if eligible is not None else min(self.limit, len(self.vertices)+3)
        extra = order[~np.isfinite(scores[order])][:limit-len(self.vertices)]
        self._restore(ports, extra, np.ascontiguousarray(self.maps[:, extra]), scores, spreads, extrema, waves)
        return self._choose(scores, spreads, extrema, waves, upper, rounding, eligible, needed, incumbents)

    def __call__(self, design, full, eligible, needed, incumbents):
        clock = process_time_ns()
        ports = self.exact._ports(design)
        begin = process_time_ns()
        self.work["ports_cpu_ns"] += begin-clock
        self.work["calls"] += 1
        if full:
            result, reason = None, "full_required"
        else:
            result, reason = self._select(ports, eligible, needed, incumbents)
            self.work["partial_cpu_ns"] += process_time_ns()-begin
        if result is not None:
            self.work["partial_replays"] += 1
            return result
        self.work[reason] += 1
        self.work["full_replays"] += 1
        self.work["full_boundaries"] += self.maps.shape[1]
        clock = process_time_ns()
        scores, extrema = self.exact._summarize_ports(ports)
        self.work["full_cpu_ns"] += process_time_ns()-clock
        return scores, extrema, None


class _ShortlistedPeakReplay:
    """Use float32 bounds to shortlist sample extrema, then score in float64."""

    def __init__(self, oracle, mode):
        self.exact = _FastPeakReplay(oracle)
        self.bins = oracle.bins
        self.time_last = mode in ("axis", "combined")
        self.shortlist = mode in ("shortlist", "combined")
        self.maps = np.ascontiguousarray(oracle.mappings.astype(np.float32))
        self.boundaries = np.arange(len(self.maps))
        self.round32 = 16*np.finfo(np.float32).eps*float(np.abs(oracle.mappings).sum(axis=1).max())
        self.round64 = 64e6*np.finfo(float).eps*float(np.abs(oracle.mappings).sum(axis=1).max())
        self.work = dict.fromkeys(("calls", "shortlists", "fallbacks", "port_rows", "pairs",
                                   "ports_cpu_ns", "witness_cpu_ns"), 0)

    def _shortlist(self, ports, incumbents):
        magnitude = max(float(ports.max()), -float(ports.min()))
        grid = ports.reshape(self.bins, 8, 5).transpose(1, 2, 0)
        guide = self.maps @ np.ascontiguousarray(grid, dtype=np.float32)
        high, low = guide.max(axis=-1), guide.min(axis=-1)
        ranges = high-low
        margin = max(self.round32*magnitude, np.finfo(np.float32).tiny)
        if not np.isfinite(ranges).all():
            return None
        corners, boundaries = np.nonzero(ranges >= ranges.max(axis=0)-5*margin)
        samples = guide[corners, boundaries]
        keep = ((samples >= high[corners, boundaries, None]-3*margin)
                | (samples <= low[corners, boundaries, None]+3*margin))
        pairs, times = np.nonzero(keep)
        rows, inverse = np.unique(times*8+corners[pairs], return_inverse=True)
        if len(rows)*2 > len(ports):
            return None
        self.work["port_rows"] += len(rows)
        self.work["pairs"] += len(pairs)
        selected = ports[rows] @ self.exact._maps
        values = selected[inverse, boundaries[pairs]]
        starts = np.r_[0, np.flatnonzero(np.diff(pairs))+1]
        maximum, minimum = np.maximum.reduceat(values, starts), np.minimum.reduceat(values, starts)
        spread = np.full(ranges.shape, -np.inf)
        spread[corners, boundaries] = (maximum-minimum)*1e6
        chosen = spread.argmax(axis=0)
        scores = spread[chosen, self.boundaries]
        robust = float(scores.max())
        tie = _SCAN_TIE_UE+self.round64*magnitude
        if (any(robust <= incumbent+tie for incumbent in incumbents)
                or np.any(np.count_nonzero(spread >= scores-tie, axis=0) > 1)
                or np.any(np.diff(np.sort(scores)) <= tie)):
            return None
        top = values >= maximum[pairs]-tie*1e-6
        bottom = values <= minimum[pairs]+tie*1e-6
        wins = corners == chosen[boundaries]
        if (np.any(np.add.reduceat(top, starts)[wins] != 1)
                or np.any(np.add.reduceat(bottom, starts)[wins] != 1)):
            return None
        winners = wins[pairs]
        peaks, troughs = np.empty(len(scores), dtype=np.intp), np.empty(len(scores), dtype=np.intp)
        peaks[boundaries[pairs[winners & top]]] = times[winners & top]
        troughs[boundaries[pairs[winners & bottom]]] = times[winners & bottom]
        return np.r_[scores, robust], (chosen, peaks, troughs)

    def __call__(self, design, incumbents):
        start = process_time_ns()
        ports = self.exact._ports(design, time_last=self.time_last)
        clock = process_time_ns()
        self.work["ports_cpu_ns"] += clock-start
        self.work["calls"] += 1
        result = self._shortlist(ports, incumbents) if self.shortlist else None
        if self.shortlist and result is None:
            self.work["fallbacks"] += 1
            result = self.exact(design) if self.time_last else self.exact._summarize_ports(ports)
        elif self.shortlist:
            self.work["shortlists"] += 1
        else:
            result = self.exact._summarize_ports(ports)
        self.work["witness_cpu_ns"] += process_time_ns()-clock
        return result


def shortlisted_peak_replay(oracle, mode):
    if mode not in ("axis", "shortlist", "combined"):
        raise ValueError("Unknown early witness replay mode")
    return _ShortlistedPeakReplay(oracle, mode)


def _gate_e_bits(mask, jobs):
    return tuple((mask >> index) & 1 for index in range(jobs))


def _gate_e_history(oracle, layout, policy):
    power, service = schedule(oracle.trace, policy, oracle.dt)
    spectrum = np.einsum("foc,fc->fo", oracle.kernels[layout], rfft(power, axis=0))
    ports = irfft(spectrum, n=oracle.bins, axis=0).reshape(oracle.bins, 8, 5)
    return np.einsum("tpc,bc->bpt", ports, oracle.mappings)*1e6, service["migrations_per_period"]


class _SparseWaveform:
    """Update the complete retained history with only changed pulse coefficients."""

    def __init__(self, oracle, layout, vertices, plan):
        started = process_time_ns()
        self.oracle, self.layout, self.vertices = oracle, layout, vertices
        self.jobs = len(oracle.trace["releases_ms"])
        self.full = (1 << self.jobs)-1
        self.rebase_every = plan["rebase_every"]
        self.term_limit = plan["max_delta_terms"]
        self.fused_limit = plan.get("max_fused_bits")
        self.packed_power = plan.get("packed_power", False)
        self.steps_since_anchor = 0
        self.signature = (0, 0, 0)
        self.projected_rebase = plan.get("projected_rebase", False)

        kernel = oracle.kernels[layout].reshape(-1, 8, 5, 2)
        projected = np.einsum("fopc,bp->fboc", kernel, oracle.mappings[vertices])
        if self.projected_rebase:
            self.transfer = np.ascontiguousarray(projected.transpose(3, 1, 2, 0))
            self.compiled_power = _FastPeakReplay(oracle)._power
            self.projector_prep_ns = process_time_ns()-started
            self.history = self.projected_history((0,)*self.jobs)
            self._observe()
        else:
            self.history = _gate_e_history(oracle, layout, (0,)*self.jobs)[0][vertices].copy()
        pulses = power_basis(oracle.trace, oracle.dt)[1:]
        self.terms = np.empty((len(pulses), *self.history.shape))
        for offset in range(0, len(pulses), 16):
            block = rfft(pulses[offset:offset+16], axis=1)
            frequency = np.einsum("fboc,kfc->kbof", projected, block)
            self.terms[offset:offset+len(block)] = irfft(frequency, n=oracle.bins, axis=-1)*1e6
        if self.fused_limit is not None:
            self._prepare_fused()
            if plan.get("discard_expanded_terms", False):
                del self.terms

    def _prepare_fused(self):
        """Combine 0-to-1 compute and the two adjacent transition responses."""
        self.fused = np.empty((self.jobs, 2, 2, *self.history.shape))
        for task in range(self.jobs):
            successor = (task+1) % self.jobs
            for before in (0, 1):
                incoming = self.terms[self.jobs+task] if not before else -self.terms[2*self.jobs+task]
                pair = self.terms[task]+incoming
                self.fused[task, before, 0] = pair+self.terms[2*self.jobs+successor]
                self.fused[task, before, 1] = pair-self.terms[self.jobs+successor]

    def projected_history(self, policy):
        power = self.compiled_power(policy)
        first, second = rfft(power.T, axis=-1)
        response = self.transfer[0]*first+self.transfer[1]*second
        return irfft(response, n=self.oracle.bins, axis=-1)*1e6

    def power_policy(self, mask):
        if self.packed_power:
            bits = np.frombuffer(mask.to_bytes((self.jobs+7)//8, "little"), dtype=np.uint8)
            return np.unpackbits(bits, bitorder="little")[:self.jobs]
        return _gate_e_bits(mask, self.jobs)

    def _observe(self):
        spread = np.ptp(self.history, axis=-1)
        vertex, corner = divmod(int(spread.argmax()), spread.shape[1])
        wave = self.history[vertex, corner]
        self.witness = vertex, corner, int(wave.argmax()), int(wave.argmin()), float(spread[vertex, corner])
        return self.witness[-1]

    def signature_for(self, mask):
        if mask < 0 or mask > self.full:
            raise ValueError("Mask lies outside the frozen number of jobs")
        previous = ((mask << 1) & self.full) | (mask >> (self.jobs-1))
        return mask, mask & ~previous, previous & ~mask

    def changes(self, signature):
        rows = []
        for state, (before, after) in enumerate(zip(self.signature, signature, strict=True)):
            changed = before ^ after
            while changed:
                bit = changed & -changed
                rows.append((state*self.jobs+bit.bit_length()-1, bool(after & bit)))
                changed ^= bit
        return rows

    def advance(self, signature, changes=None, *, witness=True):
        mask, rising, falling = signature
        if rising.bit_count()+falling.bit_count() > self.oracle.cap:
            raise ValueError("The cyclic migration cap excludes this edit")
        changed_bits = self.signature[0] ^ mask
        if self.fused_limit is None and changes is None:
            changes = self.changes(signature)
        over_limit = (len(changes) > self.term_limit if self.fused_limit is None
                      else changed_bits.bit_count() > self.fused_limit)
        if over_limit or self.steps_since_anchor == self.rebase_every:
            policy = self.power_policy(mask)
            if self.projected_rebase:
                self.history[:] = self.projected_history(policy)
            else:
                self.history[:] = _gate_e_history(self.oracle, self.layout, policy)[0][self.vertices]
            self.steps_since_anchor = 0
            rebuilt = True
        else:
            if self.fused_limit is None:
                for index, add in changes:
                    update = np.add if add else np.subtract
                    update(self.history, self.terms[index], out=self.history)
            else:
                current = self.signature[0]
                while changed_bits:
                    bit = changed_bits & -changed_bits
                    task = bit.bit_length()-1
                    before = (current >> ((task-1) % self.jobs)) & 1
                    after = (current >> ((task+1) % self.jobs)) & 1
                    update = np.add if mask & bit else np.subtract
                    update(self.history, self.fused[task, before, after], out=self.history)
                    current ^= bit
                    changed_bits ^= bit
            self.steps_since_anchor += 1
            rebuilt = False
        self.signature = signature
        if self.projected_rebase and witness:
            return self._observe(), rebuilt
        return float(np.ptp(self.history, axis=-1).max()), rebuilt


class SharedWaveformReplay:
    """Score feasible designs with the packed Gate E recurrence."""

    def __init__(self, oracle, *, service_triangle=False):
        from cyclelab.opt.accelerate import boundary_hull_certificate

        self.oracle = oracle
        start = process_time_ns() if service_triangle else None
        self.hull = boundary_hull_certificate(oracle.mappings, service_triangle=service_triangle)
        if service_triangle:
            self.hull_ns = process_time_ns()-start
        self.vertices = np.asarray(self.hull["retained"], dtype=int)
        index = {int(vertex): i for i, vertex in enumerate(self.vertices)}
        self.weights = np.zeros((len(oracle.mappings), len(index)))
        for vertex, i in index.items():
            self.weights[vertex, i] = 1.
        for row in self.hull["removed"]:
            weights = np.asarray(row["weights"], dtype=float)
            self.weights[row["boundary"], [index[vertex] for vertex in row["vertices"]]] = weights/weights.sum()
        self.states = {}
        self.incremental_steps = self.rebases = 0
        self.plan = {"rebase_every": 64, "max_delta_terms": 12, "max_fused_bits": 8,
                     "packed_power": True, "projected_rebase": True}

    def _advance(self, design):
        layout, *bits = design
        jobs = len(self.oracle.trace["releases_ms"])
        if len(bits) != jobs or any(bit not in (0, 1) for bit in bits):
            raise ValueError("Expected one binary assignment for each frozen task")
        return self._advance_mask(layout, sum(int(bit) << task for task, bit in enumerate(bits)))

    def _advance_mask(self, layout, mask, *, witness=True):
        if layout not in self.states:
            self.states[layout] = _SparseWaveform(self.oracle, layout, self.vertices, self.plan)
        state = self.states[layout]
        value, rebuilt = state.advance(state.signature_for(mask), witness=witness)
        self.rebases += int(rebuilt)
        self.incremental_steps += int(not rebuilt)
        return state, value

    def score(self, design):
        return self._advance(design)[1]

    def __call__(self, design):
        state, _ = self._advance(design)
        history = (self.weights @ state.history.reshape(len(self.vertices), -1)).reshape(
            len(self.weights), 8, self.oracle.bins)
        spread = np.ptp(history, axis=-1)
        corners = spread.argmax(axis=1)
        boundaries = np.arange(len(corners))
        scores = spread[boundaries, corners]
        witnesses = history[boundaries, corners]
        return np.r_[scores, scores.max()], (corners, witnesses.argmax(axis=1), witnesses.argmin(axis=1))


class _CornerEnvelope:
    """Discard a corner only when its convex range bound cannot tie the winner."""

    def __init__(self, weights):
        self.weights = weights
        self.boundaries = np.arange(len(weights))
        self.corners = np.arange(8)
        self.vertices = np.arange(3)[:, None]
        self.rounding = 64*np.finfo(float).eps*float(weights.sum(axis=1).max())
        self.tests = self.pruned = self.expanded = self.dense = 0

    def range_probe(self, waveform):
        peak, trough = waveform.argmax(axis=-1), waveform.argmin(axis=-1)
        vmax, vmin = waveform[self.vertices, self.corners, peak], waveform[self.vertices, self.corners, trough]
        padding = self.rounding*max(float(vmax.max()), -float(vmin.min()))
        if not isfinite(padding):
            return None

        # A positive mix of per-vertex ranges bounds the mixed range above.
        # Evaluating the mix at actual vertex-extremum times bounds it below.
        upper = self.weights @ (vmax-vmin)
        samples_hi = self.weights @ waveform[:, self.corners, peak].reshape(3, -1)
        samples_lo = self.weights @ waveform[:, self.corners, trough].reshape(3, -1)
        return upper, samples_hi.reshape(-1, 3, 8).max(axis=1), samples_lo.reshape(-1, 3, 8).min(axis=1), padding

    def reduce(self, waveform, *, tie=_SCAN_TIE_UE):
        self.tests += 1
        probe = self.range_probe(waveform)
        if probe is None:
            self.dense += 1
            return None
        upper, known_hi, known_lo, padding = probe
        keep = upper+padding >= (known_hi-known_lo).max(axis=1)[:, None]-tie
        boundary, corner = np.nonzero(keep)
        if 4*len(boundary) >= 3*keep.size or not keep.any(axis=1).all():
            self.dense += 1
            return None

        mixed = np.einsum("pv,vpt->pt", self.weights[boundary], waveform[:, corner], optimize=False)
        spread = np.full(keep.shape, -np.inf)
        spread[boundary, corner] = np.ptp(mixed, axis=1)
        winner = spread.argmax(axis=1)
        scores = spread[self.boundaries, winner]
        locations = np.empty(keep.shape, dtype=np.intp)
        locations[boundary, corner] = np.arange(len(boundary))
        picked = mixed[locations[self.boundaries, winner]]
        self.expanded += len(boundary)
        self.pruned += keep.size-len(boundary)
        return spread, scores, winner, picked, padding


class _ScanPeakReplay(SharedWaveformReplay):
    """Supply the ring optimizer with incremental full-boundary peak pairs."""

    def __init__(self, oracle, *, fast_reduce=False, score_guard=False, service_triangle=False, exact=None):
        super().__init__(oracle, service_triangle=service_triangle)
        self.plan["discard_expanded_terms"] = True
        self._exact = _FastPeakReplay(oracle) if exact is None else exact
        _, index, inverse = np.unique(oracle.mappings, axis=0, return_index=True, return_inverse=True)
        self._inverse = inverse
        self._distinct_weights = self.weights[index]
        self._corner_envelope = None
        if fast_reduce and len(self.vertices) == 3 and np.all(self._distinct_weights >= 0.):
            self._corner_envelope = _CornerEnvelope(self._distinct_weights)
        self._corner_guard_reductions = 0
        self.exact_replays = self.incumbent_replays = self.witness_replays = 0
        self.exact_cpu_ns = 0
        self.comparison_replays = self.comparison_cpu_ns = 0
        self.one_bit_moves = 0
        self.last_exact = False
        self.last_score_margin_ue = self.max_score_margin_ue = 0.
        self.score_envelope_fallbacks = 0
        self.score_guard = score_guard
        self._previous = {}
        if score_guard:
            self._prepare_score_envelope()

    def _prepare_score_envelope(self):
        oracle = self.oracle
        norms = np.abs(power_basis(oracle.trace, oracle.dt)).sum(axis=(1, 2))
        jobs = (len(norms)-1)//3
        compute, rising, falling = norms[1:].reshape(3, jobs)
        migration = np.maximum(rising, falling)
        self._anchor_mass = float(norms.sum())
        self._fused_mass = float((compute+migration+np.roll(migration, -1)).max())
        residuals = np.zeros_like(oracle.mappings)
        for row in self.hull["removed"]:
            residuals[row["boundary"]] = row["absolute_residual_by_port"]
        inverse_weights = np.full(oracle.bins//2+1, 2./oracle.bins)
        inverse_weights[0] = 1./oracle.bins
        if oracle.bins % 2 == 0:
            inverse_weights[-1] = 1./oracle.bins
        self._score_gains = {}
        for layout, kernel in oracle.kernels.items():
            port_gain = (inverse_weights @ np.abs(kernel).sum(axis=2)).reshape(8, 5)*1e6
            self._score_gains[layout] = (float((port_gain @ np.abs(oracle.mappings).T).max()),
                                         float((port_gain @ residuals.T).max()))
        self._score_fft_round = 64*np.finfo(float).eps*(1+log2(oracle.bins))

    def _score_envelope(self, state):
        if not self.score_guard:
            return 0.
        gain, residual = self._score_gains[state.layout]
        terms = state.steps_since_anchor*state.fused_limit
        mass = self._anchor_mass+terms*self._fused_mass
        # Development roundoff budget for the fixed double-precision FFT:
        # add the two FFT paths, the fused recurrence, and the certified
        # convex-map residual. Each ptp uses two time samples.
        transform = self._score_fft_round*(mass+self._anchor_mass)
        accumulate = 8*np.finfo(float).eps*(terms+1)*mass
        margin = 2*(gain*(transform+accumulate)+residual*self._anchor_mass)
        if isfinite(margin):
            margin = float(np.nextafter(max(_SCAN_TIE_UE, margin), inf))
            self.max_score_margin_ue = max(self.max_score_margin_ue, margin)
        return margin

    def exact(self, design, *, comparison=False):
        clock = process_time_ns()
        result = self._exact(design)
        elapsed = process_time_ns()-clock
        if comparison:
            self.comparison_replays += 1
            self.comparison_cpu_ns += elapsed
        else:
            self.last_exact = True
            self.last_score_margin_ue = 0.
            self.exact_replays += 1
            self.exact_cpu_ns += elapsed
        return result

    def _track_move(self, state):
        layout, mask = state.layout, state.signature[0]
        self.one_bit_moves += (self._previous.get(layout, 0) ^ mask).bit_count() == 1
        self._previous[layout] = mask

    def scalar_policy(self, layout, policy, incumbents):
        self.last_exact = False
        state, score = self._advance_mask(layout, int(policy[::-1], 2), witness=False)
        self._track_move(state)
        self.last_score_margin_ue = self._score_envelope(state)
        if not isfinite(self.last_score_margin_ue):
            self.score_envelope_fallbacks += 1
        elif any(score <= incumbent+max(_SCAN_TIE_UE, self.last_score_margin_ue) for incumbent in incumbents):
            self.incumbent_replays += 1
        else:
            return score
        return float(self.exact((layout, *(int(bit) for bit in policy)))[0][-1])

    def __call__(self, design, *, incumbents=()):
        self.last_exact = False
        state, robust = self._advance(design)
        self._track_move(state)
        self.last_score_margin_ue = self._score_envelope(state)
        return self._peak_pairs(design, state.history, robust, incumbents)

    def _peak_pairs(self, design, waveform, robust, incumbents):
        if not isfinite(self.last_score_margin_ue):
            self.score_envelope_fallbacks += 1
            return self.exact(design)
        if any(robust <= incumbent+max(_SCAN_TIE_UE, self.last_score_margin_ue) for incumbent in incumbents):
            # Comparisons that can promote an incumbent use its original FFT
            # value; sub-picostrain differences never choose the winner here.
            self.incumbent_replays += 1
            return self.exact(design)

        tie = max(_SCAN_TIE_UE, 2*self.last_score_margin_ue)
        if self._corner_envelope is not None:
            screened = self._corner_envelope.reduce(waveform, tie=tie)
            if screened is not None:
                spread, scores, corners, waves, padding = screened
                peaks, troughs, ambiguous = self._position_guard(spread, scores, waves, tie+padding)
                if not ambiguous:
                    return self._restore_boundaries(scores, corners, peaks, troughs)
                # Reapply the original guard with the original operations at
                # a floating-point boundary of the screened calculation.
                self._corner_guard_reductions += 1

        history = (self._distinct_weights @ waveform.reshape(len(self.vertices), -1)).reshape(
            len(self._distinct_weights), 8, self.oracle.bins)
        spread = np.ptp(history, axis=-1)
        corners = spread.argmax(axis=1)
        boundaries = np.arange(len(corners))
        scores = spread[boundaries, corners]
        peaks, troughs, ambiguous = self._position_guard(spread, scores, history[boundaries, corners], tie)
        if ambiguous:
            self.witness_replays += 1
            return self.exact(design)
        return self._restore_boundaries(scores, corners, peaks, troughs)

    @staticmethod
    def _position_guard(spread, scores, waves, margin):
        boundaries = np.arange(len(scores))
        peaks, troughs = waves.argmax(axis=1), waves.argmin(axis=1)
        # Rounded values can also change a sampled row's chosen corner, time,
        # or activation order. Identical mapping rows always share the same
        # witness and are excluded from the ambiguous boundary-order test.
        ambiguous_corners = np.count_nonzero(spread >= scores[:, None]-margin, axis=1) > 1
        ambiguous_peaks = np.count_nonzero(waves >= waves[boundaries, peaks, None]-margin, axis=1) > 1
        ambiguous_troughs = np.count_nonzero(waves <= waves[boundaries, troughs, None]+margin, axis=1) > 1
        uncertain = ambiguous_corners | ambiguous_peaks | ambiguous_troughs
        if margin == _SCAN_TIE_UE:
            uncertain &= scores > _SCAN_TIE_UE
        ambiguous = np.any(uncertain) or np.any(np.diff(np.sort(scores)) <= margin)
        return peaks, troughs, ambiguous

    def _restore_boundaries(self, scores, corners, peaks, troughs):
        index = self._inverse
        scores = scores[index]
        return np.r_[scores, scores.max()], (corners[index], peaks[index], troughs[index])

    def _corner_diagnostics(self):
        envelope = self._corner_envelope
        if envelope is None:
            return {"fast_reduce": False}
        return {"fast_reduce": True, "corner_tests": envelope.tests, "corners_pruned": envelope.pruned,
                "corners_expanded": envelope.expanded, "corner_dense_fallbacks": envelope.dense,
                "corner_guard_reductions": self._corner_guard_reductions,
                "corner_reductions": envelope.tests-envelope.dense-self._corner_guard_reductions}

    def diagnostics(self):
        return {"one_bit_moves": self.one_bit_moves, "incremental_replays": self.incremental_steps,
                "rebases": self.rebases, "exact_fallbacks": self.exact_replays,
                "incumbent_fallbacks": self.incumbent_replays, "witness_fallbacks": self.witness_replays,
                "fallback_cpu_ns": self.exact_cpu_ns, "tie_guard_ue": _SCAN_TIE_UE,
                "comparison_replays": self.comparison_replays, "comparison_cpu_ns": self.comparison_cpu_ns,
                "score_guard": self.score_guard, "score_envelope_fallbacks": self.score_envelope_fallbacks,
                "max_score_margin_ue": self.max_score_margin_ue, **self._corner_diagnostics()}


class _ProjectedPeakReplay(_ScanPeakReplay):
    """Project each cyclic power spectrum directly to the retained boundary histories."""

    def __init__(self, oracle, *, fast_reduce=True, service_triangle=False, exact=None):
        begin = process_time_ns()
        super().__init__(oracle, fast_reduce=fast_reduce, service_triangle=service_triangle, exact=exact)
        vertices = oracle.mappings[self.vertices]
        self.transfers = {
            layout: np.ascontiguousarray(np.einsum("fopc,bp->cbof", kernel.reshape(-1, 8, 5, 2), vertices))
            for layout, kernel in oracle.kernels.items()
        }
        self.response = np.empty_like(next(iter(self.transfers.values()))[0])
        self.work = np.empty_like(self.response)
        self.projected_setup_ns = process_time_ns()-begin
        self.projected_replays = self.projected_power_ns = self.projected_fft_ns = self.vertex_reduce_ns = 0
        self.witness_reduce_ns = self.projected_guard_ns = 0
        self.max_guard_score_error_ue = 0.

    def _project(self, design, *, with_spectrum=False, mask=None):
        self.last_exact = False
        start = process_time_ns()
        if mask is None:
            layout, *policy = design
            policy = np.asarray(policy)
            power = self._exact._power(policy)
            switches = np.count_nonzero(policy[1:] != policy[:-1])+int(policy[0] != policy[-1])
            if switches > self.oracle.cap:
                raise ValueError("The cyclic migration cap excludes this edit")
        else:
            layout = design[0]
            power = self.mask_power(mask)
        clock = process_time_ns()
        self.projected_power_ns += clock-start
        spectrum = rfft(power.T, axis=-1)
        first, second = spectrum
        transfer = self.transfers[layout]
        np.multiply(transfer[0], first, out=self.response)
        np.multiply(transfer[1], second, out=self.work)
        self.response += self.work
        waveform = irfft(self.response, n=self.oracle.bins, axis=-1)
        waveform *= 1e6
        after = process_time_ns()
        self.projected_fft_ns += after-clock
        robust = float(np.ptp(waveform, axis=-1).max())
        self.vertex_reduce_ns += process_time_ns()-after
        self.projected_replays += 1
        if with_spectrum:
            return waveform, robust, spectrum.T
        return waveform, robust

    def compile_mask_score(self, *, power_only=False):
        """Compile the four possible power states of every sample for one service grid."""
        packed_power = self._exact.compile_power()
        if power_only:
            return packed_power

        def score(layout,mask):
            first,second = rfft(packed_power(mask).T,axis=-1)
            transfer = self.transfers[layout]
            np.multiply(transfer[0],first,out=self.response)
            np.multiply(transfer[1],second,out=self.work)
            self.response += self.work
            wave = irfft(self.response,n=self.oracle.bins,axis=-1,overwrite_x=True)
            # Positive scaling commutes with min and max. Scale the two
            # extrema separately to preserve the original rounding order.
            return float((wave.max(axis=-1)*1.e6-wave.min(axis=-1)*1.e6).max())
        return score

    def score(self, design):
        return self._project(design)[1]

    def scalar_policy(self, layout, policy, incumbents):
        design = (layout, *(int(bit) for bit in policy))
        robust = self.score(design)
        if any(robust <= incumbent+_SCAN_TIE_UE for incumbent in incumbents):
            clock = self.exact_cpu_ns
            self.incumbent_replays += 1
            value = float(self.exact(design)[0][-1])
            self.projected_guard_ns += self.exact_cpu_ns-clock
            self.max_guard_score_error_ue = max(self.max_guard_score_error_ue, abs(value-robust))
            return value
        return robust

    def __call__(self, design, *, incumbents=()):
        waveform, robust = self._project(design)
        clock, exact_before = process_time_ns(), self.exact_cpu_ns
        result = self._peak_pairs(design, waveform, robust, incumbents)
        guard = self.exact_cpu_ns-exact_before
        self.witness_reduce_ns += process_time_ns()-clock-guard
        self.projected_guard_ns += guard
        if self.last_exact:
            self.max_guard_score_error_ue = max(self.max_guard_score_error_ue, abs(float(result[0][-1])-robust))
        return result

    def diagnostics(self):
        return {**super().diagnostics(), **self._corner_diagnostics(),
                "projected_replays": self.projected_replays, "projected_setup_ns": self.projected_setup_ns,
                "projected_power_ns": self.projected_power_ns, "projected_fft_ns": self.projected_fft_ns,
                "vertex_reduce_ns": self.vertex_reduce_ns, "witness_reduce_ns": self.witness_reduce_ns,
                "projected_guard_ns": self.projected_guard_ns, "max_guard_score_error_ue": self.max_guard_score_error_ue,
                "projected_outputs": self.response.shape[0]*self.response.shape[1],
                "projected_workspace_bytes": (self.response.nbytes+self.work.nbytes
                                              +sum(transfer.nbytes for transfer in self.transfers.values()))}


def projected_peak_replay(oracle, *, fast_reduce=True, service_triangle=False, exact=None):
    return _ProjectedPeakReplay(oracle, fast_reduce=fast_reduce, service_triangle=service_triangle, exact=exact)


class _BoundedProjectedScore:
    """Screen inverse transforms by the oscillation of a change in cyclic power."""

    def __init__(self, oracle):
        self.model = projected_peak_replay(oracle, fast_reduce=False)
        self.skipped = self.channels = 0
        self.anchors = {layout: OrderedDict() for layout in self.model.transfers}
        self.gains = {}
        self.outputs = self.model.response.shape[0]*self.model.response.shape[1]

    def _gains(self, layout):
        if layout not in self.gains:
            # H0 X0 + H1 X1 = [(H0+H1)(X0+X1) + (H0-H1)(X0-X1)] / 2.
            # The oscillation of an inverse transform is bounded by twice
            # its AC amplitude sum. Count Nyquist twice too (outwards).
            n = self.model.oracle.bins
            left, right = self.model.transfers[layout].reshape(2, self.outputs, -1)
            pair = np.stack((left+right, left-right), axis=1)
            frequency = np.abs(pair[:, :, 1:]).reshape(self.outputs, -1)*(2.e6/n)
            # Equivalently, each changed power sample translates an impulse.
            # Translation preserves its range. Take the tighter bound per row.
            pulse = np.ptp(irfft(pair, n=n, axis=-1), axis=-1)*.5e6
            scale = float((np.abs(left)+np.abs(right)).sum(axis=1).max())*(4.e6/n)
            guard = 256*np.finfo(float).eps*(1+log2(n))*scale
            self.gains[layout] = frequency, pulse, guard
        return self.gains[layout]

    def __call__(self, design):
        model = self.model
        n = model.oracle.bins
        count = self.outputs
        self.channels += count
        if n > 2048 or count > 32:
            return model.score(design)
        layout, *policy = design
        policy = np.asarray(policy)
        power = model._exact._power(policy)
        if np.count_nonzero(policy[1:] != policy[:-1])+int(policy[0] != policy[-1]) > model.oracle.cap:
            raise ValueError("The cyclic migration cap excludes this edit")
        first, second = rfft(power.T, axis=-1)
        transfer = model.transfers[layout]
        np.multiply(transfer[0], first, out=model.response)
        np.multiply(transfer[1], second, out=model.work)
        model.response += model.work
        response = model.response.reshape(count, -1)

        anchors = self.anchors[layout]
        mask = int.from_bytes(policy.astype(np.uint8).tobytes(), "little")
        frequency, pulse, guard = self._gains(layout)
        padding = max(1.e-6, guard*float(np.abs(power).sum()))
        if anchors:
            nearest = min(anchors, key=lambda key: (mask ^ key).bit_count())
            old, old_first, old_second, ranges, old_padding = anchors[nearest]
            a, b = first[1:]-old_first[1:], second[1:]-old_second[1:]
            spectral = frequency @ np.abs(np.concatenate((a+b, a-b)))
            x, y = (power-old).T
            temporal = pulse[:, 0]*np.abs(x+y).sum()+pulse[:, 1]*np.abs(x-y).sum()
            radius = np.minimum(spectral, temporal)+padding+old_padding
            # |range(A+B)-range(A)| <= range(B). Every anchor is a
            # complete original projection, so no update error accumulates.
            upper = ranges+radius
            lower = ranges-radius
            keep = upper >= lower.max()
            survivors = int(keep.sum())
            if 0 < survivors < count and np.isfinite(radius).all():
                anchors.move_to_end(nearest)
                # If many intervals overlap, compute the most promising
                # waveform first. Its exact score tightens the lower bound.
                best = 0.
                if survivors > 4:
                    leader = int(lower.argmax())
                    wave = irfft(response[leader], n=n)
                    wave *= 1.e6
                    best = float(np.ptp(wave))
                    keep &= upper >= best
                    keep[leader] = False
                    survivors = 1+int(keep.sum())
                if keep.any():
                    wave = irfft(response[keep], n=n, axis=-1)
                    wave *= 1.e6
                    best = max(best, float(np.ptp(wave, axis=-1).max()))
                self.skipped += count-survivors
                return best

        wave = irfft(model.response, n=n, axis=-1)
        wave *= 1.e6
        ranges = np.ptp(wave, axis=-1).ravel()
        anchors[mask] = power, first, second, ranges, padding
        if len(anchors) > 8:
            anchors.popitem(last=False)
        return float(ranges.max())


def _time_bound_score(exact, *, correlated):
    """Bound possible winning times after all 40 physical port transforms."""
    oracle = exact._oracle
    bins = oracle.bins
    maps = np.ascontiguousarray(exact._maps.T)
    anchor = maps[0]
    # For every boundary m and positive scale b, write m = b*r + d.
    # The ratios are the kinks of the weighted absolute residual.
    scale = np.ones((len(maps), 6))
    np.divide(maps, anchor, out=scale[:, :5], where=anchor != 0)
    scale[~((scale > .001) & (scale < 1000.))] = 1.
    delta = (maps[:, None, :]-scale[:, :, None]*anchor).reshape(-1, 5)
    absolute = np.abs(delta)
    rounding = 128*np.finfo(float).eps
    round_weights = rounding*(absolute.sum(axis=1).reshape(scale.shape)+scale*np.abs(anchor).sum())
    response = np.empty((40, bins//2+1), dtype=np.complex128)
    corners = np.arange(8)
    work = {"bins":bins, "dense":0, "evaluated":0, "skipped":0}

    def score(design):
        spectrum = rfft(exact._power(design[1:]), axis=0)
        np.einsum("foc,fc->of", oracle.kernels[design[0]], spectrum, out=response)
        ports = irfft(response, n=bins, axis=-1).reshape(8, 5, bins)
        ref = anchor @ ports
        low, high = ref.min(axis=1), ref.max(axis=1)
        span = high-low
        lower = span.max()
        # A winning high/low pair must span at least (lower-osc(d X))/b
        # in r X. Intersect scales, then union all 25 admissible time sets.
        peak = np.max(np.abs(ports), axis=(1,2))[:, None, None]
        pad = 1.e-13 + round_weights*peak
        limits = (lower-pad-(np.ptp(ports, axis=-1) @ absolute.T).reshape(8, -1, 6))/scale
        if correlated:
            # X = v*(r X) + E gives m X = (b+d v)*(r X) + d E even
            # for an inexact v. Use the stronger of the two valid bounds.
            v = ports[corners, :, ref.argmax(axis=1)]-ports[corners, :, ref.argmin(axis=1)]
            v /= np.maximum(span[:, None], 1.e-12)
            residual = ports-v[:, :, None]*ref[:, None, :]
            slope = scale+(v @ delta.T).reshape(8, -1, 6)
            width = (np.ptp(residual, axis=-1) @ absolute.T).reshape(8, -1, 6)
            tolerance = pad + round_weights*np.max(np.abs(residual), axis=(1,2))[:, None, None]
            valid = slope > .001
            np.maximum(limits, np.divide(lower-tolerance-width, slope, where=valid,
                                         out=np.full_like(width, -np.inf)), out=limits)
        need = limits.max(axis=2).min(axis=1)[:, None]
        keep = (ref-low[:, None] >= need) | (high[:, None]-ref >= need)
        count = np.count_nonzero(keep)
        if count == 0 or 2*count >= keep.size:
            work["dense"] += 1
            work["evaluated"] += keep.size
            return float(np.ptp(maps @ ports, axis=-1).max()*1e6)
        work["evaluated"] += count
        work["skipped"] += keep.size-count
        c, t = np.nonzero(keep)
        starts = np.r_[0, 1+np.flatnonzero(c[1:] != c[:-1])]
        histories = ports[c, :, t] @ maps.T
        spread = np.maximum.reduceat(histories, starts, axis=0)-np.minimum.reduceat(histories, starts, axis=0)
        return float(max(lower, spread.max())*1e6)

    score.time_work = work
    score.workspace_bytes = sum(a.nbytes for a in (maps, response, delta, absolute, scale, round_weights, corners))
    return score


def phase_strain_score(oracle, mode):
    """Score all sampled times before the caller decides whether it needs peak witnesses."""
    if mode == "bounded-projected":
        return _BoundedProjectedScore(oracle)
    if mode == "projected":
        return projected_peak_replay(oracle, fast_reduce=False).score

    exact = _FastPeakReplay(oracle)
    maps = exact._maps
    if mode in ("time-bound", "time-residual"):
        return _time_bound_score(exact, correlated=mode == "time-residual")
    if mode in ("full-time-last","full-corner-1","full-corner-2"):
        # Keep all 40 physical port transforms and all 25 boundary maps.
        # Each candidate uses the same service grid and contiguous time axis.
        bins = oracle.bins
        response = np.empty((8*5, bins//2+1), dtype=np.complex128)
        boundaries = np.ascontiguousarray(maps.T)
        tile = {"full-time-last":8, "full-corner-1":1, "full-corner-2":2}[mode]
        histories = np.empty((tile, len(boundaries), bins))
        spreads = np.empty((8,len(boundaries)))

        def full_time_last(design):
            spectrum = rfft(exact._power(design[1:]), axis=0)
            np.einsum("foc,fc->of", oracle.kernels[design[0]], spectrum, out=response)
            ports = irfft(response, n=bins, axis=-1).reshape(8, 5, bins)
            if tile == 8:
                np.matmul(boundaries, ports, out=histories)
                np.ptp(histories, axis=-1, out=spreads)
            else:
                for offset in range(0,8,tile):
                    group = slice(offset,offset+tile)
                    np.matmul(boundaries, ports[group], out=histories)
                    np.ptp(histories, axis=-1, out=spreads[group])
            return float(spreads.max()*1e6)

        full_time_last.workspace_bytes = sum(v.nbytes for v in (response,boundaries,histories,spreads))
        return full_time_last
    if mode == "retained":
        from cyclelab.opt.accelerate import boundary_hull_certificate

        retained = boundary_hull_certificate(oracle.mappings)["retained"]
        maps = np.ascontiguousarray(maps[:, retained])
    elif mode != "full":
        raise ValueError("Unknown Pareto phase scoring mode")

    def score(design):
        histories = (exact._ports(design) @ maps).reshape(oracle.bins, 8, maps.shape[1])
        return float(np.ptp(histories, axis=0).max()*1e6)

    return score


class _TimeBlockEnvelope:
    """Evaluate a mixed waveform only where either extremum can still occur."""

    WIDTH = 16

    def __init__(self, corners, bins):
        self.corners, self.bins = corners, bins
        self.full, self.tail = divmod(bins, self.WIDTH)
        self.blocks = self.full+bool(self.tail)
        self.offsets = np.arange(self.WIDTH)
        self.lengths = np.minimum(self.WIDTH, bins-self.WIDTH*np.arange(self.blocks))
        self.tests = self.reductions = self.dense = 0
        self.blocks_evaluated = self.blocks_pruned = self.points_evaluated = self.points_pruned = 0
        self.padding_points = 0

    def _limits(self, waveform):
        shape = (*waveform.shape[:-1], self.blocks)
        high, low = np.empty(shape), np.empty(shape)
        tiles = waveform[..., :self.full*self.WIDTH].reshape(*waveform.shape[:-1], self.full, self.WIDTH)
        np.max(tiles, axis=-1, out=high[..., :self.full])
        np.min(tiles, axis=-1, out=low[..., :self.full])
        if self.tail:
            remainder = waveform[..., -self.tail:]
            high[..., -1], low[..., -1] = remainder.max(axis=-1), remainder.min(axis=-1)
        return high, low

    def reduce(self, waveform):
        self.tests += 1
        probe = self.corners.range_probe(waveform)
        if probe is None:
            self.dense += 1
            return None
        range_upper, known_hi, known_lo, padding = probe
        margin = _SCAN_TIE_UE+padding
        corner_keep = range_upper+padding >= (known_hi-known_lo).max(axis=1)[:, None]-_SCAN_TIE_UE
        boundary, corner = np.nonzero(corner_keep)
        if not corner_keep.any(axis=1).all():
            self.dense += 1
            return None

        vertex_max, vertex_min = self._limits(waveform)
        weights = self.corners.weights[boundary]
        high = np.einsum("pv,vpb->pb", weights, vertex_max[:, corner], optimize=False)
        low = np.einsum("pv,vpb->pb", weights, vertex_min[:, corner], optimize=False)
        # Exclude a block only if neither extremum nor a time tie can live there.
        keep = (high >= known_hi[boundary, corner, None]-margin) | (low <= known_lo[boundary, corner, None]+margin)
        pair, block = np.nonzero(keep)
        points = int(self.lengths[block].sum())
        if not keep.any(axis=1).all() or 2*points >= len(boundary)*self.bins:
            self.dense += 1
            return None

        times = block[:, None]*self.WIDTH+self.offsets
        valid = times < self.bins
        values = np.einsum("pv,vpt->pt", weights[pair],
                           waveform[:, corner[pair, None], np.minimum(times, self.bins-1)], optimize=False)
        if self.tail:
            maxima, minima = np.where(valid, values, -np.inf), np.where(valid, values, np.inf)
        else:
            maxima = minima = values
        top, bottom = maxima.max(axis=1), minima.min(axis=1)
        starts = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1])+1]
        peaks, troughs = np.maximum.reduceat(top, starts), np.minimum.reduceat(bottom, starts)
        spread = np.full(corner_keep.shape, -np.inf)
        spread[boundary, corner] = peaks-troughs
        corners = spread.argmax(axis=1)
        scores = spread[self.corners.boundaries, corners]
        self.reductions += 1
        self.blocks_evaluated += len(block)
        self.blocks_pruned += keep.size-len(block)
        self.points_evaluated += points
        self.points_pruned += len(boundary)*self.bins-points
        self.padding_points += len(block)*self.WIDTH-points
        if (np.any(np.count_nonzero(spread >= scores[:, None]-margin, axis=1) > 1)
                or np.any(np.diff(np.sort(scores)) <= margin)):
            return scores, corners, None, None

        # The retained blocks are in original time order. Checking their near
        # extrema also includes ties between different blocks of one winner.
        winning_block = corner[pair] == corners[boundary[pair]]
        selected = np.flatnonzero(winning_block)
        groups = pair[selected]
        first = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1])+1]
        near_hi = np.count_nonzero(valid[selected] & (values[selected] >= peaks[groups, None]-margin), axis=1)
        near_lo = np.count_nonzero(valid[selected] & (values[selected] <= troughs[groups, None]+margin), axis=1)
        if np.any(np.add.reduceat(near_hi, first) > 1) or np.any(np.add.reduceat(near_lo, first) > 1):
            return scores, corners, None, None
        hi_times = times[selected, maxima[selected].argmax(axis=1)]
        lo_times = times[selected, minima[selected].argmin(axis=1)]
        peak = np.minimum.reduceat(np.where(top[selected] == peaks[groups], hi_times, self.bins), first)
        trough = np.minimum.reduceat(np.where(bottom[selected] == troughs[groups], lo_times, self.bins), first)
        return scores, corners, peak, trough


class _TimeBlockPeakReplay(_ProjectedPeakReplay):
    def __init__(self, oracle):
        super().__init__(oracle)
        self._time_blocks = (None if self._corner_envelope is None else _TimeBlockEnvelope(self._corner_envelope, oracle.bins))
        self.time_block_tie_fallbacks = 0

    def _peak_pairs(self, design, waveform, robust, incumbents):
        if self._time_blocks is None or any(robust <= incumbent+_SCAN_TIE_UE for incumbent in incumbents):
            return super()._peak_pairs(design, waveform, robust, incumbents)
        screened = self._time_blocks.reduce(waveform)
        if screened is None:
            return super()._peak_pairs(design, waveform, robust, incumbents)
        scores, corners, peaks, troughs = screened
        if peaks is None:
            self.witness_replays += 1
            self.time_block_tie_fallbacks += 1
            return self.exact(design)
        return self._restore_boundaries(scores, corners, peaks, troughs)

    def diagnostics(self):
        result = super().diagnostics()
        envelope = self._time_blocks
        result.update(time_block_replays=self.projected_replays, time_block_fft_ns=self.projected_fft_ns,
                      time_block_reduce_ns=self.witness_reduce_ns, time_block_guard_ns=self.projected_guard_ns,
                      time_block_fft_fallbacks=self.incumbent_replays+self.witness_replays,
                      time_block_tie_fallbacks=self.time_block_tie_fallbacks, time_blocks_enabled=envelope is not None)
        if envelope is not None:
            result.update(time_block_width=envelope.WIDTH, time_block_tests=envelope.tests,
                          time_block_reductions=envelope.reductions, time_block_dense_fallbacks=envelope.dense,
                          time_blocks_evaluated=envelope.blocks_evaluated, time_blocks_pruned=envelope.blocks_pruned,
                          time_points_evaluated=envelope.points_evaluated, time_points_pruned=envelope.points_pruned,
                          time_block_padding_points=envelope.padding_points)
        return result


def time_block_peak_replay(oracle):
    return _TimeBlockPeakReplay(oracle)


class _ContiguousPeakReplay:
    """Replay all physical ports and boundary samples with time on the last axis."""

    def __init__(self, oracle):
        clock = process_time_ns()
        self.oracle = oracle
        self._exact = _FastPeakReplay(oracle)
        self.kernels = {layout: np.ascontiguousarray(kernel.transpose(2, 1, 0))
                        for layout, kernel in oracle.kernels.items()}
        self.response = np.empty_like(next(iter(self.kernels.values()))[0])
        self.work = np.empty_like(self.response)
        # Byte comparisons retain separately calibrated rows even when their
        # directions or coefficients happen to be close in floating point.
        distinct, mapping = {}, []
        for index, row in enumerate(oracle.mappings):
            key = row.tobytes()
            if key not in distinct:
                distinct[key] = len(distinct), index
            mapping.append(distinct[key][0])
        self.inverse = np.asarray(mapping, dtype=np.intp)
        self.boundaries = np.arange(len(distinct))
        self.maps = np.ascontiguousarray(oracle.mappings[[index for _, index in distinct.values()]])
        self.waveform = np.empty((8, len(distinct), oracle.bins), dtype=float)
        self.roundoff_ue = 64e6*np.finfo(float).eps*float(np.abs(self.maps).sum(axis=1).max())
        self.contiguous_setup_ns = process_time_ns()-clock
        self.contiguous_replays = self.contiguous_power_ns = self.contiguous_fft_ns = self.contiguous_reduce_ns = 0
        self.exact_replays = self.incumbent_replays = self.witness_replays = self.exact_cpu_ns = 0
        self.contiguous_guard_ns = 0
        self.max_guard_score_error_ue = 0.
        self.last_exact = False

    def exact(self, design):
        clock = process_time_ns()
        result = self._exact(design)
        self.last_exact = True
        self.exact_replays += 1
        self.exact_cpu_ns += process_time_ns()-clock
        return result

    def __call__(self, design, *, incumbents=()):
        self.last_exact = False
        clock = process_time_ns()
        layout, *policy = design
        policy = np.asarray(policy)
        power = self._exact._power(policy)
        switches = np.count_nonzero(policy[1:] != policy[:-1])+int(policy[0] != policy[-1])
        if switches > self.oracle.cap:
            raise ValueError("The cyclic migration cap excludes this edit")
        fft_start = process_time_ns()
        self.contiguous_power_ns += fft_start-clock
        first, second = rfft(power.T, axis=-1)
        kernel = self.kernels[layout]
        np.multiply(kernel[0], first, out=self.response)
        np.multiply(kernel[1], second, out=self.work)
        self.response += self.work
        ports = irfft(self.response, n=self.oracle.bins, axis=-1).reshape(8, 5, self.oracle.bins)
        reduce_start = process_time_ns()
        self.contiguous_fft_ns += reduce_start-fft_start
        self.contiguous_replays += 1

        np.matmul(self.maps, ports, out=self.waveform)
        high, low = self.waveform.max(axis=-1), self.waveform.min(axis=-1)
        spread = (high-low).T
        corners = spread.argmax(axis=1)
        scores = spread[self.boundaries, corners]*1e6
        robust = float(scores.max())
        # The guard also covers a changed summation order in the channel mix.
        magnitude = max(float(ports.max()), -float(ports.min()))
        margin = _SCAN_TIE_UE+self.roundoff_ue*magnitude
        if any(robust <= incumbent+margin for incumbent in incumbents):
            self.incumbent_replays += 1
        else:
            waves = self.waveform[corners, self.boundaries]
            waves *= 1e6
            peaks, troughs, ambiguous = _ScanPeakReplay._position_guard(spread*1e6, scores, waves, margin)
            if not ambiguous:
                index = self.inverse
                result = np.r_[scores[index], robust], (corners[index], peaks[index], troughs[index])
                self.contiguous_reduce_ns += process_time_ns()-reduce_start
                return result
            self.witness_replays += 1
        self.contiguous_reduce_ns += process_time_ns()-reduce_start
        exact_before = self.exact_cpu_ns
        result = self.exact(design)
        self.contiguous_guard_ns += self.exact_cpu_ns-exact_before
        self.max_guard_score_error_ue = max(self.max_guard_score_error_ue, abs(float(result[0][-1])-robust))
        return result

    def diagnostics(self):
        return {"contiguous_replays": self.contiguous_replays, "tie_guard_ue": _SCAN_TIE_UE,
                "contiguous_setup_ns": self.contiguous_setup_ns, "contiguous_power_ns": self.contiguous_power_ns,
                "contiguous_fft_ns": self.contiguous_fft_ns, "contiguous_reduce_ns": self.contiguous_reduce_ns,
                "contiguous_guard_ns": self.contiguous_guard_ns, "max_guard_score_error_ue": self.max_guard_score_error_ue,
                "exact_fallbacks": self.exact_replays, "fallback_cpu_ns": self.exact_cpu_ns,
                "incumbent_fallbacks": self.incumbent_replays, "witness_fallbacks": self.witness_replays,
                "boundary_count": len(self.inverse), "distinct_boundary_count": len(self.boundaries),
                "contiguous_workspace_bytes": (self.response.nbytes+self.work.nbytes+self.waveform.nbytes+self.maps.nbytes
                                               +sum(kernel.nbytes for kernel in self.kernels.values()))}


def contiguous_peak_replay(oracle):
    return _ContiguousPeakReplay(oracle)


def _flip_intervals(flips, n):
    """Decode the connected runs of a cyclic XOR mask, merging touching edits."""
    full = (1 << n)-1
    if flips == full:
        return ((0, n),)
    previous = ((flips << 1) & full) | (flips >> (n-1))
    starts, stops = flips & ~previous, previous & ~flips
    if starts.bit_count() > 2:
        return None
    intervals = []
    while starts:
        first = starts & -starts
        left = first.bit_length()-1
        following = stops & -first
        following = following if following else stops
        last = following & -following
        length = (last.bit_length()-1-left) % n
        intervals.append((left, length))
        starts ^= first
        stops ^= last
    return tuple(intervals)


class _IntervalWaveform:
    """One cyclic prefix of task and internal edge deltas per fixed anchor."""

    def __init__(self, oracle, layout, vertices, plan):
        self.state = _SparseWaveform(oracle, layout, vertices, plan | {"max_fused_bits": None})
        self.n = self.state.jobs
        self.task, self.rise, self.fall = np.split(self.state.terms, 3)
        self.prefix = np.zeros((self.n+1, *self.state.history.shape))
        self.base = np.empty_like(self.state.history)
        self.waveform = np.empty_like(self.base)
        self.anchor = None
        self.previous_anchor = None
        self.anchor_ns = self.score_ns = self.anchor_count = self.interval_scores = 0
        self.cache_hits = 0

    def reanchor(self, center):
        clock = process_time_ns()
        previous = self.previous_anchor
        if self.anchor is not None:
            self.previous_anchor = self.anchor, self.bits, self.prefix, self.base
            if previous is None:
                self.prefix = np.zeros_like(self.prefix)
                self.base = np.empty_like(self.base)
            else:
                old_center, old_bits, self.prefix, self.base = previous
                if center == old_center:
                    self.anchor, self.bits = old_center, old_bits
                    self.cache_hits += 1
                    self.anchor_ns += process_time_ns()-clock
                    return
        self.anchor = center
        self.bits = _gate_e_bits(center, self.n)
        self.base[:] = self.state.projected_history(self.bits)
        delta = self.prefix[1:]
        np.multiply(self.task, np.asarray([1-2*bit for bit in self.bits])[:, None, None, None], out=delta)
        for k, bit in enumerate(self.bits):
            if bit > self.bits[k-1]:
                delta[k] += self.fall[k]
                delta[k] -= self.rise[k]
            elif bit < self.bits[k-1]:
                delta[k] += self.rise[k]
                delta[k] -= self.fall[k]
        np.cumsum(delta, axis=0, out=delta)
        self.anchor_count += 1
        self.anchor_ns += process_time_ns()-clock

    def evaluate(self, center, intervals):
        if self.anchor != center:
            self.reanchor(center)
        clock = process_time_ns()
        value, prefix, n = self.waveform, self.prefix, self.n
        value[:] = self.base
        for left, length in intervals:
            end = left+length
            value += prefix[min(n, end)]
            value -= prefix[left]
            if end > n:
                value += prefix[end-n]
            if length == n:
                continue
            right = end % n
            # At entry swap the internal edge delta for a current-bit flip.
            bit, previous = self.bits[left], self.bits[left-1]
            edge = self.fall[left] if bit else self.rise[left]
            if bit == previous:
                value += edge
            else:
                value -= edge
            # At exit only the preceding bit flips.
            bit, previous = self.bits[right], self.bits[right-1]
            edge = self.rise[right] if bit else self.fall[right]
            if bit == previous:
                value += edge
            else:
                value -= edge
        robust = float(np.ptp(value, axis=-1).max())
        self.interval_scores += 1
        self.score_ns += process_time_ns()-clock
        return value, robust

    def workspace_bytes(self):
        anchor = self.prefix.nbytes+self.base.nbytes
        return (anchor*(1+int(self.previous_anchor is not None)) + self.state.terms.nbytes
                +self.waveform.nbytes+self.state.history.nbytes)


class _PrefixPeakReplay(_ScanPeakReplay):
    def __init__(self, oracle, *, fast_reduce=False):
        super().__init__(oracle, fast_reduce=fast_reduce)
        self.fast_reduce_requested = fast_reduce
        self.interval_states = {}
        self.oracle_jobs = len(oracle.trace["releases_ms"])
        self.build_ns = self.reduce_ns = self.outside = 0

    def __call__(self, design, *, center, incumbents=()):
        self.last_exact = False
        layout = design[0]
        mask = sum(int(bit) << task for task, bit in enumerate(design[1:]))
        intervals = _flip_intervals(center ^ mask, self.oracle_jobs) if center is not None else None
        if intervals is None:
            self.outside += 1
            return self.exact(design)
        if layout not in self.interval_states:
            clock = process_time_ns()
            self.interval_states[layout] = _IntervalWaveform(self.oracle, layout, self.vertices, self.plan)
            self.build_ns += process_time_ns()-clock
        waveform, robust = self.interval_states[layout].evaluate(center, intervals)
        clock, exact_before = process_time_ns(), self.exact_cpu_ns
        result = self._peak_pairs(design, waveform, robust, incumbents)
        self.reduce_ns += process_time_ns()-clock-(self.exact_cpu_ns-exact_before)
        return result

    def diagnostics(self):
        states = tuple(self.interval_states.values())
        result = {"pulse_build_ns": self.build_ns, "anchor_ns": sum(state.anchor_ns for state in states),
                "anchors": sum(state.anchor_count for state in states), "prefix_score_ns": sum(state.score_ns for state in states),
                "anchor_cache_hits": sum(state.cache_hits for state in states),
                "witness_reduce_ns": self.reduce_ns, "prefix_scores": sum(state.interval_scores for state in states),
                "outside_prefix": self.outside, "fft_fallbacks": self.exact_replays-self.outside,
                "fft_cpu_ns": self.exact_cpu_ns, "incumbent_fallbacks": self.incumbent_replays,
                "witness_fallbacks": self.witness_replays, "tie_guard_ue": _SCAN_TIE_UE,
                "waveform_workspace_bytes": sum(state.workspace_bytes() for state in states)}
        if self.fast_reduce_requested:
            result.update(self._corner_diagnostics())
        return result


def prefix_peak_replay(oracle, *, fast_reduce=False):
    return _PrefixPeakReplay(oracle, fast_reduce=fast_reduce)


def peak_replay(oracle, *, single_grid=False):
    accelerated = getattr(oracle, "shared_waveform_replay", None)
    return _FastPeakReplay(oracle,single_grid=single_grid) if accelerated is None else accelerated
