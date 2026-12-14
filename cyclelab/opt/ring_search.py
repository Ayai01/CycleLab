from collections import Counter, OrderedDict
from functools import lru_cache
from hashlib import sha256
from heapq import heapify, heappop, heappush, nsmallest
from itertools import combinations, islice
from math import inf, isfinite, isqrt, log, sqrt
from random import Random
from struct import pack
from time import monotonic_ns, process_time_ns
import numpy as np
from scipy.fft import irfft, rfft
from cyclelab.opt.affine import power_basis, schedule_vector
from cyclelab.opt.affine import _two_switch_candidates
from cyclelab.opt.contract import candidate_id, fixed_heat_power, task_compute_powers
from cyclelab.opt.implicit import _initial_node, _Neighborhood, _switch_count
from cyclelab.opt.streamed import _SCAN_TIE_UE, _BoundaryBasisReplay, _FastPeakReplay, _MeasuredPortReplay, _SelectiveWitnessReplay, _design, _policy_vectors, _replay_peak_pairs
from cyclelab.opt.witness import _WitnessDirect, _WitnessRows, _half_features
_TOLERANCE_UE = 1e-6
_AFFINE_PADDING_UE = 1e-6
_TWO_SWITCH_PROJECTION_PADDING_UE = .1*_TOLERANCE_UE
_TWO_SWITCH_SIEVE_SAMPLE_CAP = 24
_TWO_SWITCH_SIEVE_SCOPE_CAP = 2
_TWO_SWITCH_REFINE_REPLAYS = (8, 20)
_TWO_SWITCH_REFINE_COLUMN_CAP = 192
_TWO_SWITCH_PROBE_LIMIT = 32
_TWO_SWITCH_COMPLEMENT_ERROR_CAP_UE = .25*_TOLERANCE_UE
_TWO_SWITCH_BATCH_SAMPLES = 96
_TWO_SWITCH_BATCH_COLUMNS = 512
_TWO_SWITCH_BATCH_REPLAYS = 8
_TWO_SWITCH_COARSE_ROWS = 16
_TWO_SWITCH_TILE_WIDTH = 4
_TWO_SWITCH_COMPETING_GRID_COLUMNS = 32
_TWO_SWITCH_COMPETING_GRID_BINS = 1024
_ROWS_PER_REPLAY = 6
_RETAINED_ROWS = 64
_ESCAPE_ATTEMPTS = 24
_CHIP_LABELS = str.maketrans("01", "AB")
_INTERVAL_BOUND_GROUP_BYTES = 2*1024**2
_DEFERRED_BOUND_JOURNAL_BYTES = 2*1024**2
_DEFERRED_BOUND_WINDOW = 32
_INITIAL_LOOKUP_BLOCK = 8
_INITIAL_LOOKUP_ROWS = 128
_INTERVAL_BOUND_SCOPES = {"champion-xor-cyclic-interval", "exact-switch-cyclic-neighborhood"}


def _candidate(layout, mask, n):
    return candidate_id(_design(layout, int(mask), n))


class _TransferRows(OrderedDict):
    """Preserve the exact LRU order, constructing a transferred row only on demand."""

    def __init__(self, bank, work):
        super().__init__(bank.rows)
        self.model, self.work = bank.model, work

    def queue(self, key):
        if key not in self:
            self.work["transfer_queued"] += 1
            self[key] = None
            if len(self)>_RETAINED_ROWS:
                self.popitem(last=False)
            return True
        return False

    def __getitem__(self, key):
        row = super().__getitem__(key)
        if row is None:
            boundary, *pair = key
            row = self.model.mappings[boundary] @ self.model.port_difference(tuple(pair))
            if not np.isfinite(row).all():
                raise ArithmeticError("A transferred witness contains a nonfinite coefficient")
            self[key] = row
            self.work["transfer_used"] += 1
        return row

    def values(self):
        return (self[key] for key in self)


class _OpeningPhase:
    """Cache the original sampled complex exponentials for both layouts."""

    def __init__(self, angular):
        self.work = Counter()
        self.phase = lru_cache(maxsize=192)(lambda t: np.exp(t*angular))

    def difference(self, first, last, weight):
        return (self.phase(last)-self.phase(first))*weight


class _WitnessBank:
    def __init__(self, oracle, layout, spectrum, *, port_cache_bytes=0, port_sample_bytes=0, direct=None):
        self.model = _WitnessRows(oracle, layout, spectrum, port_cache_bytes=port_cache_bytes,
                                  port_sample_bytes=port_sample_bytes, direct=direct)
        self.rows = OrderedDict()
        self.two_switch_rows = self.opening_rows = None
        self.active_rows = 0
        self.transferred_rows = 0

    def remember(self, key, row):
        if key in self.rows:
            self.rows.move_to_end(key)
            return False
        if not np.isfinite(row).all():
            raise ArithmeticError("A ring witness contains a nonfinite amplitude coefficient")
        self.rows[key] = row
        if len(self.rows) > _RETAINED_ROWS:
            self.rows.popitem(last=False)
        return True

    def learn(self, design, scores, extrema, *, selection=None, audit=False, limit=_ROWS_PER_REPLAY, source=None):
        if source is None:
            source = np.r_[1., schedule_vector(design[1:])]
        order = None
        if selection is not None:
            scores, extrema, order = selection
        corners, peaks, troughs = extrema
        rows, keys, generated = [], [], []
        builder = self.two_switch_rows or self.opening_rows
        blocked_pulse = isinstance(builder, _BlockedPulseRows)
        generated_rows = self.model.rows(scores, extrema, source, boundary_order=order, row_builder=builder)
        for boundary, row in islice(generated_rows, limit):
            if blocked_pulse:
                builder.check_source_row(row)
            first, last = sorted((int(peaks[boundary]), int(troughs[boundary])))
            key = int(boundary), int(corners[boundary]), first, last
            kept = self.remember(key, row)
            if audit:
                generated.append((key, kept))
            if kept:
                rows.append(row)
                keys.append(key)
                self.active_rows += 1
        return rows, keys, generated

    def transfer(self, key):
        boundary, corner, first, last = key
        if key in self.rows:
            return None
        # The time and corner indices transfer. The other layout must form
        # its own coefficients from its thermal kernel.
        pair = corner, first, last
        builder = self.two_switch_rows or self.opening_rows
        row = (self.model.mappings[boundary] @ self.model.port_difference(pair) if builder is None
               else builder(boundary, pair))
        if self.remember(key, row):
            self.transferred_rows += 1
            return row
        return None


class _ProjectedPairRows:
    """Project one corner-boundary kernel before evaluating a sampled time pair."""

    def __init__(self, model, phase, spectrum_mass, work):
        self.model, self.phase, self.spectrum_mass, self.work = model, phase, spectrum_mass, work
        self.transfers = {}
        # The allowance also covers the packed dot product with twice as many real terms.
        self.roundoff = 32*(model.spectrum.shape[1]+16)*np.finfo(float).eps

    def projected_transfer(self, boundary, corner):
        key = boundary, corner
        model = self.model
        if key not in self.transfers:
            kernel, mapping = model.kernel[:, corner], model.mappings[boundary]
            magnitude = 2.*np.einsum("fpc,p,fc,f->", np.abs(kernel), np.abs(mapping), self.spectrum_mass, model.weight)
            self.transfers[key] = (np.einsum("fpc,p->fc", kernel, mapping)
                                   if self.roundoff*magnitude <= _TWO_SWITCH_PROJECTION_PADDING_UE else None)
        return self.transfers[key]

    def __call__(self, boundary, pair):
        corner, first, last = pair
        model = self.model
        transfer = self.projected_transfer(boundary, corner)
        if transfer is not None:
            weight = (self.phase(last)-self.phase(first))*model.weight
            row = self.evaluate(transfer, weight)
            if np.isfinite(row).all():
                self.work["projected_attempts"] += 1
                return row
        self.work["direct_rows"] += 1
        return model.mappings[boundary] @ model.port_difference(pair)

    def evaluate(self, transfer, weight):
        return (self.model.spectrum @ (transfer*weight[:, None]).ravel()).real.copy()


class _PackedPairRows(_ProjectedPairRows):
    """Compute only the real part of the projected witness contraction."""

    @staticmethod
    def pack(spectrum):
        terms = spectrum.shape[1]
        packed = np.empty((len(spectrum), 2*terms), dtype=np.float64)
        packed[:, :terms] = spectrum.real
        np.negative(spectrum.imag, out=packed[:, terms:])
        return packed, np.empty(2*terms, dtype=packed.dtype)

    def __init__(self, model, phase, spectrum_mass, work, packed):
        super().__init__(model, phase, spectrum_mass, work)
        self.deferred_pack = packed if isinstance(packed, list) else None
        if self.deferred_pack is None:
            self.spectrum, self.argument = packed

    def unpack(self):
        if self.deferred_pack is not None:
            if not self.deferred_pack:
                before = process_time_ns()
                self.deferred_pack.append(self.pack(self.model.spectrum))
                self.work["packed_prepare_cpu_ns"] += process_time_ns()-before
            self.spectrum, self.argument = self.deferred_pack[0]
            self.deferred_pack = None

    def evaluate(self, transfer, weight):
        product = (transfer*weight[:, None]).ravel()
        terms = len(product)
        self.unpack()
        self.argument[:terms] = product.real
        self.argument[terms:] = product.imag
        self.work["packed_rows"] += 1
        return self.spectrum @ self.argument

    def sampled_rows(self, boundary, corner, samples):
        transfer = self.projected_transfer(boundary, corner)
        if transfer is None:
            return None
        reference, *times = samples
        phase = np.stack([self.phase(time) for time in times])-self.phase(reference)
        phase *= self.model.weight
        product = (phase[:, :, None]*transfer).reshape(len(times), -1)
        packed = np.concatenate((product.real, product.imag), axis=1)
        self.unpack()
        rows = (self.spectrum @ packed.T).T
        return rows if np.isfinite(rows).all() else None


class _TwoSwitchHullReplay(_SelectiveWitnessReplay):
    """Use the certified hull for scores and restrict learning to its retained rows."""

    def __init__(self, exact, *, count_layouts=False):
        super().__init__(exact, _SelectiveWitnessReplay.counters())
        self.limit = min(self.limit, len(self.vertices))
        self.reduced_by_layout = Counter() if count_layouts else None

    def witness_order(self, scores):
        return self.vertices[np.argsort(-scores[self.vertices], kind="stable")]

    def _choose(self, scores, spreads, extrema, waves, upper, rounding, eligible, needed, incumbents):
        # Only the robust objective must preserve the original boundary order.
        # Learning from the retained witnesses alone need not recover a prefix
        # that also contains dominated boundaries.
        result, reason = super()._choose(scores, spreads, extrema, waves, upper, rounding, None, needed, incumbents)
        if result is not None:
            corners, peaks, troughs = extrema
            for boundary in self.vertices:
                margin = 2*rounding[boundary]
                if np.count_nonzero(spreads[boundary] >= scores[boundary]-margin) != 1:
                    return None, "fallback_position"
                wave = waves[boundary]
                margin *= 1e-6
                if (np.count_nonzero(wave >= wave[peaks[boundary]]-margin) != 1
                        or np.count_nonzero(wave <= wave[troughs[boundary]]+margin) != 1):
                    return None, "fallback_position"
        return result, reason

    def __call__(self, design, full, eligible, needed, incumbents):
        scores, extrema, selection = super().__call__(design, full, eligible, needed, incumbents)
        if selection is not None and self.reduced_by_layout is not None:
            self.reduced_by_layout[design[0]] += 1
        witnessed_scores, witnessed_extrema = (scores, extrema) if selection is None else selection[:2]
        return scores, extrema, (witnessed_scores, witnessed_extrema, self.witness_order(witnessed_scores))


class _TwoSwitchPulseRows(_ProjectedPairRows):
    """Build sampled witness coefficients by summing the circular impulse response."""

    @staticmethod
    def pulse_geometry(oracle):
        trace, dt = oracle.trace, oracle.dt
        releases = trace["releases_ms"]
        duration = trace["compute_ms"]
        durations = [duration]*len(releases) if isinstance(duration, (int, float)) else duration
        setup = trace["setup_slot_ms"]
        first = np.r_[[round((t+setup)/dt) for t in releases], [round(t/dt) for t in releases]]
        end = np.r_[[round((t+setup+d)/dt) for t, d in zip(releases, durations, strict=True)], first[:len(releases)]]
        return (1-end, end-first, np.asarray(task_compute_powers(trace, len(releases))), trace["setup_energy_mJ"]/setup)

    def __init__(self, model, phase, spectrum_mass, work, geometry):
        super().__init__(model, phase, spectrum_mass, work)
        self.offset, self.width, self.power, self.setup = geometry
        self.periods = {}
        self.pulse_roundoff = 64*(2*model.bins+16)*np.finfo(float).eps
        self.total_pulse_power = float(np.abs(self.power).sum())+len(self.power)*abs(self.setup)
        self.baseline_power = model.spectrum[0].reshape(-1, 2)

    def _compile_period(self, boundary, corner):
        model = self.model
        kernel, mapping = model.kernel[:, corner], model.mappings[boundary]
        mass = 2.*np.einsum("fpc,p,fc,f->", np.abs(kernel), np.abs(mapping), self.spectrum_mass, model.weight)
        spectral_error = self.roundoff*mass
        if not spectral_error <= _TWO_SWITCH_PROJECTION_PADDING_UE:
            return None
        transfer = np.einsum("fpc,p->fc", kernel, mapping)
        impulse = irfft(transfer, n=model.bins, axis=0).T
        # The doubled prefix covers a wrapped pulse in one interval. The error
        # allowance covers both endpoints and both reconstructions of that sum.
        impulse_mass = float(np.abs(impulse).sum())*self.total_pulse_power
        if not spectral_error+self.pulse_roundoff*impulse_mass <= _TWO_SWITCH_PROJECTION_PADDING_UE:
            return None
        baseline = irfft(np.einsum("fc,fc->f", transfer, self.baseline_power), n=model.bins)
        prefix = np.zeros((2, 2*model.bins+1))
        np.cumsum(np.tile(impulse, (1, 2)), axis=1, out=prefix[:, 1:])
        if not np.isfinite(prefix).all() or not np.isfinite(baseline).all():
            return None
        self.work["pulse_periods"] += 1
        return baseline, prefix

    def __call__(self, boundary, pair):
        corner, first, last = pair
        key = boundary, corner
        if key not in self.periods:
            self.periods[key] = self._compile_period(boundary, corner)
        table = self.periods[key]
        if table is None:
            self.work["pulse_fallback_attempts"] += 1
            return super().__call__(boundary, pair)
        baseline, prefix = table
        left = (np.array([[first], [last]])+self.offset) % self.model.bins
        values = prefix[:, left+self.width]-prefix[:, left]
        change = values[:, 1, :]-values[:, 0, :]
        n = len(self.power)
        row = np.empty(3*n+1)
        row[0] = baseline[last]-baseline[first]
        row[1:n+1] = (change[1, :n]-change[0, :n])*self.power
        row[n+1:2*n+1] = change[1, n:]*self.setup
        row[2*n+1:] = change[0, n:]*self.setup
        self.work["pulse_attempts"] += 1
        return row


class _BlockedPulseRows(_PackedPairRows):
    """Use separate local and block-total prefixes for a guarded cyclic pulse integral."""

    fused_period = False

    @staticmethod
    def gamma(operations):
        error = operations*np.finfo(float).eps
        return error/(1-error)

    def __init__(self, model, phase, spectrum_mass, work, packed, geometry, block_size):
        start = process_time_ns()
        super().__init__(model, phase, spectrum_mass, work, packed)
        self.offset, self.width, self.power, self.setup = geometry
        self.block_size = block_size
        self.blocks = (2*model.bins+block_size-1)//block_size
        self.periods = {}
        self.last_row = None
        self.baseline_power = model.spectrum[0].reshape(-1, 2)
        n = len(self.power)
        self.pulse_power = float(np.abs(self.power).sum())+n*abs(self.setup)
        self.width_power = float(np.abs(self.power) @ self.width[:n])+abs(self.setup)*int(self.width[n:].sum())
        local = self.gamma(block_size)
        totals = self.gamma(self.blocks)
        merge = self.gamma(1)
        self.prefix_error = (local+totals+local*totals)*(1+merge)+merge
        self.work["blocked_pulse_setup_cpu_ns"] += process_time_ns()-start

    def blocked_prefix(self, impulse):
        rows, bins = impulse.shape
        doubled = 2*bins
        blocks = np.zeros((rows, self.blocks, self.block_size))
        storage = blocks.reshape(rows, -1)
        storage[:, :bins], storage[:, bins:doubled] = impulse, impulse
        np.cumsum(blocks, axis=-1, out=blocks)
        previous = np.cumsum(blocks[:, :-1, -1], axis=1)
        blocks[:, 1:] += previous[:, :, None]
        prefix = np.zeros((rows, doubled+1))
        prefix[:, 1:] = storage[:, :doubled]
        return prefix

    def _compile_period(self, boundary, corner):
        model = self.model
        if self.fused_period:
            mapping = model.mappings[boundary]
            row_mass, base_mass, impulse_mass = np.abs(mapping) @ self.port_mass(corner)
            # Guard the additional five-port reduction before reusing the
            # same mass in the projected-row and impulse certificates.
            extra = 1+self.gamma(2*len(mapping)+8)
            row_mass, base_mass, impulse_mass = row_mass*extra, base_mass*extra, impulse_mass*extra
            transfer = (np.einsum("fpc,p->fc", model.kernel[:, corner], mapping)
                        if self.roundoff*row_mass <= _TWO_SWITCH_PROJECTION_PADDING_UE else None)
            self.transfers[boundary, corner] = transfer
        else:
            transfer = self.projected_transfer(boundary, corner)
            envelope = np.einsum("fpc,p->fc", np.abs(model.kernel[:, corner]), np.abs(model.mappings[boundary]))
            weight = envelope*model.weight[:, None]
            row_mass = 2.*float(weight.ravel() @ self.spectrum_mass.ravel())
            base_mass = float(weight.ravel() @ np.abs(self.baseline_power).ravel())
            impulse_mass = float(weight.sum())*self.width_power
        fft_error = 2*self.gamma(64*(int(model.bins).bit_length()+1))*(base_mass+impulse_mass)
        spectral = self.roundoff*row_mass+fft_error
        if not isfinite(spectral):
            return None, "nonfinite"
        if transfer is None or spectral > _TWO_SWITCH_PROJECTION_PADDING_UE:
            return None, "spectral"
        if self.fused_period:
            wave = self.period_waveforms(transfer[:, None, :])[0]
            impulse, baseline = wave[:2], wave[2]
        else:
            impulse = irfft(transfer, n=model.bins, axis=0).T
        doubled_mass = 2.*float(np.abs(impulse).sum())*(1+self.gamma(2*model.bins))
        # Four endpoints form the two sampled pulse values. Include the
        # subtractions across endpoints, times and chips and the pulse scaling.
        integral = 4*(self.prefix_error+8*np.finfo(float).eps)*doubled_mass*self.pulse_power
        error = float(np.nextafter((spectral+integral)*(1+self.gamma(4*len(self.power)+16)), inf))
        if not isfinite(error):
            return None, "nonfinite"
        if error > _TWO_SWITCH_PROJECTION_PADDING_UE:
            return None, "integral"
        if not self.fused_period:
            baseline = irfft(np.einsum("fc,fc->f", transfer, self.baseline_power), n=model.bins)
        prefix = self.blocked_prefix(impulse)
        if not np.isfinite(prefix).all() or not np.isfinite(baseline).all():
            return None, "nonfinite"
        self.work["blocked_pulse_max_error_ue"] = max(self.work["blocked_pulse_max_error_ue"], error)
        return (baseline, prefix), None

    def period(self, boundary, corner):
        key = boundary, corner
        if key not in self.periods:
            start = process_time_ns()
            table, reason = self._compile_period(boundary, corner)
            self.periods[key] = table
            self.work["blocked_pulse_period_attempts"] += 1
            self.work["blocked_pulse_periods" if reason is None else "blocked_pulse_guard_"+reason] += 1
            self.work["blocked_pulse_compile_cpu_ns"] += process_time_ns()-start
        return self.periods[key]

    def sampled_pulse_rows(self, boundary, corner, samples):
        table = self.period(boundary, corner)
        if table is None:
            return None
        baseline, prefix = table
        indices = np.asarray(samples, dtype=np.intp)
        left = (indices[:, None]+self.offset) % self.model.bins
        values = prefix[:, left+self.width]-prefix[:, left]
        change = values[:, 1:, :]-values[:, :1, :]
        n = len(self.power)
        rows = np.column_stack((baseline[indices[1:]]-baseline[indices[0]],
                                (change[1, :, :n]-change[0, :, :n])*self.power,
                                change[1, :, n:]*self.setup, change[0, :, n:]*self.setup))
        return rows if np.isfinite(rows).all() else None

    def __call__(self, boundary, pair):
        self.last_row = None
        self.work["blocked_pulse_row_attempts"] += 1
        corner, first, last = pair
        table = self.period(boundary, corner)
        if table is not None:
            start = process_time_ns()
            baseline, prefix = table
            left = (np.array([[first], [last]])+self.offset) % self.model.bins
            values = prefix[:, left+self.width]-prefix[:, left]
            change = values[:, 1, :]-values[:, 0, :]
            n = len(self.power)
            row = np.empty(3*n+1)
            row[0] = baseline[last]-baseline[first]
            row[1:n+1] = (change[1, :n]-change[0, :n])*self.power
            row[n+1:2*n+1] = change[1, n:]*self.setup
            row[2*n+1:] = change[0, n:]*self.setup
            finite = np.isfinite(row).all()
            self.work["blocked_pulse_evaluate_cpu_ns"] += process_time_ns()-start
            if finite:
                self.work["blocked_pulse_rows"] += 1
                self.last_row = row
                return row
        self.work["blocked_pulse_fallback_rows"] += 1
        return super().__call__(boundary, pair)

    def check_source_row(self, row):
        if self.last_row is not None and row is not self.last_row:
            self.work["blocked_pulse_source_fallbacks"] += 1


class _SharedPortPulseRows(_BlockedPulseRows):
    """Reuse each corner's port integrals when learning a new boundary witness."""

    def __init__(self, *args):
        super().__init__(*args)
        self.port_periods = {}
        self.witness_limit = _ROWS_PER_REPLAY

    def port_period(self, corner):
        if corner in self.port_periods:
            return self.port_periods[corner]
        clock = process_time_ns()
        model = self.model
        kernel = model.kernel[:, corner]
        bins, ports = int(model.bins), kernel.shape[1]
        if self.fused_period:
            row_mass, base_mass, impulse_mass = self.port_mass(corner).T
            wave = self.period_waveforms(kernel)
            impulse, baseline = wave[:, :2], wave[:, 2]
        else:
            weighted = np.abs(kernel)*model.weight[:, None, None]
            row_mass = 2.*np.einsum("fpc,fc->p", weighted, self.spectrum_mass)
            base_mass = np.einsum("fpc,fc->p", weighted, np.abs(self.baseline_power))
            impulse_mass = weighted.sum(axis=(0, 2))*self.width_power
            impulse = irfft(kernel, n=bins, axis=0).transpose(1, 2, 0)
        spectral_error = self.roundoff*row_mass + 2*self.gamma(64*(bins.bit_length()+1))*(base_mass+impulse_mass)
        doubled_mass = 2.*np.abs(impulse).sum(axis=(1, 2))*(1+self.gamma(2*bins))
        integral_error = 4*(self.prefix_error+8*np.finfo(float).eps)*doubled_mass*self.pulse_power
        error = ((spectral_error+integral_error)*(1+self.gamma(4*len(self.power)+16))
                 + self.gamma(4*ports+16)*(row_mass+2*base_mass+4*doubled_mass*self.pulse_power))
        table = None
        if np.isfinite(error).all() and np.isfinite(impulse).all():
            if not self.fused_period:
                baseline = irfft(np.einsum("fpc,fc->fp", kernel, self.baseline_power), n=bins, axis=0).T
            prefix = self.blocked_prefix(impulse.reshape(-1, bins)).reshape(ports, 2, -1)
            if np.isfinite(baseline).all() and np.isfinite(prefix).all():
                table = baseline, prefix, error
        self.port_periods[corner] = table
        self.work["shared_port_tables"] += int(table is not None)
        self.work["shared_port_compile_cpu_ns"] += process_time_ns()-clock
        return table

    def __call__(self, boundary, pair):
        corner, first, last = pair
        if (boundary, corner) in self.periods:
            return super().__call__(boundary, pair)
        clock = process_time_ns()
        mapping = self.model.mappings[boundary]
        table = self.port_period(corner)
        self.work["shared_port_attempts"] += 1
        if table is not None:
            baseline, prefix, port_error = table
            error = float(np.nextafter((np.abs(mapping) @ port_error)*(1+self.gamma(2*len(mapping))), inf))
            if isfinite(error) and error <= _TWO_SWITCH_PROJECTION_PADDING_UE:
                left = (np.array([[first], [last]])+self.offset) % self.model.bins
                values = prefix[:, :, left+self.width]-prefix[:, :, left]
                change = np.einsum("p,pcw->cw", mapping, values[:, :, 1]-values[:, :, 0])
                n = len(self.power)
                row = np.concatenate(([(baseline[:, last]-baseline[:, first]) @ mapping],
                                      (change[1, :n]-change[0, :n])*self.power,
                                      change[1, n:]*self.setup, change[0, n:]*self.setup))
                if np.isfinite(row).all():
                    self.last_row = None
                    self.work["shared_port_rows"] += 1
                    self.work["shared_port_max_error_ue"] = max(self.work["shared_port_max_error_ue"], error)
                    self.work["shared_port_cpu_ns"] += process_time_ns()-clock
                    return row
        self.work["shared_port_fallbacks"] += 1
        self.work["shared_port_cpu_ns"] += process_time_ns()-clock
        return super().__call__(boundary, pair)


class _UnifiedPortPulseRows(_SharedPortPulseRows):
    """Project an already certified corner table for a batch of sampled rows."""

    def period(self, boundary, corner):
        key = boundary, corner
        if key not in self.periods:
            start = process_time_ns()
            table = self.port_period(corner)
            self.work["unified_port_table_calls"] += 1
            self.work["unified_port_table_cpu_ns"] += process_time_ns()-start
            if table is not None:
                begin = process_time_ns()
                baseline, prefix, port_error = table
                mapping = self.model.mappings[boundary]
                error = float(np.nextafter((np.abs(mapping) @ port_error)*(1+self.gamma(2*len(mapping))), inf))
                if isfinite(error) and error <= _TWO_SWITCH_PROJECTION_PADDING_UE:
                    base = np.einsum("p,pt->t", mapping, baseline)
                    integral = np.einsum("p,pct->ct", mapping, prefix)
                    if np.isfinite(base).all() and np.isfinite(integral).all():
                        self.periods[key] = base, integral
                        self.work["blocked_pulse_period_attempts"] += 1
                        self.work["blocked_pulse_periods"] += 1
                        self.work["blocked_pulse_compile_cpu_ns"] += process_time_ns()-begin
                        self.work["blocked_pulse_max_error_ue"] = max(self.work["blocked_pulse_max_error_ue"], error)
                        self.work["unified_port_projections"] += 1
        return super().period(boundary, corner)


class _BoundaryFirstPulseRows(_UnifiedPortPulseRows):
    """Compile a single boundary until a corner needs shared port integrals."""

    def __init__(self, *args):
        super().__init__(*args)
        self.first_boundaries = {}

    def first_boundary(self, boundary, corner):
        if corner not in self.first_boundaries:
            self.first_boundaries[corner] = boundary
            self.work["boundary_first_scalar_corners"] += 1
        return self.first_boundaries[corner] == boundary

    def port_period(self, corner):
        if corner not in self.port_periods:
            self.work["boundary_first_promoted_corners"] += 1
        return super().port_period(corner)

    def period(self, boundary, corner):
        if self.first_boundary(boundary, corner):
            return _BlockedPulseRows.period(self, boundary, corner)
        return super().period(boundary, corner)

    def __call__(self, boundary, pair):
        if self.first_boundary(boundary, pair[0]):
            self.work["boundary_first_scalar_rows"] += 1
            return _BlockedPulseRows.__call__(self, boundary, pair)
        return super().__call__(boundary, pair)


class _FusedPeriodPulseRows(_BoundaryFirstPulseRows):
    """Reuse a corner's spectral envelopes and transform its period arrays together."""

    fused_period = True

    def __init__(self, *args):
        super().__init__(*args)
        self.masses = {}
        factors = np.stack((2*self.spectrum_mass, np.abs(self.baseline_power),
                            np.full_like(self.spectrum_mass, self.width_power)), axis=-1)
        factors *= self.model.weight[:, None, None]
        self.mass_factors = factors.reshape(-1, 3)

    def port_mass(self, corner):
        if corner not in self.masses:
            coefficients = np.abs(self.model.kernel[:, corner]).transpose(1, 0, 2)
            mass = coefficients.reshape(len(coefficients), -1) @ self.mass_factors
            self.masses[corner] = mass*(1+self.gamma(len(self.mass_factors)+16))
            self.work["fused_period_mass_tables"] += 1
        else:
            self.work["fused_period_mass_hits"] += 1
        return self.masses[corner]

    def period_waveforms(self, kernel):
        count = kernel.shape[1]
        terms = np.empty((count, 3, len(kernel)), dtype=kernel.dtype)
        terms[:, :2] = kernel.transpose(1, 2, 0)
        terms[:, 2] = np.einsum("fpc,fc->pf", kernel, self.baseline_power)
        self.work["fused_period_transforms"] += 1
        return irfft(terms, n=self.model.bins, axis=-1)


class _IntervalBounds:
    """Bracket the legacy binary dot product for a cyclic interval XOR domain."""

    def __init__(self, ordinals, center, n, shifts, counts):
        self.ordinals, self.center = ordinals, center
        self.starts = np.maximum(ordinals-2, 0)//(n-1)
        self.ends = self.starts+np.maximum(ordinals-2, 0) % (n-1)+1
        self._init_guard(n, shifts, counts, len(ordinals))

    def _init_guard(self, n, shifts, counts, size):
        self.n, self.shifts, self.counts = n, shifts, counts
        self.error = np.zeros(size)
        self.owner = np.zeros(size, dtype=np.int64)
        self.groups = {}
        self.used_bytes = self.serial = 0

    def envelope(self, domain, positions):
        value, error = domain.lower[positions], self.error[positions]
        lo = np.where(error > 0, np.maximum(0., np.nextafter(value-error, -inf)), value)
        hi = np.where(error > 0, np.nextafter(value+error, inf), value)
        return lo, hi

    def _bounds(self, rows, positions):
        n = self.n
        kind = self.ordinals[positions]
        partial = kind >= 2
        base, delta, _, _ = _interval_deltas(
            rows, self.center, n, self.starts[positions[partial]], self.ends[positions[partial]], self.shifts)
        values = np.empty((len(rows), len(positions)))
        values[:, partial] = base[:, None]+delta
        values[:, kind == 0] = base[:, None]
        if np.any(kind == 1):
            bits = ((np.uint64(self.center) >> self.shifts) & np.uint64(1)).astype(np.int8)
            previous = np.roll(bits, 1)
            task = rows[:, 1:n+1] @ (1-bits)
            edge = rows[:, n+1:2*n+1] @ (bits < previous) + rows[:, 2*n+1:] @ (bits > previous)
            values[:, kind == 1] = (rows[:, 0]+task+edge)[:, None]
        amplitude = np.abs(values).max(axis=0)
        return np.nextafter(amplitude-_AFFINE_PADDING_UE, -inf)

    def _dense(self, domain, rows, positions, reason):
        clock = process_time_ns()
        lower, evaluated = domain.dense_lower(rows, positions)
        self.counts["dense_fallback_cpu_ns"] += process_time_ns()-clock
        pairs = len(rows)*evaluated
        self.counts["dense_fallback_pairs"] += pairs
        self.counts[reason+"_fallback_pairs"] += pairs
        domain.matrix_pairs += pairs
        return lower

    def refine_bounds(self, domain, positions, reason):
        if not len(positions):
            return
        owners = self.owner[positions]
        for group in np.unique(owners[owners != 0]):
            target = positions[owners == group]
            rows, original = self.groups[group]
            # Preserve the original batch shape and column order on both GEMM paths.
            lower = self._dense(domain, rows, original, reason)
            domain.lower[target] = lower[np.searchsorted(original, target)]
            self.error[target] = 0.
            self.owner[target] = 0

    def _collect(self):
        active = set(self.owner[self.owner != 0])
        for group in self.groups.keys()-active:
            rows, positions = self.groups.pop(group)
            self.used_bytes -= rows.nbytes+positions.nbytes

    def roundoff(self, rows):
        # The prefix path uses differences of two 2n-term cumulative sums,
        # endpoint corrections and a baseline. Bound both roundoff paths by
        # the row L1 magnitudes with room for cancellation and outward rounding.
        scale = max(float(np.abs(rows).sum(axis=1).max()), 1.)
        return 128*(3*self.n+1)*np.finfo(float).eps*scale

    def apply(self, domain, rows, positions, source_rows=None):
        error = self.roundoff(rows)
        if not isfinite(error) or error > .1*_TOLERANCE_UE:
            self.refine_bounds(domain, positions, "compatibility")
            lower = self._dense(domain, rows, positions, "compatibility")
            old = domain.lower[positions]
            domain.lower[positions] = np.maximum(old, lower)
            return int(np.count_nonzero(lower > old))
        clock = process_time_ns()
        lower = self._bounds(rows, positions)
        self.counts["prefix_cpu_ns"] += process_time_ns()-clock
        self.counts["prefix_pairs"] += len(rows)*len(positions)
        return self._merge_estimate(domain, rows, positions, lower, error)

    def _merge_estimate(self, domain, rows, positions, lower, error):
        lo = np.maximum(0., np.nextafter(lower-error, -inf))
        hi = np.maximum(0., np.nextafter(lower+error, inf))
        old_lo, old_hi = self.envelope(domain, positions)
        ambiguous = (hi > old_lo) & (lo <= old_hi)
        if np.any(ambiguous):
            exact = self._dense(domain, rows, positions, "update")
            # Compare the exact new value with prior owners if a rounded
            # proposal could change the winner of the maximum.
            overlaps = (exact > old_lo) & (exact <= old_hi)
            self.refine_bounds(domain, positions[overlaps], "update")
            selected = exact > domain.lower[positions]
            target = positions[selected]
            domain.lower[target] = exact[selected]
            self.error[target], self.owner[target] = 0., 0
            return len(target)
        selected = lo > old_hi
        target = positions[selected]
        if not len(target):
            return 0
        self._collect()
        group_bytes = rows.nbytes+2*positions.size
        if self.used_bytes+group_bytes > _INTERVAL_BOUND_GROUP_BYTES:
            exact = self._dense(domain, rows, positions, "memory")
            domain.lower[target] = exact[selected]
            self.error[target], self.owner[target] = 0., 0
        else:
            self.serial += 1
            self.groups[self.serial] = rows.copy(), positions.astype(np.uint16)
            self.used_bytes += group_bytes
            self.counts["retained_group_bytes_peak"] = max(self.counts["retained_group_bytes_peak"], self.used_bytes)
            domain.lower[target] = lower[selected]
            self.error[target], self.owner[target] = error, self.serial
        return len(target)

    def _merge_dense(self, domain, positions, exact):
        approximate = self.error[positions] > 0
        if np.any(approximate):
            lo, hi = self.envelope(domain, positions)
            overlaps = approximate & (exact > lo) & (exact <= hi)
            self.refine_bounds(domain, positions[overlaps], "update")
        selected = exact > domain.lower[positions]
        target = positions[selected]
        domain.lower[target] = exact[selected]
        self.error[target], self.owner[target] = 0., 0
        return len(target)

    def prune(self, domain):
        active = np.flatnonzero(domain.pending & (self.error > 0))
        keep = domain.upper-domain.lower > _TOLERANCE_UE
        if not len(active):
            domain.pending &= keep
            return
        lo, hi = self.envelope(domain, active)
        lo_keep = domain.upper-lo > _TOLERANCE_UE
        hi_keep = domain.upper-hi > _TOLERANCE_UE
        uncertain = active[lo_keep & ~hi_keep]
        self.refine_bounds(domain, uncertain, "prune")
        keep[active] = hi_keep
        keep[uncertain] = domain.upper-domain.lower[uncertain] > _TOLERANCE_UE
        domain.pending &= keep

    def next(self, domain, threshold):
        active = np.flatnonzero(domain.pending)
        if not np.any(self.error[active]):
            index = int(active[domain.lower[active].argmin()])
            return index, float(domain.lower[index])
        lo, hi = self.envelope(domain, active)
        competing = active[lo <= hi.min()]
        if len(competing) > 1:
            self.refine_bounds(domain, competing, "sort")
        index = int(competing[domain.lower[competing].argmin()])
        lo, hi = self.envelope(domain, index)
        if threshold is not None and lo < threshold <= hi:
            self.refine_bounds(domain, np.array([index]), "prune")
            return index, float(domain.lower[index])
        return index, float(lo)

    def remaining_lower(self, domain):
        remaining = np.flatnonzero(~domain.exact)
        if not len(remaining):
            return domain.upper
        lo, hi = self.envelope(domain, remaining)
        lower = min(domain.upper, float(lo.min()))
        if (domain.champion is not None
                and domain.upper-lower > _TOLERANCE_UE >= domain.upper-float(hi.min())):
            uncertain = remaining[(domain.upper-lo > _TOLERANCE_UE) & (domain.upper-hi <= _TOLERANCE_UE)]
            self.refine_bounds(domain, uncertain, "closure")
            lower = min(domain.upper, float(self.envelope(domain, remaining)[0].min()))
        return lower


class _InitialLookupCache:
    """Memoize each layout's per-witness block tables in reusable slots."""

    def __init__(self, n, counts):
        self.n, self.counts = n, counts
        self.blocks = []
        offset = 0
        for first in range(0, n, _INITIAL_LOOKUP_BLOCK):
            width = min(_INITIAL_LOOKUP_BLOCK, n-first)
            features = _half_features(width+1).reshape(-1, 3, width+1)
            # Drop the predecessor's own coefficients but keep the migration
            # into the first real task that its bit determines.
            projected = np.ascontiguousarray(features[:, :, 1:]).reshape(len(features), 3*width)
            self.blocks.append((first, width, offset, projected))
            offset += len(features)
        self.tables = np.empty((_INITIAL_LOOKUP_ROWS, offset))
        self.window = OrderedDict()
        self.free = list(range(_INITIAL_LOOKUP_ROWS-1, -1, -1))
        counts["cache_capacity_bytes"] += self.tables.nbytes
        counts["cache_layout_peak_bytes"] = max(counts["cache_layout_peak_bytes"], self.tables.nbytes)

    def indices(self, masks):
        indices = []
        for first, width, offset, _ in self.blocks:
            tasks = (masks >> np.uint64(self.n-first-width)) & np.uint64((1 << width)-1)
            # The first task sees the last bit of the previous period.
            previous = (masks >> np.uint64(self.n-first)) if first else masks
            code = ((previous & np.uint64(1)) << np.uint64(width)) | tasks
            indices.append(code.astype(np.intp)+offset)
        return indices

    def slots(self, source_rows):
        missing = {}
        for row in source_rows:
            key = id(row)
            if key in self.window:
                self.window.move_to_end(key)
                self.counts["cache_hits"] += 1
            else:
                missing[key] = row
                self.counts["cache_misses"] += 1
        if missing:
            clock = process_time_ns()
            selected = []
            for key, row in missing.items():
                if self.free:
                    slot = self.free.pop()
                else:
                    _, (slot, _) = self.window.popitem(last=False)
                    self.counts["cache_evictions"] += 1
                # Holding the original array also keeps its identity unique.
                self.window[key] = slot, row
                selected.append(slot)
            terms = np.asarray(tuple(missing.values()))[:, 1:].reshape(-1, 3, self.n)
            for first, width, offset, features in self.blocks:
                coefficients = terms[:, :, first:first+width].reshape(len(terms), 3*width)
                self.tables[selected, offset:offset+len(features)] = coefficients @ features.T
            self.counts["cache_compile_cpu_ns"] += process_time_ns()-clock
            used_rows = len(self.window)
            self.counts["cache_window_rows_peak"] = max(self.counts["cache_window_rows_peak"], used_rows)
            bytes_per_row = (self.tables.shape[1]+3*self.n+1)*self.tables.itemsize
            self.counts["cache_window_bytes_peak"] = max(
                self.counts["cache_window_bytes_peak"], used_rows*bytes_per_row)
        return np.fromiter((self.window[id(row)][0] for row in source_rows), dtype=np.intp, count=len(source_rows))


class _InitialLookupBounds(_IntervalBounds):
    """Use lookup only during installation and keep exact decisions thereafter."""

    def __init__(self, masks, n, shifts, cache):
        self._init_guard(n, shifts, cache.counts, len(masks))
        self.cache = cache
        self.indices = cache.indices(masks)
        self.initial = True
        self.counts["scopes"] += 1

    def _accept_dense(self, domain, rows, positions, fallback=None):
        if fallback is None:
            exact, evaluated = domain.dense_lower(rows, positions)
            pairs = len(rows)*evaluated
            domain.matrix_pairs += pairs
            self.counts["tail_dense_pairs"] += pairs
        else:
            exact = self._dense(domain, rows, positions, fallback)
        return self._merge_dense(domain, positions, exact)

    def apply(self, domain, rows, positions, source_rows=None):
        if not self.initial:
            return self._accept_dense(domain, rows, positions)
        if len(positions) < 8*len(self.indices):
            return self._accept_dense(domain, rows, positions, "sparse")
        scale = max(float(np.abs(rows).sum(axis=1).max()), 1.)
        # Bound the difference of both binary reductions, including the block
        # sums and the final subtraction of the original scientific padding.
        error = 8*rows.shape[1]*np.finfo(float).eps*scale
        if rows.dtype != np.float64 or not isfinite(error) or error > .1*_TOLERANCE_UE:
            return self._accept_dense(domain, rows, positions, "compatibility")
        clock = process_time_ns()
        slots = self.cache.slots(source_rows)[:, None]
        values = np.broadcast_to(rows[:, :1], (len(rows), len(positions))).copy()
        for index in self.indices:
            values += self.cache.tables[slots, index[positions]]
        lower = np.nextafter(np.abs(values).max(axis=0)-_AFFINE_PADDING_UE, -inf)
        self.counts["lookup_cpu_ns"] += process_time_ns()-clock
        self.counts["lookup_pairs"] += len(rows)*len(positions)
        return self._merge_estimate(domain, rows, positions, lower, error)


class _ActiveColumnBounds(_IntervalBounds):
    """Skip idle GEMM columns during installation, using the legacy key guard."""

    def __init__(self, size, n, shifts, counts):
        self._init_guard(n, shifts, counts, size)
        self.initial = True
        self.columns = self.policies = None
        counts["scopes"] += 1

    def finish(self):
        self.initial = False
        self.columns = self.policies = None

    def _active_matrix(self, domain, positions):
        if self.columns is None:
            if domain.vectors is None:
                self.policies = _policy_vectors(domain.masks[positions], self.shifts)
            elif positions[-1]-positions[0]+1 == len(positions):
                self.policies = domain.vectors[:, positions[0]:positions[-1]+1]
            else:
                self.policies = domain.vectors[:, positions]
            self.columns = positions
            self.counts["packs"] += 1
            return self.policies, None
        # The pending set only shrinks. Reuse the matrix when no column has
        # left it, and slice away inactive ends without another policy copy.
        if len(positions) == len(self.columns):
            return self.policies, None
        subset = np.searchsorted(self.columns, positions)
        first, last = subset[0], subset[-1]+1
        removed = last-first-len(positions)
        if removed >= max(64, (last-first+7)//8):
            self.policies = self.policies[:, subset]
            self.columns = positions
            self.counts["packs"] += 1
            return self.policies, None
        self.policies = self.policies[:, first:last]
        self.columns = self.columns[first:last]
        return self.policies, subset-first if removed else None

    def apply(self, domain, rows, positions, source_rows=None):
        size = len(domain.masks)
        pending = len(positions)
        # Keep the legacy skinny GEMM and only pay for a pack when a full
        # candidate matrix would use materially more columns.
        legacy_full = pending >= min(1_024, size//2)
        if not self.initial or not legacy_full or size-pending < max(64, (size+7)//8):
            exact, evaluated = domain.dense_lower(rows, positions)
            domain.matrix_pairs += len(rows)*evaluated
            return self._merge_dense(domain, positions, exact)
        scale = max(float(np.abs(rows).sum(axis=1).max()), 1.)
        error = 8*rows.shape[1]*np.finfo(float).eps*scale
        if rows.dtype != np.float64 or not isfinite(error) or error > .1*_TOLERANCE_UE:
            exact = self._dense(domain, rows, positions, "compatibility")
            return self._merge_dense(domain, positions, exact)
        clock = process_time_ns()
        policies, subset = self._active_matrix(domain, positions)
        self.counts["packing_cpu_ns"] += process_time_ns()-clock
        evaluated = policies.shape[1]
        clock = process_time_ns()
        values = np.abs(rows @ policies).max(axis=0)
        if subset is not None:
            values = values[subset]
        lower = np.nextafter(values-_AFFINE_PADDING_UE, -inf)
        self.counts["packed_gemm_cpu_ns"] += process_time_ns()-clock
        pairs = len(rows)*evaluated
        skipped = size-evaluated
        domain.matrix_pairs += pairs
        self.counts["packed_batches"] += 1
        self.counts["packed_pairs"] += pairs
        self.counts["reference_matrix_pairs"] += len(rows)*size
        self.counts["skipped_columns"] += skipped
        self.counts["skipped_pairs"] += len(rows)*skipped
        return self._merge_estimate(domain, rows, positions, lower, error)


class _FiniteDomain:
    """Maintain monotone lower bounds and exact incumbents for one fixed mask set."""

    def __init__(self, layout, scope, masks, vectors, n, observed, center=None, *, exact_score=None,
                 exact_champion=False, interval_bounds=None, observation_order=None, scope_work=None,
                 score_compare=None, bulk_masks=False):
        self.layout, self.scope, self.n, self.center = layout, scope, n, center
        self.masks, self.vectors = masks, vectors
        self.exact_score = exact_score
        self.score_compare = score_compare
        self.interval_bounds = interval_bounds
        self.positions = (dict(zip(masks.tolist(),range(len(masks)))) if bulk_masks else
                          {int(mask): position for position, mask in enumerate(masks)})
        if not self.positions or len(self.positions) != len(masks):
            raise ValueError("A ring domain must contain distinct admissible policies")
        self.lower = np.zeros(len(masks))
        self.pending = np.ones(len(masks), dtype=bool)
        self.exact = np.zeros(len(masks), dtype=bool)
        self.upper, self.champion = inf, None
        self.rows_applied = self.pending_pairs = self.matrix_pairs = self.tightened = 0
        if observation_order is None or exact_score is not None:
            for mask, value in observed.items():
                self.observe(mask, value, prune=False)
        else:
            self._seed_observations(observed, observation_order, scope_work)
        if exact_champion and self.champion is not None:
            self.upper = exact_score(self.champion)
        self.prune()

    def _seed_observations(self, observed, observation_order, work):
        clock = process_time_ns()
        if len(observed) <= len(self.positions):
            known = [(position, mask, value) for mask, value in observed.items()
                     if (position := self.positions.get(mask)) is not None]
        else:
            known = [(position, mask, value) for mask, position in self.positions.items()
                     if (value := observed.get(mask)) is not None]
        if known:
            positions = [row[0] for row in known]
            self.exact[positions] = True
            self.pending[positions] = False
            if self.score_compare is None:
                _, self.champion, self.upper = min(known, key=lambda row: (row[2], observation_order[row[1]]))
            else:
                self.champion = self.score_compare.minimum(
                    self.layout, (row[1] for row in known), "domain-seed", observation_order.__getitem__)
                self.upper = observed[self.champion]
        work["scopes"] += 1
        work["original_scan"] += len(observed)
        work["indexed_scan"] += min(len(observed), len(self.positions))
        work["reused"] += len(known)
        work["join_ns"] += process_time_ns()-clock

    def observe(self, mask, value, *, prune=True):
        position = self.positions.get(mask)
        if position is None:
            return
        if self.interval_bounds is not None and self.interval_bounds.error[position] > 0:
            lo, hi = self.interval_bounds.envelope(self, position)
            if lo <= value+_AFFINE_PADDING_UE < hi:
                self.interval_bounds.refine_bounds(self, np.array([position]), "prune")
        compare = self.score_compare
        contradiction = (self.lower[position] > value+_AFFINE_PADDING_UE if compare is None else
                         compare.offset_cut(self.layout, mask, self.lower[position], _AFFINE_PADDING_UE,
                                            "domain-observe-bound", above=True))
        if contradiction:
            raise ArithmeticError("A finite-domain lower bound exceeds a full ring replay")
        self.exact[position] = True
        self.pending[position] = False
        if self.interval_bounds is not None:
            self.interval_bounds.owner[position] = 0
            self.interval_bounds.error[position] = 0.
        if self.exact_score is not None and self.champion is not None and abs(value-self.upper) <= _SCAN_TIE_UE:
            value = self.exact_score(mask)
            self.upper = self.exact_score(self.champion)
        if compare is None:
            improved = value < self.upper
        else:
            observed = compare.ledger.observed[self.layout]
            improved = self.champion is None or compare.less(
                (self.layout, mask), (self.layout, self.champion), "domain-incumbent")
            value = observed[mask]
            if self.champion is not None:
                self.upper = observed[self.champion]
        if improved:
            self.upper, self.champion = value, mask
            if prune:
                self.prune()

    def prune(self):
        if self.champion is not None:
            if self.interval_bounds is None:
                if self.score_compare is not None:
                    self.upper = self.score_compare.domain_upper(
                        self.layout, self.champion, self.lower, self.pending, "domain-prune")
                self.pending &= self.upper-self.lower > _TOLERANCE_UE
            else:
                self.interval_bounds.prune(self)

    def dense_lower(self, rows, positions):
        if self.vectors is None:
            self.vectors = _policy_vectors(self.masks, self.interval_bounds.shifts)
        if len(positions) < min(1_024, len(self.masks)//2):
            values = np.abs(rows @ self.vectors[:, positions]).max(axis=0)
            evaluated = len(positions)
        else:
            values = np.abs(rows @ self.vectors).max(axis=0)[positions]
            evaluated = len(self.masks)
        return np.maximum(np.nextafter(values-_AFFINE_PADDING_UE, -inf), 0.), evaluated

    def pending_positions(self):
        return np.flatnonzero(self.pending)

    def apply(self, rows, has_cpu):
        if not rows:
            return
        positions = self.pending_positions()
        if not len(positions):
            return
        matrix = np.asarray(rows)
        for first in range(0, len(matrix), 8):
            if not has_cpu():
                break
            selected = matrix[first:first+8]
            if first:
                positions = self.pending_positions()
            if not len(positions):
                break
            self.rows_applied += len(selected)
            self.pending_pairs += len(positions)*len(selected)
            if self.interval_bounds is None:
                lower, evaluated = self.dense_lower(selected, positions)
                previous = self.lower[positions]
                self.matrix_pairs += evaluated*len(selected)
                self.tightened += int(np.count_nonzero(lower > previous))
                self.lower[positions] = np.maximum(previous, lower)
            else:
                self.tightened += self.interval_bounds.apply(self, selected, positions, rows[first:first+8])
            self.prune()

    def next(self, *, threshold=None):
        if not self.pending.any():
            return None
        if self.interval_bounds is None:
            index = int(np.where(self.pending, self.lower, inf).argmin())
            lower = float(self.lower[index])
        else:
            index, lower = self.interval_bounds.next(self, threshold)
        return int(self.masks[index]), lower

    def evidence(self):
        if self.interval_bounds is None:
            remaining = self.lower[~self.exact]
            floor = float(remaining.min()) if len(remaining) else inf
            if self.score_compare is not None and self.champion is not None:
                self.upper = self.score_compare.domain_upper(self.layout, self.champion, floor, True, "domain-close")
            lower = min(self.upper, floor)
        else:
            lower = self.interval_bounds.remaining_lower(self)
        gap = self.upper-lower if self.champion is not None else None
        return {
            "layout": self.layout, "scope": self.scope,
            "center": _candidate(self.layout, self.center, self.n) if self.center is not None else None,
            "candidate": _candidate(self.layout, self.champion, self.n) if self.champion is not None else None,
            "lower_ue": lower, "upper_ue": self.upper if self.champion is not None else None,
            "gap_ue": gap, "closed": gap is not None and gap <= _TOLERANCE_UE,
            "denominator": len(self.masks), "replayed_in_domain": int(self.exact.sum()),
            "pending": int(self.pending.sum()), "rows_applied": self.rows_applied,
            "pending_candidate_row_pairs": self.pending_pairs, "matrix_candidate_row_pairs": self.matrix_pairs,
            "tightened_candidates": self.tightened,
        }


class _TwoSwitchPrefixDomain(_FiniteDomain):
    """Price the exact two-switch masks in cyclic interval enumeration order."""

    def __init__(self, layout, scope, masks, vectors, n, observed, *args, **kwargs):
        self.starts, length = np.divmod(np.arange(len(masks), dtype=np.intp), n-1)
        self.ends = self.starts+length+1
        self.shifts = np.arange(n-1, -1, -1, dtype=np.int64).astype(np.uint64)
        super().__init__(layout, scope, masks, vectors, n, observed, *args, **kwargs)

    def dense_lower(self, rows, positions):
        scale = max(float(np.abs(rows).sum(axis=1).max()), 1.)
        roundoff = 128*(3*self.n+1)*np.finfo(float).eps*scale
        if not isfinite(roundoff) or roundoff > .1*_TOLERANCE_UE:
            if self.vectors is None:
                self.vectors = _policy_vectors(self.masks, self.shifts)
            lower, evaluated = super().dense_lower(rows, positions)
            return np.maximum(np.nextafter(lower-_TWO_SWITCH_PROJECTION_PADDING_UE, -inf), 0.), evaluated
        values = self.amplitudes(rows, positions)
        padding = _AFFINE_PADDING_UE+_TWO_SWITCH_PROJECTION_PADDING_UE+roundoff
        return np.maximum(np.nextafter(values-padding, -inf), 0.), len(positions)

    def amplitudes(self, rows, positions):
        base, delta, _, _ = _interval_deltas(rows, 0, self.n, self.starts[positions], self.ends[positions], self.shifts)
        return np.abs(base[:, None]+delta).max(axis=0)


class _DirectTwoSwitchDomain(_TwoSwitchPrefixDomain):
    frontier_work = None
    active_positions = None
    endpoint_slots = None

    def pending_positions(self):
        if self.frontier_work is None:
            return super().pending_positions()
        active = self.active_positions
        if active is None:
            self.frontier_work["frontier_dense_visits"] += len(self.pending)
            positions = super().pending_positions()
            if len(positions)*4 <= len(self.pending):
                self.active_positions = positions
                self.frontier_work["frontier_compactions"] += 1
            return positions
        # Exact two-switch pruning only clears pending bits. The compact
        # ordered list remains a superset after both observations and cuts.
        self.frontier_work["frontier_sparse_visits"] += len(active)
        self.frontier_work["frontier_sparse_calls"] += 1
        self.active_positions = active[self.pending[active]]
        return self.active_positions

    def next(self, *, threshold=None):
        if self.frontier_work is None:
            return super().next(threshold=threshold)
        positions = self.pending_positions()
        if not len(positions):
            return None
        index = int(positions[self.lower[positions].argmin()])
        return int(self.masks[index]), float(self.lower[index])

    def global_cut(self, upper):
        positions = self.pending_positions()
        lower = self.lower[positions]
        if isinstance(self, _ComplementTwoSwitchDomain):
            lower = self.discounted(lower)
        cut = positions[upper-lower <= _TOLERANCE_UE]
        self.pending[cut] = False
        return len(cut)

    def sampled_prefix(self, rows):
        n = self.n
        prefix = np.zeros((len(rows), 2*n+1))
        np.cumsum(np.tile(rows[:, 1:n+1], (1, 2)), axis=1, out=prefix[:, 1:])
        return prefix

    def sampled_values(self, rows, positions, *, prefix=None):
        n = self.n
        first, last = self.starts[positions], self.ends[positions]
        if prefix is None:
            prefix = self.sampled_prefix(rows)
        delta = prefix[:, last]-prefix[:, first]
        delta += rows[:, n+1+first]+rows[:, 2*n+1+(last % n)]
        delta += rows[:, :1]
        return delta

    def amplitudes(self, rows, positions):
        if self.endpoint_slots is not None:
            n = self.n
            prefix = self.sampled_prefix(rows)
            entry = rows[:, n+1:2*n+1]-prefix[:, :n]
            exit_value = prefix+rows[:, 2*n+1+self.endpoint_slots]
            exit_value += rows[:, :1]
            values = exit_value[:, self.ends[positions]]+entry[:, self.starts[positions]]
            self.frontier_work["endpoint_update_calls"] += 1
            self.frontier_work["endpoint_update_values"] += len(rows)*len(positions)
            return np.abs(values, out=values).max(axis=0)
        return np.abs(self.sampled_values(rows, positions)).max(axis=0)

    def apply_sieve(self, rows, positions):
        scale = max(float(np.abs(rows).sum(axis=1).max()), 1.)
        roundoff = 128*(3*self.n+1)*np.finfo(float).eps*scale
        if not isfinite(roundoff) or roundoff > .1*_TOLERANCE_UE:
            return None
        values = self.sampled_values(rows, positions)
        # The reference sample is zero. Each extreme can have its own error.
        amplitude = values.max(axis=0, initial=0.)-values.min(axis=0, initial=0.)
        padding = _AFFINE_PADDING_UE+2*(_TWO_SWITCH_PROJECTION_PADDING_UE+roundoff)
        lower = np.maximum(np.nextafter(amplitude-padding, -inf), 0.)
        self.lower[positions] = np.maximum(self.lower[positions], lower)
        self.prune()
        return len(positions)-int(self.pending[positions].sum())

    def tile_screen(self, left, right, positions, upper, padding, work):
        """Bound every pulse waveform in a block of consecutive seam pairs."""
        width = _TWO_SWITCH_TILE_WIDTH
        end_groups = (len(right)+width-1)//width
        groups, members = np.unique((self.starts[positions]//width)*end_groups
                                    + self.ends[positions]//width, return_inverse=True)
        work["tile_sieve_calls"] += 1
        if 2*len(groups) >= len(positions):
            return positions, 0
        first, last = divmod(groups, end_groups)
        left_starts = np.arange(0, len(left), width)
        right_starts = np.arange(0, len(right), width)
        low = np.minimum.reduceat(left, left_starts, axis=0)[first] + np.minimum.reduceat(right, right_starts, axis=0)[last]
        high = np.maximum.reduceat(left, left_starts, axis=0)[first] + np.maximum.reduceat(right, right_starts, axis=0)[last]
        # The lower peak and upper trough enclose each waveform's range
        # from inside. Both are guarded by the ordinary two-sample allowance.
        inner_range = low.max(axis=1, initial=0.)-high.min(axis=1, initial=0.)
        floors = np.maximum(np.nextafter(inner_range-padding, -inf), 0.)
        eligible = self.discounted(floors) if isinstance(self, _ComplementTwoSwitchDomain) else floors
        closed = (upper-eligible <= _TOLERANCE_UE)[members]
        clipped = positions[closed]
        bound = floors[members[closed]]
        tightened = int(np.count_nonzero(bound > self.lower[clipped]))
        self.lower[clipped] = np.maximum(self.lower[clipped], bound)
        work["tile_sieve_scanned_groups"] += len(groups)
        work["tile_sieve_screened_columns"] += len(clipped)
        work["tile_sieve_saved_pairs"] += len(clipped)*left.shape[1]
        return positions[~closed], tightened

    def apply_batch_sieve(self, rows, positions, *, fused=False, coarse_upper=None, tile_upper=None,
                          work=None, nomination=None):
        scale = max(float(np.abs(rows).sum(axis=1).max()), 1.)
        roundoff = 128*(3*self.n+1)*np.finfo(float).eps*scale
        if not isfinite(roundoff) or roundoff > .1*_TOLERANCE_UE:
            return None
        # Each of the two contributing sampled extrema has its own row and
        # two-seam floating-point allowance. Keep the reference sample at zero.
        padding = _AFFINE_PADDING_UE+2*(_TWO_SWITCH_PROJECTION_PADDING_UE+roundoff)
        prefix = self.sampled_prefix(rows)
        if fused:
            n = self.n
            end = np.arange(2*n+1) % n
            # Group each seam with its corresponding setup term. The same
            # prefix and endpoint roundoff allowance covers this grouping.
            left = np.ascontiguousarray((rows[:, n+1:2*n+1]-prefix[:, :n]).T)
            right = np.ascontiguousarray((prefix+rows[:, 2*n+1+end]+rows[:, :1]).T)
        coarse = fused and coarse_upper is not None and len(rows) > _TWO_SWITCH_COARSE_ROWS
        sweep = fused and work is not None and "seam_sweep_columns" in work
        dense_ranges = None
        if sweep and len(positions)*5 >= 4*len(self.masks):
            # All possible end seams for a given start are a contiguous view.
            windows = np.lib.stride_tricks.sliding_window_view(right[1:2*self.n-1], self.n-1, axis=0)
            values = windows.swapaxes(1, 2)+left[:, None, :]
            dense_ranges = (values.max(axis=2, initial=0.)-values.min(axis=2, initial=0.)).ravel()
            work["seam_sweep_dense_columns"] += len(self.masks)
        if sweep:
            work["seam_sweep_columns"] += len(positions)
        tightened = screened = 0
        planned_positions = positions
        if fused and tile_upper is not None:
            start = process_time_ns()
            positions, tightened = self.tile_screen(left, right, positions, tile_upper, padding, work)
            work["tile_sieve_cpu_ns"] += process_time_ns()-start
        for offset in range(0, len(positions), _TWO_SWITCH_BATCH_COLUMNS):
            block = positions[offset:offset+_TWO_SWITCH_BATCH_COLUMNS]
            if coarse:
                first, last = self.starts[block], self.ends[block]
                split = _TWO_SWITCH_COARSE_ROWS
                values = right[last, :split]+left[first, :split]
                highs, lows = values.max(axis=1, initial=0.), values.min(axis=1, initial=0.)
                partial = np.maximum(np.nextafter(highs-lows-padding, -inf), 0.)
                eligible = self.discounted(partial) if isinstance(self, _ComplementTwoSwitchDomain) else partial
                refine = np.flatnonzero(coarse_upper-eligible > _TOLERANCE_UE)
                if len(refine):
                    suffix = right[last[refine], split:]+left[first[refine], split:]
                    highs[refine] = np.maximum(highs[refine], suffix.max(axis=1))
                    lows[refine] = np.minimum(lows[refine], suffix.min(axis=1))
                screened += len(block)-len(refine)
                amplitude = highs-lows
            elif fused:
                if dense_ranges is not None:
                    amplitude = dense_ranges[block]
                else:
                    values = right[self.ends[block]]
                    if sweep:
                        values += left[self.starts[block]]
                    else:
                        values = values+left[self.starts[block]]
                    amplitude = values.max(axis=1, initial=0.)-values.min(axis=1, initial=0.)
            else:
                values = self.sampled_values(rows, block, prefix=prefix)
                amplitude = values.max(axis=0, initial=0.)-values.min(axis=0, initial=0.)
            floor = np.maximum(np.nextafter(amplitude-padding, -inf), 0.)
            previous = self.lower[block]
            tightened += int(np.count_nonzero(floor > previous))
            self.lower[block] = np.maximum(previous, floor)
            if nomination is not None:
                upper, choices = nomination
                lengths = self.ends[block]-self.starts[block]
                lower = self.lower[block]
                if isinstance(self, _ComplementTwoSwitchDomain):
                    lower = self.discounted(lower)
                eligible = np.flatnonzero((np.minimum(lengths, self.n-lengths) <= 2)
                                          & (upper-lower > _TOLERANCE_UE))
                if len(eligible):
                    best = int(eligible[int(floor[eligible].argmin())])
                    choices.append((float(floor[best]), int(block[best])))
        if coarse:
            work["coarse_batch_scopes"] += 1
            work["coarse_batch_columns"] += len(positions)
            work["coarse_batch_screened"] += screened
            work["coarse_batch_full_pairs"] += len(rows)*len(positions)
            work["coarse_batch_saved_pairs"] += (len(rows)-_TWO_SWITCH_COARSE_ROWS)*screened
        self.prune()
        return tightened, len(planned_positions)-int(self.pending[planned_positions].sum())


class _ComplementTwoSwitchDomain(_DirectTwoSwitchDomain):
    """Keep the original interval ordinals and cover unmeasured complements by a paired bound."""

    def __init__(self, layout, scope, masks, vectors, n, observed, *args, complement_error, **kwargs):
        self.complement_error = complement_error
        self.observed = observed
        super().__init__(layout, scope, masks, vectors, n, observed, *args, **kwargs)
        ordinals = np.arange(len(masks), dtype=np.intp)
        first, length = np.divmod(ordinals, n-1)
        length += 1
        mates = ((first+length) % n)*(n-1)+(n-length-1)
        if not np.array_equal(self.masks[mates], self.masks ^ np.uint64((1 << n)-1)):
            raise ArithmeticError("The two-switch complement map changed its interval ordinals")
        representative = ordinals[ordinals < mates]
        other = mates[representative]
        exchange = ~self.exact[representative] & self.exact[other]
        self.representatives = np.where(exchange, other, representative)
        self.omitted = np.where(exchange, representative, other)
        self.pending[self.omitted] = False

    def discounted(self, value):
        return np.maximum(np.nextafter(value-self.complement_error, -inf), 0.)

    def prune(self):
        if self.champion is not None:
            pending = self.pending_positions()
            self.pending[pending] = self.upper-self.discounted(self.lower[pending]) > _TOLERANCE_UE

    def next(self, *, threshold=None):
        proposal = super().next(threshold=threshold)
        if proposal is None:
            return None
        mask, lower = proposal
        return mask, float(self.discounted(lower))

    def evidence(self):
        representatives = self.representatives
        floors = self.lower[representatives].copy()
        best = (inf, None)
        for index in np.flatnonzero(self.exact[representatives]):
            mask = int(self.masks[representatives[index]])
            value = self.observed[mask]
            floors[index] = value
            if value < best[0]:
                best = value, mask
        self.lower[self.omitted] = self.discounted(floors)
        evidence = super().evidence()
        representative_lower = float(floors.min())
        lower = min(evidence["lower_ue"], float(self.discounted(representative_lower)))
        gap = self.upper-lower if self.champion is not None else None
        upper, candidate = best
        return evidence | {"lower_ue": lower, "gap_ue": gap, "closed": gap is not None and gap <= _TOLERANCE_UE,
                           "representative_lower_ue": representative_lower,
                           "representative_upper_ue": upper if candidate is not None else None,
                           "representative_candidate": _candidate(self.layout, candidate, self.n) if candidate is not None else None}


class _DeferredFiniteDomain(_FiniteDomain):
    """Price a frontier of stale candidates before replaying the proven first key."""

    def __init__(self, *args, **kwargs):
        self.journal = None
        super().__init__(*args, **kwargs)

    def start_deferred(self, work):
        # Price the retained bank at installation with the original dense batches.
        self.journal = []
        self.journal_bytes = 0
        self.work = work
        work["scopes"] += 1
        self.base_lower, self.base_pending = self.lower.copy(), self.pending.copy()
        self.key_upper = self.lower.copy()
        self.cursor = np.zeros(len(self.masks), dtype=np.int32)

    def _append(self, rows, upper, error=0.):
        # Include per-event metadata and list storage alongside owned row data.
        entry_bytes = 256+(rows.nbytes if isinstance(rows, np.ndarray) else 0)
        if self.journal_bytes+entry_bytes > _DEFERRED_BOUND_JOURNAL_BYTES:
            self._flush("capacity")
        self.journal.append((rows, upper, error))
        self.journal_bytes += entry_bytes
        self.work["journal_bytes_peak"] = max(self.work["journal_bytes_peak"], self.journal_bytes)

    def _flush(self, reason):
        """Recreate every legacy pending set and dot-product shape since the checkpoint."""
        clock = process_time_ns()
        lower, pending = self.base_lower, self.base_pending
        for rows, upper, _ in self.journal:
            if isinstance(rows, int):
                pending[rows] = False
                continue
            if rows is not None:
                positions = np.flatnonzero(pending)
                if not len(positions):
                    continue
                proposals, evaluated = self.dense_lower(rows, positions)
                previous = lower[positions]
                lower[positions] = np.maximum(previous, proposals)
                pairs = len(rows)*evaluated
                self.matrix_pairs += pairs
                self.pending_pairs += len(rows)*len(positions)
                self.tightened += int(np.count_nonzero(proposals > previous))
                self.work["candidate_row_pairs"] += pairs
                self.work["flush_pairs"] += pairs
            pending &= upper-lower > _TOLERANCE_UE
        self.lower[:] = self.key_upper[:] = lower
        self.pending[:] = pending
        self.journal.clear()
        self.journal_bytes = 0
        self.cursor.fill(0)
        self.work["flushes"] += 1
        self.work[reason+"_flushes"] += 1
        self.work["flush_cpu_ns"] += process_time_ns()-clock

    def _refresh(self, positions):
        """Advance selected columns through their original incumbent thresholds."""
        if not len(positions):
            return
        clock = process_time_ns()
        self.work["refreshes"] += 1
        start = int(self.cursor[positions].min())
        for i in range(start, len(self.journal)):
            rows, upper, error = self.journal[i]
            if isinstance(rows, int):
                continue
            active = positions[self.pending[positions] & (self.cursor[positions] <= i)]
            if not len(active):
                continue
            if rows is not None:
                values = np.abs(rows @ self.vectors[:, active]).max(axis=0)
                proposal = np.nextafter(values-_AFFINE_PADDING_UE, -inf)
                lower = np.maximum(0., np.nextafter(proposal-error, -inf))
                upper_key = np.maximum(0., np.nextafter(proposal+error, inf))
                previous = self.lower[active]
                self.lower[active] = np.maximum(previous, lower)
                self.key_upper[active] = np.maximum(self.key_upper[active], upper_key)
                pairs = len(rows)*len(active)
                self.pending_pairs += pairs
                self.matrix_pairs += pairs
                self.tightened += int(np.count_nonzero(lower > previous))
                self.work["candidate_row_pairs"] += pairs
                self.work["refresh_pairs"] += pairs
            keep_lo = upper-self.lower[active] > _TOLERANCE_UE
            keep_hi = upper-self.key_upper[active] > _TOLERANCE_UE
            if np.any(keep_lo & ~keep_hi):
                self._flush("prune_guard")
                break
            self.pending[active] = keep_lo
        self.cursor[positions] = len(self.journal)
        self.work["refresh_cpu_ns"] += process_time_ns()-clock

    def apply(self, rows, has_cpu):
        if self.journal is None:
            return super().apply(rows, has_cpu)
        if not rows or not self.pending.any():
            return
        matrix = np.asarray(rows)
        for first in range(0, len(matrix), 8):
            if not has_cpu():
                break
            selected = matrix[first:first+8]
            scale = max(1., float(np.abs(selected).sum(axis=1).max()))
            # Binary policy columns make the multiplications exact; bound both
            # reduction orders and the padded-key computation by the row L1 norm.
            error = 8*selected.shape[1]*np.finfo(float).eps*scale
            if selected.dtype != np.float64 or not isfinite(error) or error > .1*_TOLERANCE_UE:
                self._flush("compatibility")
                self.journal = None
                try:
                    super().apply(list(selected), has_cpu)
                finally:
                    self.journal = []
                    self.base_lower[:] = self.key_upper[:] = self.lower
                    self.base_pending[:] = self.pending
                continue
            self._append(selected.copy(), self.upper, error)
            self.rows_applied += len(selected)
            self.work["queued_batches"] += 1

    def observe(self, mask, value, *, prune=True):
        if self.journal is not None:
            position = self.positions.get(mask)
            if position is None:
                return
            if self.cursor[position] < len(self.journal) and self.pending[position]:
                self._refresh(np.array([position]))
            if self.lower[position] <= value+_AFFINE_PADDING_UE < self.key_upper[position]:
                self._flush("observation_guard")
            self._append(position, inf)
        super().observe(mask, value, prune=prune)

    def prune(self):
        if self.journal is None:
            super().prune()
        elif self.champion is not None:
            self._append(None, self.upper)

    def _refresh_window(self, positions):
        if len(positions) > _DEFERRED_BOUND_WINDOW:
            order = np.argsort(self.lower[positions], kind="stable")[:_DEFERRED_BOUND_WINDOW]
            positions = positions[order]
        self._refresh(positions)

    def next(self, *, threshold=None):
        while self.journal:
            active = np.flatnonzero(self.pending)
            if not len(active):
                return None
            keys = self.lower[active]
            index = int(active[keys.argmin()])
            stale = self.cursor[active] < len(self.journal)
            if self.cursor[index] < len(self.journal):
                self._refresh_window(active[stale])
                continue
            ceiling = self.key_upper[index]
            possible = (active != index) & ((keys < ceiling) | ((keys == ceiling) & (active < index)))
            if np.any(possible & stale):
                self._refresh_window(active[possible & stale])
                continue
            if np.any(possible) or threshold is not None and self.lower[index] < threshold <= ceiling:
                self._flush("sort_guard")
                continue
            return int(self.masks[index]), float(self.lower[index])
        return super().next(threshold=threshold)

    def evidence(self):
        clock = process_time_ns()
        if self.journal:
            self._refresh(np.flatnonzero(self.pending & (self.cursor < len(self.journal))))
            remaining = ~self.exact
            if self.champion is not None and remaining.any():
                lo = float(self.lower[remaining].min())
                hi = float(self.key_upper[remaining].min())
                if self.upper-lo > _TOLERANCE_UE >= self.upper-hi:
                    self._flush("closure_guard")
        evidence = super().evidence()
        self.work["finish_cpu_ns"] += process_time_ns()-clock
        return evidence


class _Ledger:
    seam_sweep_work = None
    common_peak_score = False
    pareto_cpu_probe = False
    clock_sample = None

    def __init__(self, oracle, begin, wall_start, budget, seconds, *, interval_bounds=False, audit_bound_scopes=False,
                 indexed_scopes=False, deferred_bounds=False, initial_lookup=False, active_columns=False,
                 witness_direct=None, selective_witness=False, audit_witness_keys=False,
                 port_transform=None, audit_port_transform=False):
        if port_transform not in (None, "sum", "layout"):
            raise ValueError("Expected the sum or layout port transform")
        self.port_transform_mode, self.port_replay = port_transform, None
        self.score_compare = None
        self.port_work = _MeasuredPortReplay.counters() if audit_port_transform or port_transform else None
        if witness_direct not in (None, "phase", "packed"):
            raise ValueError("Expected phase or packed direct witnesses")
        self.witness_direct_mode, self.witness_direct = witness_direct, None
        self.oracle, self.begin, self.wall_start, self.budget = oracle, begin, wall_start, budget
        self.deadline = begin+int(seconds*1e9) if seconds is not None else None
        self.n, self.layouts = len(oracle.trace["releases_ms"]), tuple(oracle.kernels)
        self.observed = {layout: {} for layout in self.layouts}
        self.observation_order = {layout: {} for layout in self.layouts} if indexed_scopes else None
        self.scope_work = dict.fromkeys(("scopes", "original_scan", "indexed_scan", "reused", "join_ns"), 0) if indexed_scopes else None
        self.banks, self.domains = {}, {}
        self.best, self.best_ue = None, inf
        self.best_replay = 0
        self.peak_replay = None
        self.witness_replay = None
        self.selective_work = _SelectiveWitnessReplay.counters() if selective_witness else None
        self.selective_replay = None
        self.deferred_transfers = None
        self.witness_route = sha256() if audit_witness_keys else None
        self.scan_replay = None
        self.prefix_enabled = False
        self.fft_variant = None
        self.audit_route = False
        self.audit_bound_scopes = audit_bound_scopes
        self.bound_scopes = []
        self.active_column_work = dict.fromkeys((
            "scopes", "packs", "packed_batches", "packed_pairs", "reference_matrix_pairs", "skipped_columns",
            "skipped_pairs", "packing_cpu_ns", "packed_gemm_cpu_ns", "dense_fallback_pairs", "dense_fallback_cpu_ns",
            "retained_group_bytes_peak", "update_fallback_pairs", "prune_fallback_pairs",
            "sort_fallback_pairs", "closure_fallback_pairs", "memory_fallback_pairs", "compatibility_fallback_pairs",
        ), 0) if active_columns else None
        self.lookup_caches = {}
        self.lookup_work = dict.fromkeys((
            "scopes", "lookup_pairs", "dense_fallback_pairs", "tail_dense_pairs",
            "lookup_cpu_ns", "dense_fallback_cpu_ns", "cache_compile_cpu_ns",
            "cache_hits", "cache_misses", "cache_evictions", "cache_capacity_bytes",
            "cache_layout_peak_bytes", "cache_window_rows_peak", "cache_window_bytes_peak",
            "retained_group_bytes_peak", "update_fallback_pairs", "prune_fallback_pairs",
            "sort_fallback_pairs", "closure_fallback_pairs", "memory_fallback_pairs",
            "compatibility_fallback_pairs", "sparse_fallback_pairs",
        ), 0) if initial_lookup else None
        self.deferred_work = dict.fromkeys((
            "scopes", "queued_batches", "candidate_row_pairs", "refreshes", "refresh_pairs",
            "flushes", "flush_pairs", "refresh_cpu_ns", "flush_cpu_ns", "finish_cpu_ns",
            "journal_bytes_peak", "capacity_flushes", "prune_guard_flushes", "sort_guard_flushes",
            "closure_guard_flushes", "observation_guard_flushes", "compatibility_flushes",
        ), 0) if deferred_bounds else None
        self.interval_bounds = dict.fromkeys((
            "scopes", "prefix_pairs", "dense_fallback_pairs", "update_fallback_pairs",
            "prune_fallback_pairs", "sort_fallback_pairs", "closure_fallback_pairs",
            "memory_fallback_pairs", "compatibility_fallback_pairs", "retained_group_bytes_peak",
            "prefix_cpu_ns", "dense_fallback_cpu_ns",
        ), 0) if interval_bounds else None
        self.compact_pairs = False
        self.pair_ablation = None
        self.pair_sorted = {}
        self.pair_ablation_work = None
        self.port_cache_bytes = 0
        self.port_sample_bytes = 0
        self.scan_exact_scores = {}
        self.active_pairs = None
        self.history, self.sources = [], Counter()
        self.paired_candidates, self.paired_improvements = set(), 0
        self.four_switch_candidates, self.four_switch_ranked = set(), 0
        self.preparation_cpu = self.witness_cpu = self.replay_cpu = self.lower_bound_cpu = 0
        self.paired_proposal_cpu = self.pair_columns = self.pair_full_columns = 0

    def can_replay(self):
        return len(self.history) < self.budget and self.has_cpu()

    def has_cpu(self):
        return self.deadline is None or process_time_ns() < self.deadline

    def scan_incumbents(self, layout, mask):
        domain = self.domains.get(layout)
        return (self.best_ue,) if domain is None else (self.best_ue, domain.upper)

    def scan_exact_score(self, layout, mask, *, comparison=False):
        key = layout, mask
        if key not in self.scan_exact_scores:
            clock = process_time_ns()
            design = _design(layout, mask, self.n)
            if comparison:
                before = self.scan_replay.comparison_cpu_ns
                result = self.scan_replay.exact(design, comparison=True)
                elapsed = self.scan_replay.comparison_cpu_ns-before
            else:
                result = self.scan_replay.exact(design)
                elapsed = process_time_ns()-clock
            self.scan_exact_scores[key] = float(result[0][-1])
            self.replay_cpu += elapsed
        return self.scan_exact_scores[key]

    def install_selective_witness(self):
        if (self.selective_work is not None and self.witness_replay is None
                and isinstance(self.peak_replay, _FastPeakReplay)):
            clock = process_time_ns()
            self.selective_replay = _SelectiveWitnessReplay(self.peak_replay, self.selective_work)
            self.prepare_cpu_since(clock)

    def install_port_transform(self):
        if (self.port_work is not None and self.selective_replay is None and self.witness_replay is None
                and isinstance(self.peak_replay, _FastPeakReplay)):
            clock = process_time_ns()
            self.port_replay = _MeasuredPortReplay(self.peak_replay, self.port_transform_mode, self.port_work)
            self.prepare_cpu_since(clock)

    def selective_context(self, layout, mask, source):
        bank = self.banks.get(layout)
        full = source == "initial" or self.active_pairs is not None
        return full, bank.model.eligible if bank is not None else None, self.scan_incumbents(layout, mask)

    def measure(self, layout, mask, source, lower=None, *, center=None, learn_below=None, precomputed=None):
        if mask in self.observed[layout]:
            raise ArithmeticError("Attempted a duplicate full ring replay")
        design = _design(layout, mask, self.n)
        if self.audit_route:
            domain = self.domains.get(layout)
            route = {"source": source, "center": center if center is not None else domain.center if domain else None,
                     "lower_ue": lower, "upper_ue": domain.upper if domain and domain.champion is not None else None}
        clock = process_time_ns()
        selection = None
        if self.common_peak_score:
            scores, extrema = self.peak_replay(design)
        elif precomputed is not None:
            scores, extrema = precomputed
        elif self.scan_replay is not None:
            incumbents = self.scan_incumbents(layout, mask)
            if self.prefix_enabled:
                domain = self.domains.get(layout)
                if center is None and domain is not None:
                    center = domain.center if domain.center is not None else 0
                little = int(f"{center:0{self.n}b}"[::-1], 2) if center is not None else None
                scores, extrema = self.scan_replay(design, center=little, incumbents=incumbents)
            else:
                scores, extrema = self.scan_replay(design, incumbents=incumbents)
            if self.scan_replay.last_exact:
                self.scan_exact_scores[layout, mask] = float(scores[-1])
        elif self.witness_replay is not None:
            scores, extrema = self.witness_replay(design, self.scan_incumbents(layout, mask))
        elif self.selective_replay is not None:
            full, eligible, incumbents = self.selective_context(layout, mask, source)
            if isinstance(self.selective_replay, (_TwoSwitchConvexReplay, _BoundaryBasisReplay, _ShortPulseReplay,
                                                  _MergedPortReplay)):
                builder = self.banks[layout].two_switch_rows
                needed = _ROWS_PER_REPLAY if builder is None else builder.witness_limit
                scores, extrema, selection = self.selective_replay(
                    design, full, eligible, needed, incumbents, learn_below=learn_below)
            else:
                scores, extrema, selection = self.selective_replay(design, full, eligible, _ROWS_PER_REPLAY, incumbents)
        elif self.port_replay is not None:
            full, eligible, incumbents = self.selective_context(layout, mask, source)
            scores, extrema = self.port_replay(design, full, eligible, _ROWS_PER_REPLAY, incumbents)
        elif self.peak_replay is None:
            scores, extrema = _replay_peak_pairs(self.oracle, design)
        elif self.seam_sweep_work is not None and source == "restricted-pending":
            elite = self.elites[2].get(layout)
            bank = self.banks[layout]
            limit = bank.two_switch_rows.witness_limit
            scores, extrema, selection = self.peak_replay.restricted_witness_replay(
                design, inf if elite is None else elite[0], learn_below, bank.model.eligible, limit, self.seam_sweep_work)
        else:
            scores, extrema = self.peak_replay(design)
        self.replay_cpu += process_time_ns()-clock
        if self.selective_work is not None and self.selective_replay is None:
            for key in ("calls", "full_replays", "full_required"):
                self.selective_work[key] += 1
            self.selective_work["full_boundaries"] += len(self.oracle.mappings)
        if self.port_work is not None and self.port_replay is None:
            self.port_work["calls"] += 1
            self.port_work["bypasses"] += 1
        value = float(scores[-1])
        score_margin = 0.
        if self.score_compare is not None:
            if self.scan_replay is not None:
                score_margin = self.scan_replay.last_score_margin_ue
            elif self.port_replay is not None:
                score_margin = self.port_replay.last_score_margin_ue
        self._record(layout, mask, candidate_id(design), value, source, lower, score_margin=score_margin)
        if self.active_pairs is not None:
            corners, peaks, troughs = extrema
            self.active_pairs[layout, mask] = tuple((int(b), int(corners[b]), int(troughs[b]), int(peaks[b]))
                                                    for b in np.flatnonzero(scores[:-1] >= .95*value))
        keys = (self.learn(layout, design, scores, extrema, selection=selection, source_mask=mask)
                if self.banks and self.has_cpu() and (learn_below is None or value < learn_below) else None)
        if self.audit_route:
            self.history[-1]["route"] = route | {"new_witnesses": keys or [], "fft": self.scan_replay is None or self.scan_replay.last_exact}
        return design, scores, extrema

    def _record(self, layout, mask, candidate, value, source, lower=None, *, score_margin=0.):
        if not isfinite(value) or value < 0:
            raise ArithmeticError("Full ring replay disagrees with a sampled lower bound")
        self.observed[layout][mask] = value
        compare = self.score_compare
        if compare is not None:
            compare.remember(layout, mask, value, score_margin)
            if lower is not None:
                compare.offset_cut(layout, mask, lower, _AFFINE_PADDING_UE, "replay-bound", above=True)
            value = self.observed[layout][mask]
        if lower is not None and lower > value+_AFFINE_PADDING_UE:
            raise ArithmeticError("Full ring replay disagrees with a sampled lower bound")
        if self.witness_route is not None:
            self.witness_route.update(pack("<BBQ", 0, self.layouts.index(layout), mask))
        if self.observation_order is not None:
            self.observation_order[layout][mask] = len(self.history)
        self.sources[source] += 1
        key = layout, mask
        improved = (value < self.best_ue if compare is None else
                    self.best is None or compare.less(key, self.best, "global-incumbent"))
        if compare is not None:
            if improved and key in compare.uncertain:
                compare.materialize_scores("global-incumbent", key)
            value = self.observed[layout][mask]
            if self.best is not None:
                self.best_ue = compare._score(self.best)
        if improved:
            self.best, self.best_ue = key, value
            self.best_replay = len(self.history)+1
        self.history.append({"replays": len(self.history)+1, "cpu_ns": process_time_ns()-self.begin,
                             "best_ue": self.best_ue, "candidate": candidate, "strain_ue": value})
        if self.clock_sample is not None and len(self.history) in (1,4,5,16,32,42,64,70,128,256):
            self.clock_sample(self)
        if layout in self.domains:
            self.domains[layout].observe(mask, value)

    def measure_direct(self, layout, mask, local_upper, source="scan-direct"):
        if mask in self.observed[layout]:
            raise ArithmeticError("Attempted a duplicate fixed-left replay")
        clock = process_time_ns()
        policy = f"{mask:0{self.n}b}"
        score_margin = 0.
        if self.scan_replay is None:
            value = float(self.peak_replay((layout, *(int(bit) for bit in policy)))[0][-1])
        else:
            value = self.scan_replay.scalar_policy(layout, policy, (self.best_ue, local_upper))
            score_margin = self.scan_replay.last_score_margin_ue
            if self.scan_replay.last_exact:
                self.scan_exact_scores[layout, mask] = value
        self.replay_cpu += process_time_ns()-clock
        self._record(layout, mask, layout+":"+policy.translate(_CHIP_LABELS), value, source, score_margin=score_margin)
        return self.observed[layout][mask]

    def learn(self, layout, design, scores, extrema, *, selection=None, source_mask=None):
        clock = process_time_ns()
        bank = self.banks[layout]
        builder = bank.two_switch_rows
        witness_limit = builder.witness_limit if isinstance(builder, _SharedPortPulseRows) else _ROWS_PER_REPLAY
        source = None
        stats = getattr(self,"reuse_columns",None)
        if stats is not None and source_mask is not None and builder is None:
            domain = self.domains.get(layout)
            if (domain is not None and domain.scope in ("exact-switch-cyclic-neighborhood","joint-intervals")
                    and domain.vectors is not None):
                # The active column already contains the wrap transition. Consume
                # it before the domain is discarded, without caching its buffer.
                source = domain.vectors[:,domain.positions[source_mask]]
                name = "priced_mix" if domain.scope=="joint-intervals" else "priced_ring"
                stats[name] += 1
                if stats[name]<=3 or stats[name]%128==0:
                    expected = np.r_[1.,schedule_vector(design[1:])]
                    if not np.array_equal(source,expected):
                        raise ArithmeticError("The priced column differs from its cyclic policy")
                    stats["priced_checks"] += 1
        rows, keys, generated = bank.learn(
            design, scores, extrema, selection=selection, audit=self.witness_route is not None, limit=witness_limit,
            source=source)
        other = next(name for name in self.layouts if name != layout)
        transferred = None
        if keys:
            if self.deferred_transfers is not None and other in self.domains:
                queues, work = self.deferred_transfers
                if keys[0] not in self.banks[other].rows:
                    queues[other].append(keys[0])
                    work["deferred_transfer_queued"] += 1
            elif other not in self.domains and isinstance(self.banks[other].rows, _TransferRows):
                self.banks[other].transferred_rows += int(self.banks[other].rows.queue(keys[0]))
            else:
                transferred = self.banks[other].transfer(keys[0])
        if self.witness_route is not None:
            mask = int("".join("1" if bit else "0" for bit in design[1:]), 2)
            self.witness_route.update(pack("<BBQBBB", 1, self.layouts.index(layout), mask,
                                           len(generated), self.layouts.index(other), transferred is not None))
            for key, kept in generated:
                self.witness_route.update(pack("<BBIIB", *key, kept))
        self.witness_cpu += process_time_ns()-clock
        if (rows or transferred is not None) and layout in self.domains:
            domain = self.domains[layout]
            if isinstance(domain, _DirectTwoSwitchDomain) and domain.frontier_work is not None:
                tick = process_time_ns()
                upper = min(scope.upper for scope in self.domains.values())
                if upper < self.frontier_upper:
                    for scope in self.domains.values():
                        domain.frontier_work["frontier_before_witness_prunes"] += scope.global_cut(upper)
                    self.frontier_upper = upper
                self.lower_bound_cpu += process_time_ns()-tick
        if layout in self.domains:
            self.apply(self.domains[layout], rows)
        if transferred is not None and other in self.domains:
            self.apply(self.domains[other], [transferred])
        if self.audit_route:
            return keys

    def apply(self, domain, rows):
        clock = process_time_ns()
        domain.apply(rows, self.has_cpu)
        self.lower_bound_cpu += process_time_ns()-clock

    def _channel_basis(self):
        # Reuse the grid already checked against schedule(). Both setup
        # destinations share the same pulse, compute signs are opposite.
        n, replay, trace = self.n, self.peak_replay, self.oracle.trace
        compact = np.zeros((2*n+2, self.oracle.bins))
        compact[:2] = replay._power((0,)*n).T
        rows = np.flatnonzero(replay._sample_kind == 1)
        tasks = replay._sample_task[rows]
        compact[2+tasks, rows] = np.asarray(task_compute_powers(trace, n))[tasks]
        rows = np.flatnonzero(replay._sample_kind == 2)
        compact[2+n+replay._sample_task[rows], rows] = trace["setup_energy_mJ"]/trace["setup_slot_ms"]
        single = rfft(compact, axis=-1)
        spectrum = np.zeros((3*n+1, single.shape[1], 2), dtype=single.dtype)
        spectrum[0] = single[:2].T
        spectrum[1:n+1,:,0] = -single[2:n+2]
        spectrum[1:2*n+1,:,1] = single[2:]
        spectrum[2*n+1:,:,0] = single[n+2:]
        # Each reduction keeps the original nonzero summands in column order.
        amp = np.abs(single)
        self.channel_mass = np.empty(single[:2].T.shape)
        self.channel_mass[:,1] = amp[1:].sum(axis=0)
        amp[1] = amp[0]
        self.channel_mass[:,0] = amp[1:].sum(axis=0)
        return spectrum

    def prepare(self, initial=None):
        clock = process_time_ns()
        powers = None if getattr(self,"channel_grid",False) else power_basis(self.oracle.trace, self.oracle.dt)
        if powers is None:
            spectrum = self._channel_basis()
            self.channel_cpu_ns = process_time_ns()-clock
        elif getattr(self,"packed_ports",False):
            # Compute uses opposite increments per chip, migration only
            # one chip. Reconstruct both channels in original column order.
            n = self.n
            single = rfft(np.concatenate((powers[0].T, powers[1:1+2*n,:,1],
                                          powers[1+2*n:,:,0])), axis=-1)
            spectrum = np.zeros((3*n+1, single.shape[1], 2), dtype=single.dtype)
            spectrum[0] = single[:2].T
            spectrum[1:n+1,:,0] = -single[2:n+2]
            spectrum[1:2*n+1,:,1] = single[2:2*n+2]
            spectrum[2*n+1:,:,0] = single[2*n+2:]
        else:
            spectrum = rfft(powers, axis=1)
        del powers
        if self.witness_direct_mode is not None:
            self.witness_direct = _WitnessDirect(self.oracle.bins, spectrum.shape[1], self.witness_direct_mode)
        self.banks = {layout: _WitnessBank(self.oracle, layout, spectrum, port_cache_bytes=self.port_cache_bytes,
                                           port_sample_bytes=self.port_sample_bytes, direct=self.witness_direct)
                      for layout in self.layouts}
        if self.pair_ablation == "port-cache":
            for bank in self.banks.values():
                bank.model.port_cache_limit = 0
        self.shifts = np.arange(self.n-1, -1, -1, dtype=np.int64).astype(np.uint64)
        self.width = 3*self.n+1
        self.full = (1 << self.n)-1
        if getattr(self, "late_bank", False) and self.n<=64:
            # Same row-major enumeration, first by start and then by length.
            first = np.arange(self.n, dtype=np.uint64)[:, None]
            length = np.arange(1, self.n, dtype=np.uint64)
            high = ((np.uint64(1)<<length)-np.uint64(1)) << (self.n-length)
            intervals = (((high>>first) | (high<<(self.n-first))) & np.uint64(self.full)).ravel()
        else:
            intervals, _ = _two_switch_candidates(0, self.n, np.empty((0, self.width)))
        self.spans = np.concatenate((np.array([0, self.full], dtype=np.uint64), intervals))
        if self.interval_bounds is not None:
            self.interval_ordinals = {int(mask): i for i, mask in enumerate(self.spans)}
        self.bit_counts = np.fromiter((value.bit_count() for value in range(256)), dtype=np.uint8)
        self.prepare_cpu_since(clock)
        if initial is not None:
            self.learn(initial[0][0], *initial)

    def prepare_cpu_since(self, clock):
        self.preparation_cpu += process_time_ns()-clock

    def install(self, layout, scope, masks, vectors, center=None, *, fast_two=False, direct_two=False, complement_error=None, bulk_masks=False):
        clock = process_time_ns()
        exact_score = (None if self.scan_replay is None or self.score_compare is not None else
                       lambda mask: self.scan_exact_score(layout, mask))
        bounds = None
        champion_scope = scope == "champion-xor-cyclic-interval"
        active_columns = self.active_column_work is not None and champion_scope
        lookup = self.lookup_work is not None and champion_scope and not active_columns
        deferred = (self.deferred_work is not None and self.deadline is None and champion_scope
                    and not (lookup or active_columns))
        if active_columns:
            bounds = _ActiveColumnBounds(len(masks), self.n, self.shifts, self.active_column_work)
        elif lookup:
            cache = self.lookup_caches.get(layout)
            if cache is None:
                cache = self.lookup_caches[layout] = _InitialLookupCache(self.n, self.lookup_work)
            bounds = _InitialLookupBounds(masks, self.n, self.shifts, cache)
        elif not deferred and self.interval_bounds is not None and scope in _INTERVAL_BOUND_SCOPES and center is not None:
            ordinals = np.fromiter((self.interval_ordinals.get(int(mask) ^ center, -1) for mask in masks),
                                   count=len(masks), dtype=np.intp)
            if np.all(ordinals >= 0):
                self.interval_bounds["scopes"] += 1
                bounds = _IntervalBounds(ordinals, center, self.n, self.shifts, self.interval_bounds)
        if bounds is None and vectors is None and not fast_two:
            vectors = _policy_vectors(masks, self.shifts)
        indexed = self.observation_order is not None and scope in _INTERVAL_BOUND_SCOPES
        domain_class = _TwoSwitchPrefixDomain if fast_two else _DeferredFiniteDomain if deferred else _FiniteDomain
        if direct_two:
            domain_class = _DirectTwoSwitchDomain
        options = {}
        if bulk_masks:
            if domain_class is not _FiniteDomain or masks.dtype!=np.uint64 or masks.ndim!=1:
                raise ValueError("Bulk indexing expects a vector of uint64 masks")
            options["bulk_masks"] = True
        if complement_error is not None:
            domain_class = _ComplementTwoSwitchDomain
            options["complement_error"] = complement_error
        domain = domain_class(layout, scope, masks, vectors, self.n, self.observed[layout], center,
                              exact_score=exact_score, exact_champion=self.prefix_enabled or self.fft_variant is not None,
                              interval_bounds=bounds,
                              observation_order=self.observation_order[layout] if indexed else None,
                              scope_work=self.scope_work, score_compare=self.score_compare, **options)
        self.domains[layout] = domain
        self.prepare_cpu_since(clock)
        self.apply(domain, list(self.banks[layout].rows.values()))
        if active_columns:
            bounds.finish()
        elif lookup:
            bounds.initial = False
        if deferred:
            clock = process_time_ns()
            domain.start_deferred(self.deferred_work)
            self.prepare_cpu_since(clock)
        return domain

    def record_bound_scope(self, row):
        self.bound_scopes.append({key: row[key] for key in (
            "scope", "layout", "center", "candidate", "closed", "denominator",
            "replayed_in_domain", "pending", "lower_ue", "upper_ue",
            "matrix_candidate_row_pairs", "pending_candidate_row_pairs",
        )} | {"after_replay": len(self.history)})

    def candidates_for_center(self, center):
        masks = self.spans ^ np.uint64(center)
        previous = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(self.n-1))
        switches = self.bit_counts[(masks ^ previous).view(np.uint8).reshape(-1, 8)].sum(axis=1)
        return masks[switches <= self.oracle.cap]

    def select_center(self, layout, masks):
        if self.score_compare is not None:
            return self.score_compare.minimum(layout, masks, "select-center", int)
        observed = self.observed[layout]
        if self.scan_replay is None:
            return min(masks, key=lambda mask: (observed[mask], mask), default=None)

        candidates = []
        smallest = inf
        for mask in masks:
            score = observed[mask]
            if score < smallest:
                smallest = score
            if score <= smallest+_SCAN_TIE_UE:
                candidates.append(mask)
        candidates = [mask for mask in candidates if observed[mask] <= smallest+_SCAN_TIE_UE]
        if len(candidates) < 2:
            return candidates[0] if candidates else None
        return min(candidates, key=lambda mask: (self.scan_exact_score(layout, mask), mask))


class _PhaseStencil:
    """Rescore cyclic block flips at exact sampled peak and trough stencils."""

    def __init__(self, ledger):
        self.ledger = ledger
        n = ledger.n
        self.starts = np.repeat(np.arange(n), n-1)
        self.stops = self.starts+np.tile(np.arange(1, n), n)
        self._compiled = OrderedDict()
        self.compiles = self.reused = self.ranks = self.reused_ranks = 0

    def rows(self, layout, scores, extrema):
        model = self.ledger.banks[layout].model
        corners, peaks, troughs = extrema
        indices = np.argsort(-scores[:-1], kind="stable")[:2]
        rows = []
        for b in indices:
            for i in (0, -1, 1):
                peak = (int(peaks[b])+i) % self.ledger.oracle.bins
                for j in (0, -1, 1):
                    trough = (int(troughs[b])+j) % self.ledger.oracle.bins
                    rows.append(model.mappings[b] @ model.port_difference((int(corners[b]), trough, peak)))
        return np.array(rows)

    def _compile(self, layout, center, scores, extrema, masks):
        ledger = self.ledger
        rows = self.rows(layout, scores, extrema)
        base, delta, switches, switch_delta = _interval_deltas(rows, center, ledger.n, self.starts, self.stops, ledger.shifts)
        center_value = float(np.abs(base).max())
        if abs(center_value-float(scores[-1])) > _AFFINE_PADDING_UE:
            raise ArithmeticError("Active samples disagree with the full incumbent replay")
        ranked = np.abs(base[:, None]+delta).max(axis=0)
        probes = np.array([0, len(masks)//2, len(masks)-1])
        direct = np.abs(rows @ _policy_vectors(masks[probes], ledger.shifts)).max(axis=0)
        if np.any(np.abs(direct-ranked[probes]) > _AFFINE_PADDING_UE):
            raise ArithmeticError("Cyclic sampled increments disagree with direct feature evaluation")
        self.compiles += 1
        return ranked, switches + switch_delta

    def first_unseen(self, layout, center, scores, extrema, target, limit):
        key = layout, center
        plan = self._compiled.get(key)
        if plan is None:
            masks = self.ledger.spans[2:] ^ np.uint64(center)
            scores_by_mask, counts = self._compile(layout, center, scores, extrema, masks)
            plan = masks, scores_by_mask, counts, {}
            self._compiled[key] = plan
            if len(self._compiled) > 64:
                self._compiled.popitem(last=False)
        else:
            self.reused += 1
            self._compiled.move_to_end(key)
        masks, scores_by_mask, counts, orders = plan
        if target in orders:
            self.reused_ranks += 1
        else:
            columns = np.flatnonzero(counts == target)
            orders[target] = masks[columns[np.argsort(scores_by_mask[columns], kind="stable")]]
            self.ranks += 1
        observed = self.ledger.observed[layout]
        # Paid masks never leave the observed set. Retire only a consumed
        # prefix, because the caller can stop before accepting all proposals.
        order = orders[target]
        for index, mask in enumerate(order):
            if int(mask) not in observed:
                order = orders[target] = order[index:]
                return np.fromiter(islice((m for m in order if int(m) not in observed), limit), dtype=np.uint64)
        orders[target] = order[:0]
        return orders[target]

    def ranked(self, layout, center, scores, extrema, *, target=None, with_bounds=False):
        ledger = self.ledger
        masks = ledger.spans[2:] ^ np.uint64(center)
        ranked, counts = self._compile(layout, center, scores, extrema, masks)
        feasible = counts <= ledger.oracle.cap if target is None else counts == target
        fresh = np.fromiter((int(mask) not in ledger.observed[layout] for mask in masks), bool, len(masks))
        eligible = np.flatnonzero(feasible & fresh)
        ordered = eligible[np.argsort(ranked[eligible], kind="stable")]
        if with_bounds:
            return masks[ordered], np.maximum(0., ranked[ordered]-_AFFINE_PADDING_UE)
        return masks[ordered]


def switch_hv(points, cap, scale):
    """Compute 2D hypervolume as strips over monotonically increasing energy."""
    height = area = 0.
    for index, (switches, strain) in enumerate(points):
        if strain is not None:
            height = max(height, 1.1-strain/scale)
        right = points[index+1][0]/cap if index+1 < len(points) else 1.1
        area += (right-switches/cap)*height
    return area


class _ParetoLedger(_Ledger):
    def __init__(self, oracle, budget, *, port_cache_bytes=0, compact_stencil=False,
                 interval_bounds=False, audit_bound_scopes=False, port_sample_bytes=0, indexed_scopes=False,
                 deferred_bounds=False, initial_lookup=False, active_columns=False, witness_direct=None,
                 selective_witness=False, audit_witness_keys=False, port_transform=None, audit_port_transform=False,
                 seconds=None, cpu_probe=None):
        from cyclelab.opt.streamed import peak_replay

        super().__init__(oracle, process_time_ns(), monotonic_ns(), budget, seconds,
                         interval_bounds=interval_bounds, audit_bound_scopes=audit_bound_scopes,
                         indexed_scopes=indexed_scopes, deferred_bounds=deferred_bounds, initial_lookup=initial_lookup,
                         active_columns=active_columns, witness_direct=witness_direct,
                         selective_witness=selective_witness, audit_witness_keys=audit_witness_keys,
                         port_transform=port_transform, audit_port_transform=audit_port_transform)
        self.port_cache_bytes = port_cache_bytes
        self.port_sample_bytes = port_sample_bytes
        self.compact_stencil = compact_stencil
        before = process_time_ns()
        self.clean_guard = cpu_probe in ("clean-dense","clean-split")
        if self.clean_guard:
            cpu_probe = "ordered-grid-off" if cpu_probe=="clean-dense" else "projected-split"
        self.audit_direct = cpu_probe=="direct-ordered-dense"
        if self.audit_direct:
            cpu_probe = "ordered-dense"
        self.service_lookup = isinstance(cpu_probe,str) and cpu_probe.startswith("lookup-")
        self.packed_power = None
        if self.service_lookup:
            cpu_probe = cpu_probe.removeprefix("lookup-")
        self.early_axis = cpu_probe in ("head-dense","head-eager","head-grid-off","head-split")
        if self.early_axis:
            cpu_probe = "grid-split" if cpu_probe=="head-split" else cpu_probe.replace("head-","ordered-")
            self.early_samples = []
        self.ordered_guard = cpu_probe in ("ordered-dense","ordered-eager","ordered-grid-off")
        if self.ordered_guard:
            cpu_probe = cpu_probe.replace("ordered-","ports-")
        self.packed_guard = cpu_probe in ("ports-dense","ports-eager","ports-grid-off")
        if self.packed_guard:
            cpu_probe = "projected-dense" if cpu_probe=="ports-grid-off" else cpu_probe.replace("ports-", "grid-")
            self.packed_transfer = {}
        self.channel_grid = cpu_probe in ("grid-dense","grid-split","grid-eager")
        if self.channel_grid:
            cpu_probe = cpu_probe.replace("grid-", "projected-")
        self.time_axis = cpu_probe in ("axis-dense","axis-split","axis-eager")
        if self.time_axis:
            cpu_probe = cpu_probe.replace("axis-","projected-")
        self.cache_phase = cpu_probe in ("sample-dense","sample-split","sample-eager")
        if self.cache_phase:
            cpu_probe = cpu_probe.replace("sample-","projected-")
        self.dense_guard = cpu_probe in ("projected-dense","projected-eager")
        self.split_guard = cpu_probe=="projected-split"
        self.carry_rows = cpu_probe=="projected-carry"
        self.packed_ports = cpu_probe=="projected-speed" or self.carry_rows or self.dense_guard or self.split_guard
        self.prefix_ports = cpu_probe=="projected-ports" or self.packed_ports
        self.late_bank = self.prefix_ports and cpu_probe!="projected-eager" and not self.clean_guard
        service_triangle = "integer" if cpu_probe=="projected-integer" else cpu_probe=="projected-triangle"
        self.share_spectrum = bool(service_triangle) or cpu_probe=="projected-shared"
        if self.share_spectrum:
            if getattr(oracle,"shared_waveform_replay",None) is not None:
                raise ValueError("Spectrum sharing needs the exact port replay")
            cpu_probe = "projected"
        else:
            self.peak_replay = peak_replay(oracle,single_grid=self.service_lookup)
        self.pareto_cpu_probe = cpu_probe not in (None, "projected")
        self.uniform_projector = None
        self.reuse_waves = False
        if cpu_probe == "projected":
            from cyclelab.opt.streamed import projected_peak_replay

            self.uniform_model = projected_peak_replay(oracle, fast_reduce=False, service_triangle=service_triangle)
            self.uniform_projector = self.uniform_model.score
            if self.share_spectrum:
                self.peak_replay = self.uniform_model._exact
        if self.prefix_ports:
            if self.packed_ports:
                self.history_buffer = np.empty((oracle.bins*8,25))
                self.constant_power = None
                if self.time_axis or self.early_axis:
                    self.port_spectrum = np.empty((40,oracle.bins//2+1),dtype=np.complex128)
            else:
                self.early_maps = np.ascontiguousarray(oracle.mappings[[0,21,24]].T)
            self.uniform_model = None
            self.uniform_projector = self._direct_projection
            self.pareto_cpu_probe = False
            self.share_spectrum = True
        self.common_peak_score = cpu_probe == "common"
        self.candidate_cpu = self.filter_cpu = 0
        self.stencil = _PhaseStencil(self)
        self.prepare_cpu_since(before)
        if self.late_bank:
            self.full = (1 << self.n)-1
        else:
            self.prepare()
        self.cap = oracle.cap
        self.levels = tuple(range(0, oracle.cap+1, 2))
        self.elites = {k: {} for k in self.levels}
        self.by_layer = Counter()
        self.reward = dict.fromkeys(self.levels, 0.)
        self.scale = None
        self.hv = 0.
        self.proposal_ns = 0
        self.ring_warm = False
        self.window_patience = None
        self.last_hv_progress = 0
        self.phase_score = self.mask_score = None
        self.phase_score_counts = {"phase_replays": 0, "score_only": 0, "guarded": 0, "unseen_layers": 0,
                                   "score_cpu_ns": 0, "max_guard_error_ue": 0.}

        if self.clean_guard:
            self.phase_score_counts.update(initial_banks=len(self.banks),direct_calls=0,
                                           separate_tasks=self.peak_replay.separate_grid_tasks)
        if self.audit_direct:
            self.phase_score_counts.update(direct_power_calls=0,separate_grid_tasks=self.peak_replay.separate_grid_tasks)

    def _direct_projection(self, design, mask=None):
        # The guard needs the same port history. The map is linear and
        # time independent, so it commutes with the inverse transform.
        if self.packed_ports:
            exact = self.peak_replay
            if (self.dense_guard or self.split_guard) and len(self.history)<4:
                # Consecutive layouts use the same power, including fixed heat.
                if not self.constant_power or self.constant_power[0]!=design[1:]:
                    self.constant_power = design[1:], rfft(exact._power(design[1:]),axis=0)
                spectrum = self.constant_power[1]
            elif self.service_lookup and len(self.history)>=5:
                if self.packed_power is None:
                    self.packed_power = exact.compile_power()
                    self.phase_score_counts.update(lookup_calls=0,lookup_verified=0)
                power = self.packed_power(mask)
                self.phase_score_counts["lookup_calls"] += 1
                count = self.phase_score_counts["lookup_calls"]
                if count<=2 or count%128==0:
                    if not np.array_equal(power,exact._power(design[1:])):
                        raise ArithmeticError("Opening service power differs from exact replay")
                    self.phase_score_counts["lookup_verified"] += 1
                spectrum = rfft(power,axis=0)
            else:
                spectrum = rfft(exact._power(design[1:]),axis=0)
                if self.clean_guard and len(self.history)>=5:
                    self.phase_score_counts["direct_calls"] += 1
                if self.audit_direct and len(self.history)>=5:
                    self.phase_score_counts["direct_power_calls"] += 1
            if self.packed_guard and self.ring_warm and "proof_end_ns" in self.phase_score_counts:
                return self._packed_guard(design[0],spectrum)
            if self.time_axis or self.early_axis and "proof_end_ns" not in self.phase_score_counts:
                return self._axis_projection(design[0], spectrum)
            ports = exact._ports_from_spectrum(design[0],spectrum,time_last=True)
            np.matmul(ports, exact._maps, out=self.history_buffer)
            scores, positions = exact._summarize_history(self.history_buffer.reshape(-1,8,25))
            return float(max(scores[0],scores[21],scores[24])), (scores, positions)
        ports = self.peak_replay._ports(design)
        vertices = (ports @ self.early_maps).reshape(self.oracle.bins, 8, 3)
        projected = float(np.ptp(vertices*1.e6, axis=0).max())
        return projected, self.peak_replay._summarize_ports(ports)

    def _packed_guard(self, layout, spectrum):
        # Same two complex products per port. Keep their output in FFT
        # order to avoid two transposes on every full-boundary replay.
        if layout not in self.packed_transfer:
            axes = (1,0,2) if self.ordered_guard else (2,1,0)
            kernels = np.ascontiguousarray(self.oracle.kernels[layout].transpose(*axes))
            self.packed_transfer[layout] = kernels
            if len(self.packed_transfer)==1:
                if self.ordered_guard:
                    self.port_response = np.empty(kernels.shape[:2],dtype=kernels.dtype)
                else:
                    self.port_response = np.empty_like(kernels[0])
                    self.port_work_buffer = np.empty_like(self.port_response)
                self.port_samples = []
        if self.ordered_guard:
            # Retain the reference complex contraction, including rounding
            # before the opening's exact score and tie comparisons.
            np.einsum("ofc,fc->of",self.packed_transfer[layout],spectrum,out=self.port_response)
        else:
            first,second = self.packed_transfer[layout]
            np.multiply(first, spectrum[:,0], out=self.port_response)
            np.multiply(second, spectrum[:,1], out=self.port_work_buffer)
            self.port_response += self.port_work_buffer
        wave = irfft(self.port_response,n=self.oracle.bins,axis=-1,overwrite_x=True)
        history = self.history_buffer.reshape(8,25,-1)
        exact = self.peak_replay
        np.matmul(exact._maps.T, wave.reshape(8,5,-1), out=history)
        span = history.max(axis=-1)-history.min(axis=-1)
        corners = span.argmax(axis=0)
        scores = np.empty(26)
        scores[:-1] = span[corners,exact._boundaries]*1e6
        scores[-1] = scores[:-1].max()
        selected = history[corners,exact._boundaries]
        positions = corners, selected.argmax(axis=1), selected.argmin(axis=1)
        tally = self.phase_score_counts
        count = tally.get("packed_calls",0)+1
        tally["packed_calls"] = count
        if count<=2 or count%128==0:
            self.port_samples.append((layout,spectrum,scores,positions))
        return float(max(scores[0],scores[21],scores[24])), (scores,positions)

    def _axis_projection(self, layout, spectrum):
        """Keep time contiguous from the inverse transform through both extremum searches."""
        model = self.peak_replay
        bins = self.oracle.bins
        np.einsum("foc,fc->of", self.oracle.kernels[layout], spectrum, out=self.port_spectrum)
        ports = irfft(self.port_spectrum, n=bins, axis=-1).reshape(8,5,bins)
        history = self.history_buffer.reshape(8,25,bins)
        np.matmul(model._maps.T, ports, out=history)
        spread = history.max(axis=2)-history.min(axis=2)
        corners = spread.argmax(axis=0)
        scores = np.empty(26)
        scores[:-1] = spread[corners, model._boundaries]*1e6
        scores[-1] = scores[:-1].max()
        peaks = history[corners, model._boundaries]
        positions = corners, peaks.argmax(axis=1), peaks.argmin(axis=1)
        tally = self.phase_score_counts
        if self.early_axis:
            self.early_samples.append((layout,spectrum,scores,positions))
        tally["axis_replays"] = tally.get("axis_replays",0)+1
        return float(max(scores[0],scores[21],scores[24])), (scores, positions)

    def prepare_projector(self):
        if self.prefix_ports and self.uniform_model is None:
            from cyclelab.opt.streamed import projected_peak_replay
            begin = process_time_ns()
            model = projected_peak_replay(self.oracle, fast_reduce=False, service_triangle="integer",
                                          exact=self.peak_replay)
            if not model.hull.get("service_triangle") or model.hull["retained"]!=[0,21,24]:
                raise ArithmeticError("Uncertified physical endpoint maps")
            if self.packed_ports:
                model.mask_power = self.packed_power or model.compile_mask_score(power_only=True)
            self.uniform_model = model
            self.phase_score_counts["witness_check"] = model.hull
            self.uniform_projector = model.score
            self.prepare_cpu_since(begin)

    def can_replay(self):
        return (super().can_replay() and (self.window_patience is None
                or len(self.history)-self.last_hv_progress < self.window_patience))

    def scan_incumbents(self, layout, mask):
        values = super().scan_incumbents(layout, mask)
        k = _switch_count(mask, self.n)
        elite = self.elites[k].get(layout)
        if (self.prefix_enabled or self.fft_variant is not None) and elite is None:
            return (*values, inf)
        return values if elite is None else (*values, elite[0])

    def selective_context(self, layout, mask, source):
        full, eligible, incumbents = super().selective_context(layout, mask, source)
        elite = self.elites[_switch_count(mask, self.n)].get(layout)
        if elite is None:
            return True, None, ()
        return full, eligible if self.ring_warm else None, (*incumbents, elite[0])

    def learn(self, layout, design, scores, extrema, *, selection=None, source_mask=None):
        if self.ring_warm:
            return super().learn(layout, design, scores, extrema, selection=selection, source_mask=source_mask)

    def meter_candidates(self, proposals):
        proposals = iter(proposals)
        while True:
            before = process_time_ns()
            proposal = next(proposals, None)
            self.candidate_cpu += process_time_ns()-before
            if proposal is None:
                return
            yield proposal

    def stamp_cpu_probe(self, row):
        generation = self.candidate_cpu
        screening = self.filter_cpu + self.witness_cpu + self.lower_bound_cpu
        scoring = self.replay_cpu
        elapsed = process_time_ns()-self.begin
        if generation+screening+scoring > elapsed:
            raise ArithmeticError("Pareto CPU probe measured overlapping phases")
        row.update(cpu_ns=elapsed, cpu_split_ns=[generation, screening, scoring, elapsed-generation-screening-scoring])

    def _resolve_priority(self, place, ranked, *, donors=False):
        """Only the minimum of a heap or the first four donors can affect this step."""
        if len(ranked)<2:
            return
        guard = 2.e-9
        if donors:
            first = nsmallest(5,ranked)
            ties = [v for (v,_),(w,_) in zip(first,first[1:]) if w-v<=guard]
        else:
            minimum = ranked[0][0]
            ties = [minimum] if any(v-minimum<=guard for v,_ in ranked[1:3]) else []
        if not ties:
            return
        clock = process_time_ns()
        pending = self.priority_index[place]
        work = self.phase_score_counts
        observed = self.observed[place]
        changed = False
        for i,(value,mask) in enumerate(ranked):
            if mask not in pending or not any(abs(value-v)<=guard for v in ties):
                continue
            exact = float(self.peak_replay(_design(place,mask,self.n))[0][-1])
            if abs(exact-value)>1.e-9:
                raise ArithmeticError("Uncertain donor exceeded priority guard")
            observed[mask] = exact
            pending.remove(mask)
            ranked[i] = exact,mask
            work["priority_replays"] += 1
            changed = True
        if changed and not donors:
            heapify(ranked)
            work["priority_updates"] += 1
        elapsed = process_time_ns()-clock
        self.replay_cpu += elapsed
        work["priority_ns"] += elapsed

    def _guard_priority(self, layout, mask, scores, design):
        # The descending heap and the four-donor ranking also compare two
        # non-incumbents. Materialize both if their priority intervals overlap.
        value = float(scores[-1])
        bucket = int(value*1.e8)
        index, pending = self.priority_index[layout]
        near = [other for b in (bucket-1,bucket,bucket+1) for other in index.get(b,())
                if abs(self.observed[layout][other]-value)<=2.e-9]
        index.setdefault(bucket,[]).append(mask)
        if not near:
            pending.add(mask)
            return None
        work = self.phase_score_counts
        for other in near:
            if other in pending:
                exact = self.peak_replay(_design(layout,other,self.n))[0][-1]
                if abs(exact-self.observed[layout][other])>1.e-9:
                    raise ArithmeticError("Opening priority exceeded the numerical guard")
                self.observed[layout][other] = float(exact)
                pending.remove(other)
                work["priority_updates"] += 1
        work["priority_replays"] += 1
        return self.peak_replay(design)

    def measure(self, layout, mask, source, lower=None, *, center=None, learn_below=None, precomputed=None):
        prior_hv = self.hv
        projected = None
        if self.uniform_projector is not None:
            # One identical scoring pass on every arm, including initialization.
            # Methods that use active cuts pay for their own peak witnesses.
            if mask in self.observed[layout]:
                raise ArithmeticError("Duplicate common projection")
            clock = process_time_ns()
            design = _design(layout, mask, self.n)
            early = self.prefix_ports and (len(self.history)<5 or _switch_count(mask,self.n)<=2
                                            or self.dense_guard and self.ring_warm)
            if early:
                projected, precomputed = self._direct_projection(design,mask)
                tally = self.phase_score_counts
                tally["port_scores"] = tally.get("port_scores",0)+1
            elif self.share_spectrum:
                if self.uniform_model is None:
                    self.prepare_projector()
                    clock = process_time_ns()
                # Both guard arms assemble the opening power directly. The
                # split arm also visits this branch for k > 2 before the window.
                split_open = self.clean_guard and self.ring_warm
                waveform, projected, spectrum = self.uniform_model._project(
                    design,with_spectrum=True,mask=mask if self.packed_ports and not split_open else None)
                if split_open:
                    self.phase_score_counts["direct_calls"] += 1
            elif self.reuse_waves:
                waveform, projected = self.uniform_model._project(design)
            else:
                projected = self.uniform_projector(design)
            elapsed = process_time_ns()-clock
            self.replay_cpu += elapsed
            work = self.phase_score_counts
            work["score_cpu_ns"] += elapsed
            work["phase_replays"] += 1
            k = _switch_count(mask, self.n)
            elite = self.elites[k].get(layout)
            if (not early and not self.ring_warm and not self.domains and source != "epsilon-highs"
                    and elite is not None and isfinite(projected)
                    and projected > max(elite[0], self.best_ue)+_SCAN_TIE_UE):
                work["score_only"] += 1
                self._record(layout, mask, candidate_id(design), projected, source, lower)
                self.by_layer[k] += 1
                self.history[-1].update(switches=k, hv=prior_hv)
                return design, None, None
            work["guarded"] += 1
            if self.reuse_waves and precomputed is None and elite is not None:
                # Keep the exact oracle for potential champions, ties and ambiguous
                # peaks. Only the witness consumer sees the common score's history.
                incumbents = self.scan_incumbents(layout, mask)
                if isfinite(projected) and projected > max(incumbents)+_TOLERANCE_UE:
                    clock = process_time_ns()
                    model = self.uniform_model
                    if self.reuse_waves in ("guard","lazy"):
                        model.last_score_margin_ue = 1.e-9
                    precomputed = model._peak_pairs(design, waveform, projected, incumbents)
                    if self.reuse_waves=="lazy" and not model.last_exact:
                        self.priority_index[layout].add(mask)
                    if self.reuse_waves=="guard" and not model.last_exact:
                        correction = self._guard_priority(layout,mask,precomputed[0],design)
                        if correction is not None:
                            precomputed = correction
                            model.last_exact = True
                    elapsed = process_time_ns()-clock
                    self.replay_cpu += elapsed
                    work["witness_cpu_ns"] += elapsed
                    work["witness_fallback"] += int(model.last_exact)
                    work["witness_reused"] += int(not model.last_exact)
            if self.share_spectrum and precomputed is None:
                # Keep the full inverse and all boundary/peak decisions. Only
                # the power grid and its forward transform have already run.
                clock = process_time_ns()
                exact = self.peak_replay
                if self.packed_ports:
                    ports = exact._ports_from_spectrum(layout,spectrum,time_last=True)
                    np.matmul(ports, exact._maps, out=self.history_buffer)
                    precomputed = exact._summarize_history(self.history_buffer.reshape(-1,8,25))
                else:
                    precomputed = exact._summarize_ports(exact._ports_from_spectrum(layout,spectrum))
                self.replay_cpu += process_time_ns()-clock
                work["shared_guard"] = work.get("shared_guard",0)+1
        result = super().measure(layout, mask, source, lower, center=center, learn_below=learn_below, precomputed=precomputed)
        row = self.history[-1]
        if self.reuse_waves=="guard" and (precomputed is None or self.uniform_model.last_exact):
            index = self.priority_index[layout][0]
            bucket = index.setdefault(int(row["strain_ue"]*1.e8),[])
            if not bucket or bucket[-1]!=mask:
                bucket.append(mask)
        if projected is not None:
            if self.dense_guard and early:
                row["direct_port"] = True
            error = abs(row["strain_ue"]-projected)
            if not isfinite(error) or error > _TOLERANCE_UE:
                raise ArithmeticError("Common projected objective differs from full waveform")
            work["max_guard_error_ue"] = max(work["max_guard_error_ue"], error)
        k = _switch_count(mask, self.n)
        self.by_layer[k] += 1
        row["switches"] = k
        elite = self.elites[k].get(layout)
        if elite is None or row["strain_ue"] < elite[0]:
            self.elites[k][layout] = row["strain_ue"], mask, *result[1:]
            if self.scale is not None:
                self.hv = switch_hv(self.objectives(), self.cap, self.scale)
        row["hv"] = self.hv
        if len(self.history)==4000 and hasattr(self.oracle,"prefix_snapshot"):
            self.oracle.prefix_snapshot(self.history)
        if self.hv > prior_hv:
            self.last_hv_progress = len(self.history)
        if self.pareto_cpu_probe:
            self.stamp_cpu_probe(row)
        return result

    def measure_phase(self, layout, mask, source, center):
        if self.phase_score is None:
            self.measure(layout, mask, source, center=center)
            return
        if self.ring_warm or self.domains or self.audit_route:
            raise ArithmeticError("A score-only replay cannot feed an active witness consumer")
        work = self.phase_score_counts
        work["phase_replays"] += 1
        k = _switch_count(mask, self.n)
        elite = self.elites[k].get(layout)
        if elite is None:
            work["unseen_layers"] += 1
            self.measure(layout, mask, source, center=center)
            return

        clock = process_time_ns()
        if self.mask_score is not None:
            score = self.mask_score(layout,int(mask))
        else:
            design = _design(layout, mask, self.n)
            score = self.phase_score(design)
        elapsed = process_time_ns()-clock
        self.replay_cpu += elapsed
        work["score_cpu_ns"] += elapsed
        if not isfinite(score) or score <= max(self.best_ue, elite[0])+_SCAN_TIE_UE:
            work["guarded"] += 1
            _, scores, _ = self.measure(layout, mask, source, center=center)
            if isfinite(score):
                work["max_guard_error_ue"] = max(work["max_guard_error_ue"], abs(float(scores[-1])-score))
            return

        work["score_only"] += 1
        name = (layout+":"+format(int(mask),f"0{self.n}b").translate(_CHIP_LABELS)
                if self.mask_score is not None else candidate_id(design))
        self._record(layout, mask, name, score, source)
        self.by_layer[k] += 1
        self.history[-1].update(switches=k, hv=self.hv)
        if len(self.history)==4000 and hasattr(self.oracle,"prefix_snapshot"):
            self.oracle.prefix_snapshot(self.history)
        if self.pareto_cpu_probe:
            self.stamp_cpu_probe(self.history[-1])

    def objectives(self):
        return [(k, min(item[0] for item in self.elites[k].values()) if self.elites[k] else None) for k in self.levels]

    def choose_layer(self, stalled, adaptive, *, prefix_floors=None, prefix_work=None):
        available = [k for k in self.levels[1:] if k not in stalled]
        missing = [k for k in available if not self.elites[k]]
        if missing:
            return missing[0]
        current = len(self.history)
        if adaptive:
            points = self.objectives()

            if prefix_floors is not None:
                # Prefix champions and floors are strain bounds for every at-most-k budget.
                ceiling, floor = 1.1, 1.1
                prefixes = []
                for k, value in points:
                    if value is not None:
                        ceiling = min(ceiling, value/self.scale)
                    floor = min(floor, prefix_floors[k//2]/self.scale)
                    prefixes.append((ceiling, min(ceiling, floor)))
                scores = []
                for k in available:
                    i = k//2
                    value = points[i][1]
                    uncertainty = sqrt(log(current)/(64+self.by_layer[k]))
                    optimistic = max(min(prefix_floors[i], value), value-0.08*self.scale*uncertainty)
                    trial = points.copy()
                    trial[i] = k, optimistic
                    hv_gain = switch_hv(trial, self.oracle.cap, self.scale)-self.hv
                    scaled = optimistic/self.scale
                    regret_gain = sum((ceiling-floor)**2-max(0., min(ceiling, scaled)-floor)**2
                                      for ceiling, floor in prefixes[i:])
                    base = hv_gain + self.reward[k] + 1e-4*uncertainty
                    scores.append((base+0.5*regret_gain/len(prefixes), base, k))
                if not scores:
                    return None
                chosen = max(scores, key=lambda row: row[0])[2]
                unbalanced = max(scores, key=lambda row: row[1])[2]
                prefix_work["allocations"] += 1
                prefix_work["changed"] += int(chosen != unbalanced)
                prefix_work["by_layer"][chosen//2] += 1
                return chosen

            def priority(k):
                uncertainty = sqrt(log(current)/(64+self.by_layer[k]))
                optimistic = [(j, value-0.08*self.scale*uncertainty if j == k else value) for j, value in points]
                marginal = switch_hv(optimistic, self.oracle.cap, self.scale)-self.hv
                return marginal + self.reward[k] + 1e-4*uncertainty

            return max(available, key=priority, default=None)
        return max(available, key=lambda k: self.reward[k]+0.008*sqrt(log(current)/(1+self.by_layer[k])), default=None)

    def proposals(self, target, rng, *, share=True, count_transfers=False):
        # A single block flip moves by -2, 0 or +2 cyclic switches.
        # Rotate over layouts and adjoining layer incumbents before random restart.
        before = process_time_ns()
        levels = (target, target-2, target+2) if share else (target,)
        sources = [(k, layout, state) for k in levels
                   for layout, state in self.elites.get(k, {}).items()]
        rng.shuffle(sources)
        seen = set()
        for k, layout, (_, center, scores, extrema) in sources:
            if self.compact_stencil:
                candidates = self.stencil.first_unseen(layout, center, scores, extrema, target, 6)
            else:
                candidates = self.stencil.ranked(layout, center, scores, extrema, target=target)[:6]
            for mask in candidates:
                node = layout, int(mask)
                if node not in seen:
                    seen.add(node)
                    yield node, "phase-cross-layer" if count_transfers and k != target else "phase-warm", center
        self.proposal_ns += process_time_ns()-before
        for _ in range(32):
            changes = set(rng.sample(range(self.n), target))
            high = rng.randrange(2)
            bits = 0
            for index in range(self.n):
                high ^= index in changes
                bits = (bits << 1) | high
            yield (rng.choice(self.layouts), bits), "layer-restart", None


def _pareto_start(oracle, start, budget, *, prefix=False, audit_route=False, fast_reduce=False,
                  port_cache_bytes=0, compact_stencil=False, projected=False, contiguous=False, time_block=False,
                  interval_bounds=False, audit_bound_scopes=False, port_sample_bytes=0, witness_mode=None,
                  indexed_scopes=False, deferred_bounds=False, initial_lookup=False, active_columns=False,
                  witness_direct=None, selective_witness=False, audit_witness_keys=False,
                  port_transform=None, audit_port_transform=False, meter_anchors=False, keep_zero_witnesses=False,
                  short_pulse_replay=False, batch_anchors=False, seconds=None, cpu_probe=None, clock_sample=None):
    _validate(oracle, seconds)
    if (not 2 <= oracle.cap <= len(oracle.trace["releases_ms"]) or oracle.cap % 2
            or type(budget) is not int or budget < 5):
        raise ValueError("Expected a positive even switch cap and a full initialization budget")
    ledger = _ParetoLedger(oracle, budget, port_cache_bytes=port_cache_bytes, compact_stencil=compact_stencil,
                           interval_bounds=interval_bounds, audit_bound_scopes=audit_bound_scopes,
                           port_sample_bytes=port_sample_bytes, indexed_scopes=indexed_scopes,
                           deferred_bounds=deferred_bounds, initial_lookup=initial_lookup, active_columns=active_columns,
                           witness_direct=witness_direct, selective_witness=selective_witness,
                           audit_witness_keys=audit_witness_keys, port_transform=port_transform,
                           audit_port_transform=audit_port_transform, seconds=seconds, cpu_probe=cpu_probe)
    ledger.audit_route = audit_route
    ledger.clock_sample = clock_sample
    if prefix:
        _install_prefix(ledger, fast_reduce=fast_reduce)
    elif projected or contiguous or time_block:
        _install_fft_waveform(ledger, projected=projected, time_block=time_block)
    elif witness_mode is not None:
        from cyclelab.opt.streamed import shortlisted_peak_replay

        clock = process_time_ns()
        ledger.witness_replay = shortlisted_peak_replay(ledger.oracle, witness_mode)
        ledger.prepare_cpu_since(clock)
    ledger.install_selective_witness()
    ledger.install_port_transform()
    if short_pulse_replay:
        before = process_time_ns()
        ledger.selective_replay = _ShortPulseReplay(ledger.peak_replay)
        ledger.selective_replay.work["short_pulse_setup_cpu_ns"] = process_time_ns()-before
    layout, mask = _initial_node(start, ledger.layouts, ledger.n)
    if _switch_count(mask, ledger.n) > oracle.cap or mask in (0, ledger.full):
        raise ValueError("The common starting schedule must be nonconstant and feasible")
    if meter_anchors:
        anchor_start = process_time_ns()
    anchors = {}
    if batch_anchors:
        tick = process_time_ns()
        anchors = ledger.peak_replay.constant_anchors(ledger.layouts)
        ledger.batch_anchor_cpu_ns = process_time_ns()-tick
    if keep_zero_witnesses:
        ledger.zero_witnesses = {}
    for chip in (0, ledger.full):
        for place in ledger.layouts:
            _, scores, extrema = ledger.measure(place, chip, "common-anchor", precomputed=anchors.get((place, chip)))
            if keep_zero_witnesses:
                ledger.zero_witnesses[place, chip] = float(scores[-1]), chip, scores, extrema
    if meter_anchors:
        ledger.anchor_cpu_ns = process_time_ns()-anchor_start
    ledger.scale = dict(ledger.objectives())[0]
    if ledger.scale is None or ledger.scale <= 0:
        raise ArithmeticError("The multiobjective zero-switch scale must be strictly positive")
    for row in ledger.history:
        row["hv"] = switch_hv([(0, row["best_ue"])], oracle.cap, ledger.scale)
    ledger.hv = ledger.history[-1]["hv"]
    ledger.measure(layout, mask, "common-start")
    if ledger.late_bank:
        ledger.prepare()
    return ledger


def _install_prefix(ledger, *, fast_reduce=False):
    from cyclelab.opt.streamed import prefix_peak_replay

    clock = process_time_ns()
    ledger.scan_replay = prefix_peak_replay(ledger.oracle, fast_reduce=True) if fast_reduce else prefix_peak_replay(ledger.oracle)
    ledger.prefix_enabled = True
    ledger.peak_replay = None
    ledger.prepare_cpu_since(clock)


def _install_fft_waveform(ledger, *, projected, time_block):
    clock = process_time_ns()
    if time_block:
        from cyclelab.opt.streamed import time_block_peak_replay

        ledger.scan_replay = time_block_peak_replay(ledger.oracle)
        ledger.fft_variant = "time_block"
    elif projected:
        from cyclelab.opt.streamed import projected_peak_replay

        ledger.scan_replay = projected_peak_replay(ledger.oracle)
        ledger.fft_variant = "projection"
    else:
        from cyclelab.opt.streamed import contiguous_peak_replay

        ledger.scan_replay = contiguous_peak_replay(ledger.oracle)
        ledger.fft_variant = "contiguous"
    ledger.peak_replay = None
    ledger.prepare_cpu_since(clock)


def _sample_two_switch_lower(ledger, domains, work):
    clock = process_time_ns()
    hull = getattr(ledger, "selective_replay", None)
    for domain in domains:
        builder = ledger.banks[domain.layout].two_switch_rows
        _, _, scores, (corners, peaks, troughs) = ledger.elites[0][domain.layout]
        bins = ledger.oracle.bins
        stride = max(1, bins//48)
        grid_size = _TWO_SWITCH_SIEVE_SAMPLE_CAP-8
        grid = [step*bins//grid_size for step in range(grid_size)]
        used_corners, applied = set(), False
        if not domain.pending.any():
            continue
        before = domain.lower.copy()
        order = hull.witness_order(scores) if isinstance(hull, _TwoSwitchHullReplay) else np.argsort(-scores[:-1], kind="stable")
        for boundary in order:
            corner = int(corners[boundary])
            if (len(used_corners) == _TWO_SWITCH_SIEVE_SCOPE_CAP or scores[boundary] <= 0.
                    or scores[boundary] < .9*scores[-1]):
                break
            if corner in used_corners:
                continue
            positions = np.flatnonzero(domain.pending)
            if not len(positions):
                break
            used_corners.add(corner)
            extremes = (int(troughs[boundary]), int(peaks[boundary]))
            local = [(time+offset) % bins for time in extremes for offset in (0, -stride, stride, 2*stride)]
            samples = tuple(dict.fromkeys((*local, *grid)))
            work["sieve_planned_scopes"] += 1
            work["sieve_planned_samples"] += len(samples)
            begin = process_time_ns()
            rows = builder.sampled_rows(int(boundary), corner, samples) if len(samples) > 1 else None
            filtered_at = process_time_ns()
            work["sieve_projection_cpu_ns"] += filtered_at-begin
            pruned = domain.apply_sieve(rows, positions) if rows is not None else None
            work["sieve_bound_cpu_ns"] += process_time_ns()-filtered_at
            if pruned is None:
                work["sieve_fallbacks"] += 1
                continue
            applied = True
            work["sieve_applied_scopes"] += 1
            work["sieve_applied_samples"] += len(samples)
            work["sieve_candidate_ranges"] += len(positions)
            work["sieve_pruned_candidates"] += pruned
        if applied:
            tightened = int(np.count_nonzero(domain.lower > before))
            work["sieve_applied_layouts"] += 1
            work["sieve_tightened_layouts"] += int(tightened > 0)
            work["sieve_tightened_candidates"] += tightened
    elapsed = process_time_ns()-clock
    work["sieve_cpu_ns"] += elapsed
    ledger.lower_bound_cpu += elapsed


def _batch_sample_two_switch_lower(ledger, domains, upper, work, *, active_samples=None, upper_candidates=None):
    clock = process_time_ns()
    first = work["batch_sieve_calls"] == 0
    work["batch_sieve_calls"] += 1
    work["batch_sieve_trigger_nfe"].append(len(ledger.history))
    work["batch_sieve_trigger_upper_ue"].append(upper)
    hull = ledger.selective_replay
    bins = ledger.oracle.bins
    step = max(1, bins//(4*ledger.n))
    grid = [sample*bins//64 for sample in range(64)]
    planned = []
    phase_begin = process_time_ns()
    for domain in domains:
        compressed = isinstance(domain, _ComplementTwoSwitchDomain)
        if "frontier_compactions" not in work:
            lower = domain.discounted(domain.lower) if compressed else domain.lower
            positions = np.flatnonzero(domain.pending & (upper-lower > _TOLERANCE_UE))
        else:
            live = domain.pending_positions()
            lower = domain.discounted(domain.lower[live]) if compressed else domain.lower[live]
            positions = live[upper-lower > _TOLERANCE_UE]
        if not len(positions):
            continue
        zero = ledger.elites[0][domain.layout]
        two = None if first else ledger.elites[2].get(domain.layout)
        if "chip_batch_majority_scopes" in work and not compressed:
            majority = 2*(domain.ends[positions]-domain.starts[positions]) > ledger.n
            for on_b, mask in ((False, 0), (True, ledger.full)):
                subset = positions[majority == on_b]
                if not len(subset):
                    continue
                anchor = ledger.zero_witnesses[domain.layout, mask]
                if two is not None and (2*two[1].bit_count() > ledger.n) == on_b:
                    anchor = two
                planned.append((domain, subset, anchor))
                work["chip_batch_majority_scopes"] += 1
        else:
            planned.append((domain, positions, zero if two is None else two))
    work["batch_sieve_phase_cpu_ns"] += process_time_ns()-phase_begin
    for domain, positions, elite in planned:
        begin = process_time_ns()
        compressed = isinstance(domain, _ComplementTwoSwitchDomain)
        _, _, scores, (corners, peaks, troughs) = elite
        boundary = int(hull.witness_order(scores)[0] if hull is not None else np.argmax(scores[:-1]))
        corner = int(corners[boundary])
        bank = ledger.banks[domain.layout]
        recent = (t for b, c, left, right in reversed(bank.rows) if b == boundary and c == corner for t in (left, right))
        offsets = (0, -1, 1, -step, step, -2*step, 2*step, -4*step, 4*step)
        times = [(t+offset) % bins for t in (int(troughs[boundary]), int(peaks[boundary])) for offset in offsets]
        samples = tuple(dict.fromkeys((*times, *grid, *recent)))[:_TWO_SWITCH_BATCH_SAMPLES]
        blocks = (len(positions)+_TWO_SWITCH_BATCH_COLUMNS-1)//_TWO_SWITCH_BATCH_COLUMNS
        work["batch_sieve_scopes"] += 1
        work["batch_sieve_samples"] += len(samples)
        work["batch_sieve_planned_columns"] += len(positions)
        work["batch_sieve_planned_blocks"] += blocks
        project = process_time_ns()
        work["batch_sieve_phase_cpu_ns"] += project-begin
        rows = bank.two_switch_rows.sampled_pulse_rows(boundary, corner, samples) if len(samples) > 1 else None
        bound = process_time_ns()
        work["batch_sieve_projection_cpu_ns"] += bound-project
        fused = "fused_batch_tables" in work
        coarse_upper = upper if "coarse_batch_scopes" in work else None
        tile_upper = upper if "tile_sieve_calls" in work else None
        choices = [] if upper_candidates is not None else None
        nomination = None if choices is None else (upper, choices)
        applied = domain.apply_batch_sieve(rows, positions, fused=fused, coarse_upper=coarse_upper, tile_upper=tile_upper,
                                           work=work, nomination=nomination) if rows is not None else None
        if applied is None:
            work["batch_sieve_fallbacks"] += 1
            work["batch_sieve_bound_cpu_ns"] += process_time_ns()-bound
            continue
        if active_samples is not None:
            active_samples[domain.layout] = boundary, corner
        if choices:
            score, position = min(choices)
            upper_candidates.append((score, domain.layout, position))
        tightened, pruned = applied
        update = domain.lower[positions]
        if compressed:
            update = domain.discounted(update)
        work["batch_sieve_bound_cpu_ns"] += process_time_ns()-bound
        work["batch_sieve_applied_scopes"] += 1
        if fused:
            work["fused_batch_tables"] += 1
        work["batch_sieve_applied_samples"] += len(samples)
        work["batch_sieve_columns"] += len(positions)
        work["batch_sieve_blocks"] += blocks
        work["batch_sieve_tightened_candidates"] += tightened
        work["batch_sieve_pruned_candidates"] += pruned
        work["batch_sieve_cut_candidates"] += int(np.count_nonzero(upper-update <= _TOLERANCE_UE))
    elapsed = process_time_ns()-clock
    work["batch_sieve_cpu_ns"] += elapsed
    ledger.lower_bound_cpu += elapsed


def _flush_two_switch_transfers(ledger, layout):
    if ledger.deferred_transfers is None:
        return False
    queues, work = ledger.deferred_transfers
    pending = queues[layout]
    if not pending:
        return False
    domain = ledger.domains[layout]
    bank = ledger.banks[layout]
    work["deferred_transfer_flushed"] += len(pending)
    for key in pending:
        start = process_time_ns()
        row = bank.transfer(key)
        ledger.witness_cpu += process_time_ns()-start
        if row is not None:
            work["deferred_transfer_materialized"] += 1
            ledger.apply(domain, [row])
    pending.clear()
    return True


def _replay_sampled_upper_candidates(ledger, candidates, work):
    domains = ledger.domains
    work["sampled_upper_nominations"] = len(candidates)
    work["sampled_upper_before_ue"] = min(domain.upper for domain in domains.values())
    for _, layout, position in sorted(candidates):
        domain = domains[layout]
        upper = min(scope.upper for scope in domains.values())
        lower = float(domain.lower[position])
        if isinstance(domain, _ComplementTwoSwitchDomain):
            lower = float(domain.discounted(lower))
        if not ledger.can_replay() or not domain.pending[position] or upper-lower <= _TOLERANCE_UE:
            continue
        mask = int(domain.masks[position])
        ledger.measure(layout, mask, "sampled-upper", lower, learn_below=upper)
        improved = ledger.history[-1]["strain_ue"] < upper
        work["sampled_upper_replays"] += 1
        work["sampled_upper_improvements"] += int(improved)
        key = "batch_first_witness_improvement_replays" if improved else "batch_first_witness_deferred_replays"
        work[key] += 1
        work["batch_first_replays"] += 1
    work["sampled_upper_after_ue"] = min(domain.upper for domain in domains.values())


def _sweep_competing_two_switch_grid(ledger, domains, upper, work):
    """Price a group of competing intervals on one complete projected time grid."""
    start = process_time_ns()
    work["competing_grid_calls"] += 1
    work["competing_grid_trigger_nfe"] = len(ledger.history)
    work["competing_grid_trigger_upper_ue"] = upper
    bins = ledger.oracle.bins
    applied = False
    if 2 <= bins <= _TWO_SWITCH_COMPETING_GRID_BINS:
        for domain in domains:
            if domain.upper <= upper+_TOLERANCE_UE:
                continue
            compressed = isinstance(domain, _ComplementTwoSwitchDomain)
            lower = domain.discounted(domain.lower) if compressed else domain.lower
            pending = np.flatnonzero(domain.pending & (upper-lower > _TOLERANCE_UE))
            if len(pending) < 2:
                continue
            order = np.argsort(lower[pending], kind="stable")[:_TWO_SWITCH_COMPETING_GRID_COLUMNS]
            positions = pending[order]
            elite = ledger.elites[2].get(domain.layout, ledger.elites[0][domain.layout])
            _, _, scores, (corners, _, _) = elite
            boundary = int(np.argmax(scores[:-1]))
            bank = ledger.banks[domain.layout]
            rows = bank.two_switch_rows.sampled_pulse_rows(boundary, int(corners[boundary]), range(bins))
            if rows is None or domain.apply_batch_sieve(rows, positions, fused=True) is None:
                continue
            lower = domain.discounted(domain.lower[positions]) if compressed else domain.lower[positions]
            cut = upper-lower <= _TOLERANCE_UE
            domain.pending[positions[cut]] = False
            work["competing_grid_scopes"] += 1
            work["competing_grid_samples"] += bins
            work["competing_grid_columns"] += len(positions)
            work["competing_grid_pruned"] += int(np.count_nonzero(cut))
            applied = True
    elapsed = process_time_ns()-start
    work["competing_grid_cpu_ns"] += elapsed
    ledger.lower_bound_cpu += elapsed
    return applied


def _refine_two_switch_lower(ledger, domains, upper, work):
    clock = process_time_ns()
    hull = getattr(ledger, "selective_replay", None)
    elites = ledger.elites[2]
    best = min(elites.items(), key=lambda row: (row[1][0], row[0]))[1]
    bins = ledger.oracle.bins
    step = max(1, bins//(2*ledger.n))
    work["refine_triggers"] += 1
    work["refine_trigger_nfe"].append(len(ledger.history))
    work["refine_trigger_upper_ue"].append(upper)
    for domain in domains:
        positions = np.flatnonzero(domain.pending & (upper-domain.lower > _TOLERANCE_UE))
        if not len(positions):
            continue
        previous = domain.lower[positions]
        order = np.argsort(previous, kind="stable")[:_TWO_SWITCH_REFINE_COLUMN_CAP]
        positions, previous = positions[order], previous[order]
        _, _, scores, (corners, peaks, troughs) = elites.get(domain.layout, best)
        boundary = int(hull.witness_order(scores)[0] if isinstance(hull, _TwoSwitchHullReplay) else np.argmax(scores[:-1]))
        corner = int(corners[boundary])
        offsets = (0, -1, 1, -step, step, -2*step, 2*step)
        endpoints = int(troughs[boundary]), int(peaks[boundary])
        bank = ledger.banks[domain.layout]
        recent = (time for b, c, first, last in reversed(bank.rows) if b == boundary and c == corner
                  for time in (first, last))
        window = [(time+offset) % bins for time in endpoints for offset in offsets]
        samples = tuple(dict.fromkeys((*window, *recent)))[:_TWO_SWITCH_SIEVE_SAMPLE_CAP]
        work["refine_planned_scopes"] += 1
        work["refine_planned_samples"] += len(samples)
        work["refine_planned_candidates"] += len(positions)
        begin = process_time_ns()
        rows = bank.two_switch_rows.sampled_rows(boundary, corner, samples) if len(samples) > 1 else None
        filtered_at = process_time_ns()
        work["refine_projection_cpu_ns"] += filtered_at-begin
        pruned = domain.apply_sieve(rows, positions) if rows is not None else None
        work["refine_bound_cpu_ns"] += process_time_ns()-filtered_at
        if pruned is None:
            work["refine_fallbacks"] += 1
            continue
        lower = domain.lower[positions]
        work["refine_applied_scopes"] += 1
        work["refine_applied_samples"] += len(samples)
        work["refine_candidate_ranges"] += len(positions)
        work["refine_tightened_candidates"] += int(np.count_nonzero(lower > previous))
        work["refine_pruned_candidates"] += pruned
        work["refine_cut_candidates"] += int(np.count_nonzero(upper-lower <= _TOLERANCE_UE))
    elapsed = process_time_ns()-clock
    work["refine_cpu_ns"] += elapsed
    ledger.lower_bound_cpu += elapsed


def _probe_two_switch_lower(ledger, domain, mask, lower, upper, replay, work):
    clock = process_time_ns()
    work["probe_calls"] += 1
    elites = ledger.elites[2]
    source = elites.get(domain.layout)
    if source is None:
        source = min(elites.items(), key=lambda row: (row[1][0], row[0]))[1]
    _, _, scores, (corners, _, _) = source
    boundary = int(np.argmax(scores[:-1]))
    corner = int(corners[boundary])
    builder = ledger.banks[domain.layout].two_switch_rows
    transfer = builder.projected_transfer(boundary, corner)
    fft_start = process_time_ns()
    work["probe_prefill_cpu_ns"] += fft_start-clock
    if transfer is None:
        work["probe_fallbacks"] += 1
        elapsed = process_time_ns()-clock
        work["probe_cpu_ns"] += elapsed
        ledger.lower_bound_cpu += elapsed
        return lower, False

    power = replay._power(_design(domain.layout, mask, ledger.n)[1:])
    spectrum = rfft(power, axis=0)
    waveform = irfft(np.einsum("fc,fc->f", transfer, spectrum), n=ledger.oracle.bins)
    work["probe_waveforms"] += 1
    first, last = sorted((int(waveform.argmin()), int(waveform.argmax())))
    bound_start = process_time_ns()
    work["probe_fft_cpu_ns"] += bound_start-fft_start
    pruned = False
    if first != last and np.isfinite(waveform).all():
        row = builder(boundary, (corner, first, last))
        position = domain.positions[mask]
        if np.isfinite(row).all():
            floors, _ = domain.dense_lower(row[None, :], np.array([position], dtype=np.intp))
            work["probe_bounded"] += 1
            stronger = float(floors[0])
            work["probe_tightened"] += int(stronger > lower)
            lower = max(lower, stronger)
            domain.lower[position] = lower
            # This exclusion holds as the global measured upper bound decreases.
            if upper-lower <= _TOLERANCE_UE:
                domain.pending[position] = False
                work["probe_pruned"] += 1
                pruned = True
        else:
            work["probe_fallbacks"] += 1
    else:
        work["probe_fallbacks"] += 1
    work["probe_bound_cpu_ns"] += process_time_ns()-bound_start
    elapsed = process_time_ns()-clock
    work["probe_cpu_ns"] += elapsed
    ledger.lower_bound_cpu += elapsed
    return lower, pruned


def _two_switch_complement_proof(oracle, layouts, n, *, hull=None, port_only=False, vectorized=False, screen_reject=False,
                                 rectangular_residual=False):
    trace, bins = oracle.trace, int(oracle.bins)
    companion = fixed_heat_power(trace, oracle.dt) if "fixed_heat" in trace else None
    companion_symmetric = companion is None or np.array_equal(companion[:, 0], companion[:, 1])
    setup = trace["setup_slot_ms"]
    setup_power = abs(trace["setup_energy_mJ"]/setup) if setup else 0.
    task_power = max(abs(level) for level in task_compute_powers(trace, n))
    companion_max = np.abs(companion).max(axis=0) if companion is not None else np.zeros(2)
    eps = np.finfo(float).eps
    power = abs(trace["idle_W_per_chip"])+max(task_power, setup_power)+companion_max
    power = np.nextafter(power*(1+8*eps), inf)
    # Parseval for the unnormalized forward DFT and normalized, weighted half spectrum.
    parseval = float(np.nextafter(sqrt(bins)*power.sum()*(1+8*eps), inf))
    mappings = np.asarray(oracle.mappings)*1e6
    mapping_scale = np.abs(mappings).sum(axis=1).max()
    guarded_mappings = mappings if hull is None else mappings[hull.vertices]
    denominator = n*(n-1)
    certificate = {}
    for layout in layouts:
        kernel = oracle.kernels[layout].reshape(-1, 8, 5, 2)
        kernel_scale = None
        frequencies = len(kernel)-1
        count = min(4, frequencies)
        if port_only:
            transfers = kernel[1:].transpose(1, 0, 2, 3)
            indices = np.arange(count)
        else:
            transfers = np.einsum("fpoc,bo->pfbc", kernel[1:], guarded_mappings)
            peak_frequency = np.max(np.abs(transfers), axis=(0, 2, 3))
            indices = np.argsort(-peak_frequency, kind="stable")[:count]
        sample = transfers[:, indices]
        swapped = sample[..., ::-1]
        residual = inf
        hull_residual = 0.
        if count and vectorized:
            left, right = sample[:, None], swapped[None]
            errors = np.concatenate((np.max(np.abs(left-right), axis=(2, 3, 4)),
                                     np.max(np.abs(left+right), axis=(2, 3, 4))), axis=1)
            match = errors.argmin(axis=1)
            corners = len(sample)
            signs = np.where(match < corners, 1, -1)[:, None, None, None]
            if screen_reject and port_only and companion_symmetric and count < frequencies:
                sampled = np.abs(sample-signs*swapped[match % corners]).max(axis=(1, 3))
                # Each port maximum grows over a larger frequency set. Deduct
                # rounding before taking a nonnegative projection to reject
                # the current match without using it to certify a reduction.
                sampled -= 32*eps*float(np.abs(sample).max())
                port_lower = np.maximum(np.nextafter(sampled, -inf), 0.)
                lower = float(np.nextafter(2*parseval*(1-64*eps)*(port_lower @ np.abs(mappings).T).max(), -inf))
                if isfinite(lower) and lower > _TWO_SWITCH_COMPLEMENT_ERROR_CAP_UE:
                    certificate[layout] = {"raw_residual_ue_per_w": None, "residual_ue_per_w": None,
                                           "complement_guard_boundaries": len(guarded_mappings),
                                           "complement_hull_residual_ue_per_w": 0., "error_ue": None, "roundoff_ue": None,
                                           "power_max_w": power.tolist(), "parseval_l1_bound_w": parseval,
                                           "checked_frequencies": count, "matching_frequencies": count,
                                           "total_frequencies": frequencies, "sample_error_lower_ue": lower,
                                           "companion_symmetric": True, "fallback": True, "fallback_reason": "sample-residual-bound",
                                           "pairs": 0, "domain_denominator": denominator, "representative_denominator": denominator}
                    continue
            difference = transfers-signs*transfers[match % corners, ..., ::-1]
            if rectangular_residual:
                # Bound the magnitude by the circumscribing square of its
                # real and imaginary components, including outward rounding.
                real = np.abs(difference.real).max(axis=(1, 3))
                imaginary = np.abs(difference.imag).max(axis=(1, 3))
                magnitude = np.nextafter(sqrt(2.)*np.maximum(real, imaginary), inf)
            else:
                magnitude = np.abs(difference).max(axis=(1, 3))
            residual = float((magnitude @ np.abs(mappings).T).max())
        elif count and np.isfinite(transfers).all():
            kernel_scale = float(np.abs(kernel).max())
            residual = 0.
            for corner, row in enumerate(sample):
                # A tentative match is cheap. Verify only that chosen sign and
                # corner against every non-DC frequency, boundary and chip column.
                matches = [np.max(np.abs(row-sign*swapped), axis=(1, 2, 3)) for sign in (1, -1)]
                direction, other = np.unravel_index(int(np.argmin(matches)), (2, len(sample)))
                sign = (1, -1)[direction]
                delta = np.abs(transfers[corner]-sign*transfers[other, ..., ::-1])
                distance = float((np.abs(mappings) @ delta.max(axis=(0, 2))).max() if port_only else delta.max())
                residual = max(residual, distance)
                if hull is not None:
                    difference = kernel[1:, corner]-sign*kernel[1:, other, :, ::-1]
                    port = np.nextafter(np.abs(difference).max(axis=(0, 2))+8*eps*kernel_scale, inf)
                    # The normalized hull weights are nonnegative and sum to one.
                    # Their contribution is bounded by the largest vertex residual.
                    correction = float((hull.residuals @ port).max())*1e6
                    if correction > 0.:
                        hull_residual = max(hull_residual, float(np.nextafter((1+16*eps)*correction, inf)))
        if kernel_scale is None:
            kernel_scale = float(np.abs(kernel).max())
        scale = kernel_scale*mapping_scale
        safe_residual = float(np.nextafter(residual+hull_residual+64*eps*scale, inf))
        # Allow for the forward/inverse FFT, projected dot products and the
        # rounding of both compared peak-to-peak scores, including their DC offset.
        # The same one-sided bound also applies after swapping the inputs again.
        roundoff = float(np.nextafter(128*eps*(bins.bit_length()+1)*scale*parseval, inf))
        error = float(np.nextafter(2*safe_residual*parseval+roundoff, inf))
        finite = all(isfinite(value) for value in (residual, safe_residual, error, parseval)) and np.isfinite(power).all()
        reason = None
        if not finite:
            reason = "nonfinite-bound"
        elif not companion_symmetric:
            reason = "asymmetric-fixed-heat"
        elif error > _TWO_SWITCH_COMPLEMENT_ERROR_CAP_UE:
            reason = "residual-bound"
        pairs = denominator//2 if reason is None else 0
        certificate[layout] = {"raw_residual_ue_per_w": residual if finite else None,
                               "residual_ue_per_w": safe_residual if finite else None,
                               "complement_guard_boundaries": len(guarded_mappings),
                               "complement_hull_residual_ue_per_w": hull_residual if finite else None,
                               "error_ue": error if finite else None, "roundoff_ue": roundoff if finite else None,
                               "power_max_w": power.tolist() if finite else None,
                               "parseval_l1_bound_w": parseval if finite else None, "checked_frequencies": frequencies,
                               "matching_frequencies": count, "companion_symmetric": bool(companion_symmetric),
                               "fallback": reason is not None, "fallback_reason": reason, "pairs": pairs,
                               "domain_denominator": denominator, "representative_denominator": denominator-pairs}
    return certificate


def _learn_two_switch_anchor(ledger, layout, bank, work, hull=None):
    _, mask, scores, extrema = ledger.elites[0][layout]
    selection = (scores, extrema, hull.witness_order(scores)) if hull is not None else None
    rows, _, _ = bank.learn(_design(layout, mask, ledger.n), scores, extrema, limit=2, selection=selection)
    work["anchor_rows"] += len(rows)
    return rows


def _restore_warm_two_switch(ledger, domains, work):
    clock = process_time_ns()
    rows_by_layout = {layout: _learn_two_switch_anchor(ledger, layout, bank, work)
                      for layout, bank in ledger.banks.items()}
    ledger.witness_cpu += process_time_ns()-clock
    for domain in domains:
        ledger.apply(domain, rows_by_layout[domain.layout])
    _sample_two_switch_lower(ledger, domains, work)
    work["warm_batch_presieve_skipped"] = False
    work["warm_batch_anchor_rows_skipped"] = 0
    work["warm_batch_restores"] += 1


def _apply_replayed_two_switch_cuts(ledger, domains, replays, upper, work):
    """Share a narrow batch of adverse extrema from the first broad sieve."""
    begin = process_time_ns()
    learned = []
    for domain in domains:
        bank = ledger.banks[domain.layout]
        pending = domain.pending & (upper-domain.lower > _TOLERANCE_UE)
        before = int(np.count_nonzero(pending))
        rows, used_corners = [], set()
        candidates = [(value-lower, design, scores, extrema) for layout, value, lower, design, scores, extrema in replays
                      if layout == domain.layout and value > upper+_TOLERANCE_UE]
        for _, design, scores, extrema in sorted(candidates, key=lambda row: -row[0]):
            if not before or len(rows) == 4:
                break
            boundary = int(np.argmax(scores[:-1]))
            corners, peaks, troughs = extrema
            corner = int(corners[boundary])
            first, last = sorted((int(peaks[boundary]), int(troughs[boundary])))
            if corner in used_corners or (boundary, corner, first, last) in bank.rows:
                continue
            used_corners.add(corner)
            selected, _, _ = bank.learn(design, scores, extrema, selection=(scores, extrema, (boundary,)), limit=1)
            rows.extend(selected)
        learned.append((domain, rows, before))
    build = process_time_ns()
    ledger.witness_cpu += build-begin
    for domain, rows, before in learned:
        ledger.apply(domain, rows)
        remaining = int(np.count_nonzero(domain.pending & (upper-domain.lower > _TOLERANCE_UE)))
        work["replay_cut_rows"] += len(rows)
        work["replay_cut_pruned"] += before-remaining
    work["replay_cut_witness_cpu_ns"] += build-begin
    work["replay_cut_cpu_ns"] += process_time_ns()-begin
    work["replay_cut_trigger_nfe"] = len(ledger.history)


def _cut_adverse_two_switch_frontier(ledger, domain, observation, upper, work):
    """Separate weak frontier keys using a rejected exact replay in their own layout."""
    begin = process_time_ns()
    positions = domain.pending_positions()
    lower = domain.lower[positions]
    positions = positions[upper-lower > _TOLERANCE_UE]
    elapsed = process_time_ns()-begin
    ledger.lower_bound_cpu += elapsed
    if len(positions) < 2:
        work["adverse_cpu_ns"] += elapsed
        return
    attempts = work["adverse_attempts_by_layout"]
    attempts[domain.layout] = attempts.get(domain.layout, 0)+1
    design, scores, (corners, peaks, troughs) = observation
    fringe = positions[np.argsort(domain.lower[positions], kind="stable")[:16]]
    builder = ledger.banks[domain.layout].two_switch_rows
    source = np.r_[1., schedule_vector(design[1:])]
    best, best_key, best_cuts = None, None, 0
    tried = set()
    for boundary in np.argsort(-scores[:-1], kind="stable"):
        corner = int(corners[boundary])
        if len(tried) == 2 or scores[boundary] <= upper+_TOLERANCE_UE:
            break
        if corner in tried:
            continue
        tried.add(corner)
        first, last = sorted((int(peaks[boundary]), int(troughs[boundary])))
        if first == last:
            continue
        # A guarded projected row avoids building another full-period table.
        tick = process_time_ns()
        row = _PackedPairRows.__call__(builder, int(boundary), (corner, first, last))
        mismatch = not np.isfinite(row).all() or abs(abs(row @ source)-scores[boundary]) > _AFFINE_PADDING_UE
        ledger.witness_cpu += process_time_ns()-tick
        work["adverse_trial_rows"] += 1
        if mismatch:
            work["adverse_source_rejects"] += 1
            continue
        tick = process_time_ns()
        floor, _ = domain.dense_lower(row[None, :], fringe)
        cuts = int(np.count_nonzero(upper-floor <= _TOLERANCE_UE))
        ledger.lower_bound_cpu += process_time_ns()-tick
        work["adverse_tested_pairs"] += len(fringe)
        if cuts > best_cuts:
            best, best_cuts = row, cuts
            best_key = int(boundary), (corner, first, last)
        if best_cuts == len(fringe):
            break
    if best is not None:
        ledger.apply(domain, [best])
        tick = process_time_ns()
        domain.global_cut(upper)
        work["adverse_applied_rows"] += 1
        work["adverse_prunes"] += int(np.count_nonzero(~domain.pending[positions]))
        ledger.lower_bound_cpu += process_time_ns()-tick
        if "adverse_transfer_calls" in work:
            for peer in ledger.domains.values():
                if peer is not domain:
                    _transfer_adverse_two_switch_cut(ledger, peer, best_key, upper, work)
    work["adverse_cpu_ns"] += process_time_ns()-begin


def _transfer_adverse_two_switch_cut(ledger, domain, key, upper, work):
    """Rebuild the same time-pair witness with the receiving layout's kernel."""
    start = process_time_ns()
    positions = domain.pending_positions()
    compressed = isinstance(domain, _ComplementTwoSwitchDomain)
    lower = domain.lower[positions]
    if compressed:
        lower = domain.discounted(lower)
    open_positions = positions[upper-lower > _TOLERANCE_UE]
    if not len(open_positions):
        elapsed = process_time_ns()-start
        ledger.lower_bound_cpu += elapsed
        work["adverse_transfer_cpu_ns"] += elapsed
        return
    fringe = open_positions[np.argsort(domain.lower[open_positions], kind="stable")[:16]]
    tick = process_time_ns()
    ledger.lower_bound_cpu += tick-start
    builder = ledger.banks[domain.layout].two_switch_rows
    row = _PackedPairRows.__call__(builder, *key)
    bound_start = process_time_ns()
    ledger.witness_cpu += bound_start-tick
    work["adverse_transfer_calls"] += 1
    if np.isfinite(row).all():
        floor, _ = domain.dense_lower(row[None, :], fringe)
        if compressed:
            floor = domain.discounted(floor)
        useful = bool(np.any(upper-floor <= _TOLERANCE_UE))
        work["adverse_transfer_pairs"] += len(fringe)
    else:
        useful = False
    ledger.lower_bound_cpu += process_time_ns()-bound_start
    if useful:
        ledger.apply(domain, [row])
        tick = process_time_ns()
        domain.global_cut(upper)
        work["adverse_transfer_prunes"] += int(np.count_nonzero(~domain.pending[open_positions]))
        work["adverse_transfer_rows"] += 1
        ledger.lower_bound_cpu += process_time_ns()-tick
    work["adverse_transfer_cpu_ns"] += process_time_ns()-start


class _TwoSwitchSpectrumProbe:
    """Find a peak pair without a forward FFT, then certify it as an affine row."""

    def __init__(self, ledger, work):
        self.ledger, self.work = ledger, work
        self.scopes = {}
        self.spectrum = self.prefix = None

    def refine(self, domain, mask, upper):
        layout = domain.layout
        if layout not in self.scopes or self.work["spectrum_probe_calls"] >= 16:
            return False
        if self.work["spectrum_probe_calls"] >= 4 and not self.work["spectrum_probe_pruned"]:
            return False
        clock = process_time_ns()
        ledger, work = self.ledger, self.work
        work["spectrum_probe_calls"] += 1
        boundary, corner = self.scopes[layout]
        builder = ledger.banks[layout].two_switch_rows
        transfer = builder.projected_transfer(boundary, corner)
        prior_bound_time = ledger.lower_bound_cpu
        pruned = False
        if transfer is not None:
            n = ledger.n
            if self.prefix is None:
                start = process_time_ns()
                self.spectrum = builder.model.spectrum.reshape(3*n+1, -1, 2)
                prefix = np.empty_like(self.spectrum[:n+1])
                prefix[0] = 0.
                np.cumsum(self.spectrum[1:n+1], axis=0, out=prefix[1:])
                self.prefix = prefix
                work["spectrum_probe_setup_cpu_ns"] += process_time_ns()-start
            position = domain.positions[mask]
            first, stop = int(domain.starts[position]), int(domain.ends[position])
            last = stop % n
            power = self.prefix[last]-self.prefix[first]
            if stop >= n:
                power += self.prefix[n]
            power += self.spectrum[0]+self.spectrum[n+1+first]+self.spectrum[2*n+1+last]
            wave = irfft(np.einsum("fc,fc->f", transfer, power), n=ledger.oracle.bins)
            peak, trough = int(wave.argmax()), int(wave.argmin())
            # The FFT nominates times. Only the guarded affine row can cut
            # a candidate, including near ties and roundoff in the spectrum.
            if peak != trough and wave[peak]-wave[trough] >= upper-_TOLERANCE_UE:
                row = builder(boundary, (corner, min(peak, trough), max(peak, trough)))
                lower, _ = domain.dense_lower(row[None, :], np.array([position], dtype=np.intp))
                work["spectrum_probe_rows"] += 1
                if upper-float(lower[0]) <= _TOLERANCE_UE:
                    ledger.apply(domain, [row])
                    domain.lower[position] = max(float(domain.lower[position]), float(lower[0]))
                    domain.pending[position] = False
                    work["spectrum_probe_pruned"] += 1
                    pruned = True
        elapsed = process_time_ns()-clock
        work["spectrum_probe_cpu_ns"] += elapsed
        ledger.lower_bound_cpu = prior_bound_time+elapsed
        return pruned


class _TwoSwitchBoundaryProbe:
    """Test three boundary directions and reuse the ports on full replay."""

    def __init__(self, ledger, work):
        self.ledger, self.work = ledger, work
        mapping = ledger.oracle.mappings
        centered = mapping-mapping.mean(axis=0)
        first = int(np.sum(centered**2, axis=1).argmax())
        offset = mapping-mapping[first]
        last = int(np.sum(offset**2, axis=1).argmax())
        axis = offset[last]
        remainder = offset-(offset @ axis)[:, None]*axis/(float(axis @ axis) or 1.)
        third = int(np.sum(remainder**2, axis=1).argmax())
        boundaries = list(dict.fromkeys((first, last, third)))
        self.mappings = np.ascontiguousarray(mapping[boundaries].T)
        self.padding_scale = 64e6*np.finfo(float).eps*float(np.abs(self.mappings).sum(axis=0).max())
        self.replay = ledger.peak_replay
        self.propagate = "boundary_cut_rows" in work
        self.used_cuts = set()
        work["boundary_probe_indices"] = boundaries

    def evaluate(self, domain, mask, upper):
        work, ledger = self.work, self.ledger
        calls = work["boundary_probe_calls"]
        if self.propagate:
            if calls >= 4 or calls >= 2 and not work["boundary_cut_pruned"]:
                return False, None
        elif calls >= 16 or calls >= 4 and not work["boundary_probe_pruned"]:
            return False, None
        prior_bound_ns = ledger.lower_bound_cpu
        begin = process_time_ns()
        ports = self.replay._ports(_design(domain.layout, mask, ledger.n))
        projected_at = process_time_ns()
        history = (ports @ self.mappings).reshape(ledger.oracle.bins, 8, -1)
        amplitudes = np.ptp(history, axis=0)
        padding = _AFFINE_PADDING_UE+self.padding_scale*float(np.abs(ports).max())
        lower = max(0., float(np.nextafter(amplitudes.max()*1e6-padding, -inf)))
        if self.propagate:
            if self._apply_cut(domain, history, amplitudes, upper):
                lower = max(lower, float(domain.lower[domain.positions[mask]]))
        effective = float(domain.discounted(lower)) if isinstance(domain, _ComplementTwoSwitchDomain) else lower
        work["boundary_probe_calls"] += 1
        if isfinite(effective) and upper-effective <= _TOLERANCE_UE:
            position = domain.positions[mask]
            domain.lower[position] = max(float(domain.lower[position]), lower)
            domain.pending[position] = False
            work["boundary_probe_pruned"] += 1
            elapsed = process_time_ns()-begin
            work["boundary_probe_cpu_ns"] += elapsed
            ledger.lower_bound_cpu = prior_bound_ns+elapsed
            return True, None
        fallback = process_time_ns()
        result = self.replay._summarize_ports(ports)
        ledger.replay_cpu += projected_at-begin+process_time_ns()-fallback
        work["boundary_probe_cpu_ns"] += fallback-projected_at
        ledger.lower_bound_cpu = prior_bound_ns+fallback-projected_at
        return False, result

    def _apply_cut(self, domain, history, amplitudes, upper):
        if not np.isfinite(amplitudes).all():
            return False
        corner, index = np.unravel_index(int(amplitudes.argmax()), amplitudes.shape)
        boundary = self.work["boundary_probe_indices"][index]
        wave = history[:, corner, index]
        first, last = sorted((int(wave.argmin()), int(wave.argmax())))
        bank = self.ledger.banks[domain.layout]
        key = boundary, int(corner), first, last
        if first == last or key in bank.rows or (domain.layout, key) in self.used_cuts:
            return False
        compressed = isinstance(domain, _ComplementTwoSwitchDomain)
        lower = domain.discounted(domain.lower) if compressed else domain.lower
        before = np.count_nonzero(domain.pending & (upper-lower > _TOLERANCE_UE))
        row = bank.two_switch_rows(boundary, (int(corner), first, last))
        self.ledger.apply(domain, [row])
        self.used_cuts.add((domain.layout, key))
        lower = domain.discounted(domain.lower) if compressed else domain.lower
        after = np.count_nonzero(domain.pending & (upper-lower > _TOLERANCE_UE))
        self.work["boundary_cut_rows"] += 1
        self.work["boundary_cut_pruned"] += int(before-after)
        return True


class _TwoSwitchConvexReplay:
    """Keep full replays when omitted boundaries can affect the score or witnesses."""

    def __init__(self, replay, work):
        self.replay, self.work = replay, work
        mapping = replay._maps.T
        initial = mapping-mapping.mean(axis=0)
        first = int(np.sum(initial**2, axis=1).argmax())
        offset = mapping-mapping[first]
        second = int(np.sum(offset**2, axis=1).argmax())
        axis = offset[second]
        distance = offset-(offset @ axis)[:, None]*axis/(float(axis @ axis) or 1.)
        third = int(np.sum(distance**2, axis=1).argmax())
        self.vertices = np.asarray(sorted({first, second, third}), dtype=np.intp)
        self.enabled = len(self.vertices) == 3
        if not self.enabled:
            return
        self.maps = np.ascontiguousarray(mapping[self.vertices].T)
        others = np.flatnonzero(~np.isin(np.arange(len(mapping)), self.vertices))
        origin = self.maps[:, 0]
        basis = self.maps[:, 1:]-origin[:, None]
        gram = basis.T @ basis
        if not np.isfinite(gram).all() or np.linalg.det(gram) <= 64*np.finfo(float).eps*float(np.trace(gram))**2:
            self.enabled = False
            return
        partial = np.linalg.solve(gram, ((mapping[others]-origin) @ basis).T).T
        weights = np.column_stack((1-partial.sum(axis=1), partial))
        self.enabled = bool(np.isfinite(weights).all() and weights.min() >= -1e-12)
        if not self.enabled:
            return
        np.maximum(weights, 0., out=weights)
        weights /= weights.sum(axis=1, keepdims=True)
        scale = max(float(np.abs(mapping).max()), np.finfo(float).tiny)
        error = np.abs(mapping[others]-weights @ self.maps.T)
        error += 32*np.finfo(float).eps*scale
        self.weights = weights
        self.residual = float(error.sum(axis=1).max())
        self.roundoff_scale = 128e6*np.finfo(float).eps*float(np.abs(mapping).sum(axis=1).max())
        self.work["convex_replay_vertices"] = self.vertices.tolist()

    def witness_order(self, scores):
        return np.argsort(-scores[:-1], kind="stable")

    def __call__(self, design, full, eligible, needed, incumbents, *, learn_below=None):
        work = self.work
        work["convex_replay_calls"] += 1
        ports = self.replay._ports(design)
        skip_above = None if full or learn_below is None else max(learn_below, max(incumbents, default=-inf)+_SCAN_TIE_UE)
        if self.enabled and not full and (needed <= len(self.vertices) or skip_above is not None):
            started = process_time_ns()
            history = (ports @ self.maps).reshape(self.replay._oracle.bins, 8, 3)
            span = np.ptp(history, axis=0)*1e6
            corners = span.argmax(axis=0)
            cols = np.arange(3)
            scores = span[corners, cols]
            order = np.argsort(-scores, kind="stable")
            magnitude = float(np.abs(ports).max())
            rounding = self.roundoff_scale*magnitude
            omitted = float((self.weights @ span.T).max())+2e6*self.residual*magnitude+rounding
            best = scores[order[0]]
            finite = np.isfinite(scores).all()
            if finite and skip_above is not None and best-rounding > max(skip_above, omitted):
                work["convex_replay_reduced"] += 1
                work["convex_replay_unlearned"] += 1
                work["convex_replay_reduce_cpu_ns"] += process_time_ns()-started
                return np.array([best]), None, None
            if (finite and needed <= len(self.vertices) and scores[order[needed-1]]-rounding > omitted
                    and np.all(-np.diff(scores[order[:needed]]) > 2*rounding)
                    and all(best-rounding > value+_SCAN_TIE_UE for value in incumbents)):
                waves = history[:, corners, cols]
                peaks, troughs = waves.argmax(axis=0), waves.argmin(axis=0)
                selected = order[:needed]
                closed_spans = np.count_nonzero(span[:, selected] >= scores[selected]-2*rounding, axis=0)
                margin = 2e-6*rounding
                high = np.count_nonzero(waves[:, selected] >= waves[peaks[selected], selected]-margin, axis=0)
                low = np.count_nonzero(waves[:, selected] <= waves[troughs[selected], selected]+margin, axis=0)
                eligible_prefix = eligible is None or all(eligible(int(self.vertices[i]), int(corners[i]), int(peaks[i]),
                                                                   int(troughs[i])) for i in selected)
                if eligible_prefix and np.all((closed_spans == 1) & (high == 1) & (low == 1)):
                    full_scores = np.full(26, -np.inf)
                    full_scores[self.vertices], full_scores[-1] = scores, scores[order[0]]
                    extrema = tuple(np.zeros(25, dtype=np.intp) for _ in range(3))
                    for target, source in zip(extrema, (corners, peaks, troughs), strict=True):
                        target[self.vertices] = source
                    work["convex_replay_reduced"] += 1
                    work["convex_replay_reduce_cpu_ns"] += process_time_ns()-started
                    return np.array([full_scores[-1]]), None, (full_scores, extrema, self.vertices[order])
            work["convex_replay_reduce_cpu_ns"] += process_time_ns()-started
        scores, extrema = self.replay._summarize_ports(ports, skip_extrema_above=skip_above)
        work["convex_replay_full"] += 1
        work["convex_replay_unlearned"] += int(extrema is None)
        return scores, extrema, None


class _SpectralVertexReplay(_TwoSwitchConvexReplay):
    """Evaluate only projected vertex spectra when the score cannot improve."""

    def __init__(self, replay, work, *, factor_vertices=False):
        super().__init__(replay, work)
        self.projected = {}
        self.bins = int(replay._oracle.bins)
        self.factor_pair = None
        if self.enabled:
            # The mapping reconstruction residual bounds omitted waveforms.
            # The second term covers both rounded projection/FFT orderings.
            mapping_norm = float(np.abs(replay._maps).sum(axis=0).max())
            eps = np.finfo(float).eps
            self.relative_error = 2e6*self.residual+256e6*eps*(self.bins.bit_length()+1)*mapping_norm
            if factor_vertices:
                for first, second in combinations(range(3), 2):
                    difference = self.maps[:, second]-self.maps[:, first]
                    changed = np.flatnonzero(difference)
                    if len(changed) == 1:
                        port = int(changed[0])
                        self.factor_pair = first, second, port, float(difference[port])
                        # The additional scalar product and sum are covered
                        # separately from the original projection/FFT bound.
                        self.relative_error += 64e6*eps*mapping_norm
                        break

    def projection(self, layout):
        if layout not in self.projected:
            tick = process_time_ns()
            kernel = self.replay._oracle.kernels[layout].reshape(-1, 8, 5, 2)
            weights = np.full(len(kernel), 2./self.bins)
            weights[0] = 1./self.bins
            if self.bins % 2 == 0:
                weights[-1] = 1./self.bins
            if self.factor_pair is None:
                norm = float(np.einsum("f,fcpi->cp", weights, np.abs(kernel)).max())
                projected = np.einsum("fcpi,pv->fcvi", kernel, self.maps)
            else:
                first, second, port, delta = self.factor_pair
                remaining = 3-first-second
                # Normalize the port dimension once so the last axis of
                # the projected kernel carries contiguous frequency samples.
                order = np.ascontiguousarray(kernel.transpose(1, 3, 0, 2))
                flattened = order.reshape(-1, order.shape[-1])
                pair = (flattened @ self.maps[:, [first, remaining]]).reshape(*order.shape[:-1], 2)
                projected = np.empty((8, 3, 2, len(kernel)), dtype=kernel.dtype)
                projected[:, first] = pair[..., 0]
                projected[:, remaining] = pair[..., 1]
                projected[:, second] = pair[..., 0]+delta*order[..., port]
                absolute = np.abs(order.real)+np.abs(order.imag)
                mass = absolute.sum(axis=1).transpose(0, 2, 1) @ weights
                norm = float(mass.max())*(1+_BlockedPulseRows.gamma(2*len(weights)+16))
                self.work["spectral_vertex_factored_layouts"] += 1
            envelope = float(np.nextafter(norm*self.relative_error, inf))
            self.projected[layout] = projected, envelope
            self.work["spectral_vertex_layouts"] += 1
            self.work["spectral_vertex_projection_cpu_ns"] += process_time_ns()-tick
        return self.projected[layout]

    def __call__(self, design, full, eligible, needed, incumbents, *, learn_below=None):
        self.work["spectral_vertex_calls"] += 1
        if full or learn_below is None or not self.enabled:
            scores, extrema = self.replay(design)
            return scores, extrema, None
        start = process_time_ns()
        layout = design[0]
        spectrum = rfft(self.replay._power(design[1:]), axis=0)
        projected, factor = self.projection(layout)
        margin = float(np.nextafter(factor*np.abs(spectrum).max(), inf))
        self.work["spectral_vertex_attempts"] += 1
        if 0. <= margin <= _TWO_SWITCH_PROJECTION_PADDING_UE:
            if self.factor_pair is None:
                response = np.einsum("fcvi,fi->fcv", projected, spectrum)
                time_axis = 0
            else:
                response = projected[:, :, 0]*spectrum[:, 0]+projected[:, :, 1]*spectrum[:, 1]
                time_axis = -1
            waveform = irfft(response, n=self.bins, axis=time_axis)
            score = float(np.ptp(waveform, axis=time_axis).max()*1e6)
            upper = max(learn_below, max(incumbents, default=-inf)+_SCAN_TIE_UE)
            if isfinite(score) and score-margin > upper:
                self.work["spectral_vertex_reduced"] += 1
                self.work["spectral_vertex_margin_ue"] = max(self.work["spectral_vertex_margin_ue"], margin)
                self.work["spectral_vertex_cpu_ns"] += process_time_ns()-start
                return np.array([score]), None, None
        self.work["spectral_vertex_fallbacks"] += 1
        self.work["spectral_vertex_cpu_ns"] += process_time_ns()-start
        scores, extrema = self.replay._summarize_ports(self.replay._ports_from_spectrum(layout, spectrum))
        return scores, extrema, None


class _ShortPulseReplay:
    """Recompose noncompetitive short moves from exact zero-switch anchors."""

    def __init__(self, replay):
        if not isinstance(replay, _FastPeakReplay):
            raise ValueError("The short-pulse proof requires the fixed-grid full replay")
        self.replay = replay
        self.bins = int(replay._oracle.bins)
        self.times = np.arange(self.bins)
        self.anchors, self.prefixes = {}, {}
        self.map_norm = float(np.abs(replay._maps).sum(axis=0).max())
        self.roundoff = _BlockedPulseRows.gamma(128*(self.bins.bit_length()+1))
        self.prefix_error = _BlockedPulseRows.gamma(2*self.bins+32)
        self.work = Counter(short_pulse_anchors=0, short_pulse_attempts=0, short_pulse_prefixes=0,
                            short_pulse_compile_cpu_ns=0, short_pulse_cpu_ns=0, short_pulse_reduced=0,
                            short_pulse_fallbacks=0, short_pulse_max_margin_ue=0.)

    def witness_order(self, scores):
        return np.argsort(-scores[:-1], kind="stable")

    def compile(self, layout):
        if layout not in self.prefixes:
            start = process_time_ns()
            kernel = self.replay._oracle.kernels[layout]
            weights = np.full(len(kernel), 2./self.bins)
            weights[0] = 1./self.bins
            if self.bins % 2 == 0:
                weights[-1] = 1./self.bins
            norm = float((weights @ np.abs(kernel).reshape(len(kernel), -1)).reshape(-1, 2).sum(axis=1).max())
            norm *= 1+self.prefix_error
            impulse = irfft(kernel, n=self.bins, axis=0)
            prefix = np.zeros((2*self.bins+1, *impulse.shape[1:]))
            np.cumsum(np.concatenate((impulse, impulse), axis=0), axis=0, out=prefix[1:])
            gain = float(np.abs(impulse).sum(axis=(0, 2)).max())*(1+self.prefix_error)
            gain += self.bins*self.roundoff*norm
            self.prefixes[layout] = prefix, norm, gain
            self.work["short_pulse_prefixes"] += 1
            self.work["short_pulse_compile_cpu_ns"] += process_time_ns()-start
        return self.prefixes[layout]

    def shifted(self, layout, reference, changes, edges, power_range):
        prefix, norm, gain = self.compile(layout)
        result = reference.copy()
        total = 0.
        for first, stop in zip(edges[:-1], edges[1:], strict=True):
            amplitude = changes[first]
            if not amplitude.any():
                continue
            width = int(stop-first)
            left = (self.times-stop+1) % self.bins
            pulse = prefix[left+width]-prefix[left]
            result += pulse @ amplitude
            total += float(np.abs(amplitude).sum())
        # Enclose both FFT orderings, the input subtraction, two prefix
        # endpoints per pulse, their weighted sum and the final peak range.
        waveform_error = (4*self.roundoff*norm*self.bins*power_range
                          + (4*self.prefix_error*gain+2*self.roundoff*norm*self.bins)*total
                          + 8*self.roundoff*gain*power_range)
        margin = float(np.nextafter(2e6*self.map_norm*waveform_error, inf))
        return result, margin

    def __call__(self, design, full, eligible, needed, incumbents, *, learn_below=None):
        layout = design[0]
        policy = design[1:]
        ones = sum(policy)
        if ones in (0, len(policy)):
            power = self.replay._power(policy)
            ports = self.replay._ports_from_spectrum(layout, rfft(power, axis=0))
            self.anchors[layout, int(bool(ones))] = power, ports.reshape(self.bins, -1)
            self.work["short_pulse_anchors"] += 1
            scores, extrema = self.replay._summarize_ports(ports)
            return scores, extrema, None
        if full or learn_below is None or min(ones, len(policy)-ones) > 3:
            scores, extrema = self.replay(design)
            return scores, extrema, None
        start = process_time_ns()
        base, reference = self.anchors[layout, int(2*ones > len(policy))]
        power = self.replay._power(policy)
        changes = power-base
        edges = np.r_[0, np.flatnonzero(np.any(changes[1:] != changes[:-1], axis=1))+1, self.bins]
        self.work["short_pulse_attempts"] += 1
        if np.count_nonzero(np.any(changes[edges[:-1]], axis=1)) <= 5:
            power_range = max(float(np.abs(power).max()), float(np.abs(base).max()))
            ports, margin = self.shifted(layout, reference, changes, edges, power_range)
            if 0. <= margin <= _TWO_SWITCH_PROJECTION_PADDING_UE:
                self.work["short_pulse_max_margin_ue"] = max(self.work["short_pulse_max_margin_ue"], margin)
                threshold = max(learn_below, max(incumbents, default=-inf)+_SCAN_TIE_UE)+margin
                scores, extrema = self.replay._summarize_ports(ports.reshape(-1, 5), skip_extrema_above=threshold)
                if extrema is None and np.isfinite(scores).all():
                    self.work["short_pulse_reduced"] += 1
                    self.work["short_pulse_cpu_ns"] += process_time_ns()-start
                    return scores, None, None
        self.work["short_pulse_fallbacks"] += 1
        self.work["short_pulse_cpu_ns"] += process_time_ns()-start
        ports = self.replay._ports_from_spectrum(layout, rfft(power, axis=0))
        scores, extrema = self.replay._summarize_ports(ports)
        return scores, extrema, None


class _MergedPortReplay:
    """Combine nearly identical mapping columns under a waveform error envelope."""

    def __init__(self, replay, work):
        self.replay, self.work = replay, work
        self.bins = int(replay._oracle.bins)
        self.kernels = {}
        mapping = replay._maps
        mapping_norm = float(np.abs(mapping).sum(axis=0).max())
        differences = ((float(np.abs(mapping[i]-mapping[j]).max()), i, j)
                       for i, j in combinations(range(mapping.shape[0]), 2))
        residual, first, second = min(differences)
        self.enabled = isfinite(residual) and residual <= 1e-9*mapping_norm
        if self.enabled:
            self.first, self.second = first, second
            self.retained = [port for port in range(mapping.shape[0]) if port != second]
            self.maps = np.ascontiguousarray(mapping[self.retained])
            eps = np.finfo(float).eps
            self.relative_error = 2e6*residual+256e6*eps*(self.bins.bit_length()+1)*mapping_norm
            self.work["merged_port_indices"] = [first, second]
            self.work["merged_port_mapping_residual"] = residual

    def witness_order(self, scores):
        return np.argsort(-scores[:-1], kind="stable")

    def prepare(self, layout):
        if layout not in self.kernels:
            tick = process_time_ns()
            raw = self.replay._oracle.kernels[layout].reshape(-1, 8, 5, 2)
            weights = np.full(len(raw), 2./self.bins)
            weights[0] = 1./self.bins
            if self.bins % 2 == 0:
                weights[-1] = 1./self.bins
            norm = float(np.einsum("f,fcpi->cp", weights, np.abs(raw)).max())
            merged = raw[:, :, self.retained].copy()
            merged[:, :, self.first] += raw[:, :, self.second]
            packed = np.ascontiguousarray(merged.transpose(1, 2, 3, 0))
            self.kernels[layout] = packed, float(np.nextafter(norm*self.relative_error, inf))
            self.work["merged_port_layouts"] += 1
            self.work["merged_port_prepare_cpu_ns"] += process_time_ns()-tick
        return self.kernels[layout]

    def __call__(self, design, full, eligible, needed, incumbents, *, learn_below=None):
        self.work["merged_port_calls"] += 1
        if full or not self.enabled:
            scores, extrema = self.replay(design)
            return scores, extrema, None
        tick = process_time_ns()
        layout = design[0]
        spectrum = rfft(self.replay._power(design[1:]), axis=0)
        kernel, factor = self.prepare(layout)
        margin = float(np.nextafter(factor*np.abs(spectrum).max(), inf))
        self.work["merged_port_attempts"] += 1
        if 0. <= margin <= _TWO_SWITCH_PROJECTION_PADDING_UE:
            response = kernel[:, :, 0]*spectrum[:, 0]+kernel[:, :, 1]*spectrum[:, 1]
            ports = irfft(response, n=self.bins, axis=-1).transpose(2, 0, 1)
            history = (ports @ self.maps)
            if learn_below is not None:
                threshold = max(learn_below, max(incumbents, default=-inf)+_SCAN_TIE_UE)+margin
                scores, extrema = self.replay._summarize_history(history, skip_extrema_above=threshold)
                accepted = extrema is None
            else:
                result = self.replay._summarize_history(history, guard=True)
                scores, extrema = result[:2]
                accepted = _MeasuredPortReplay._guard(result, margin/2., False, eligible, needed, incumbents) is None
            if accepted and np.isfinite(scores).all():
                self.work["merged_port_reduced"] += 1
                self.work["merged_port_score_only"] += int(extrema is None)
                self.work["merged_port_margin_ue"] = max(self.work["merged_port_margin_ue"], margin)
                self.work["merged_port_cpu_ns"] += process_time_ns()-tick
                return scores, extrema, None
        self.work["merged_port_fallbacks"] += 1
        self.work["merged_port_cpu_ns"] += process_time_ns()-tick
        scores, extrema = self.replay._summarize_ports(self.replay._ports_from_spectrum(layout, spectrum))
        return scores, extrema, None


def _close_light_two(ledger, *, fast=False, direct=False, packed=False, sieve=False, refined=False, probe=False,
                     hull=False, complement=False, vertex_complement=False, blocked_pulse=False, batch_sieve=False,
                     batch_first=False, warm_batch=False, fused_batch=False, shared_port=False, focus_witness=False,
                     replay_cuts=False, spectrum_probe=False, port_complement=False, chip_batch=False, unified_port=False,
                     short_upper=False, boundary_probe=False, boundary_cuts=False, convex_replay=False,
                     coarse_batch=False, coarse_residual=False, competing_grid=False, sampled_upper=False,
                     basis_replay=False, deferred_transfer=False, symmetry_first=False,
                     tile_sieve=False, boundary_first=False, fused_period=False, startup_batch=False,
                     spectral_vertex=False, factored_vertex=False, merged_port=False, frontier_bounds=False,
                     endpoint_update=False, seam_sweep=False, adverse_frontier=False, adverse_transfer=False,
                     retain_hull=False):
    clock, before = process_time_ns(), len(ledger.history)
    boundary_probe = boundary_probe or boundary_cuts
    coarse_batch = coarse_batch or coarse_residual
    spectral_vertex = spectral_vertex or factored_vertex
    adverse_frontier = adverse_frontier or adverse_transfer
    endpoint_update = endpoint_update or adverse_frontier
    frontier_bounds = frontier_bounds or endpoint_update or seam_sweep
    fused_period = fused_period or startup_batch or spectral_vertex or merged_port or frontier_bounds
    unified_port = (unified_port or short_upper or boundary_probe or convex_replay or coarse_batch or competing_grid
                    or sampled_upper or basis_replay or deferred_transfer or symmetry_first or tile_sieve
                    or boundary_first or fused_period)
    port_complement = port_complement or chip_batch or unified_port
    focus_witness = focus_witness or replay_cuts or spectrum_probe or port_complement
    shared_port = shared_port or focus_witness
    fused_batch = fused_batch or shared_port
    warm_batch = warm_batch or fused_batch
    batch_first = batch_first or warm_batch
    batch_sieve = batch_sieve or batch_first
    blocked_pulse = blocked_pulse or batch_sieve
    vertex_complement = (vertex_complement or blocked_pulse) and not batch_first
    complement = (complement or vertex_complement) and not batch_first
    hull = (hull or complement) and not batch_first
    refined = refined or probe or hull or batch_first
    sieve = sieve or refined
    packed = packed or sieve
    fast = fast or direct or packed
    fast_work = None
    probe_replay = None
    hull_replay = None
    original_selective = ledger.selective_replay
    complement_layouts = None
    warm_enabled = (warm_batch and before == 5 and ledger.history[-1].get("switches") == 2
                    and isfinite(ledger.history[-1].get("strain_ue", inf)))
    if fast:
        fast_work = Counter(projected_attempts=0, direct_rows=0, anchor_rows=0)
        replay_ns, witness_ns, bound_ns = ledger.replay_cpu, ledger.witness_cpu, ledger.lower_bound_cpu
        model = ledger.banks[ledger.layouts[0]].model
        if packed:
            prepare = process_time_ns()
            lazy = getattr(ledger,"packed_ports",False) and unified_port
            provider, options = _PackedPairRows, ([] if lazy else _PackedPairRows.pack(model.spectrum),)
            fast_work.update(packed_rows=0, packed_prepare_cpu_ns=process_time_ns()-prepare)
            if blocked_pulse:
                prepare = process_time_ns()
                bins = int(model.bins)
                size = max(1, isqrt(2*bins))
                provider = _UnifiedPortPulseRows if unified_port else _SharedPortPulseRows if shared_port else _BlockedPulseRows
                if fused_period:
                    provider = _FusedPeriodPulseRows
                elif boundary_first:
                    provider = _BoundaryFirstPulseRows
                options = (*options, _TwoSwitchPulseRows.pulse_geometry(ledger.oracle), size)
                fields = ("period_attempts", "periods", "guard_spectral", "guard_integral", "guard_nonfinite",
                          "compile_cpu_ns", "row_attempts", "rows", "fallback_rows", "source_fallbacks",
                          "evaluate_cpu_ns", "max_error_ue")
                fast_work.update({"blocked_pulse_"+field: 0 for field in fields})
                fast_work.update(blocked_pulse_block_size=size, blocked_pulse_bins=bins,
                                 blocked_pulse_setup_cpu_ns=process_time_ns()-prepare)
        elif direct:
            fast_work.update(pulse_attempts=0, pulse_periods=0, pulse_fallback_attempts=0)
            provider, options = _TwoSwitchPulseRows, (_TwoSwitchPulseRows.pulse_geometry(ledger.oracle),)
        else:
            provider, options = _ProjectedPairRows, ()
        if sieve:
            fields = ("planned_scopes", "planned_samples", "fallbacks", "applied_scopes", "applied_samples",
                      "candidate_ranges", "pruned_candidates", "applied_layouts", "tightened_layouts", "tightened_candidates",
                      "cpu_ns", "projection_cpu_ns", "bound_cpu_ns")
            fast_work.update({"sieve_"+field: 0 for field in fields})
            fast_work.update(sieve_scope_cap=_TWO_SWITCH_SIEVE_SCOPE_CAP, sieve_sample_cap=_TWO_SWITCH_SIEVE_SAMPLE_CAP)
        if refined:
            fields = ("triggers", "planned_scopes", "planned_samples", "planned_candidates", "fallbacks", "applied_scopes",
                      "applied_samples", "candidate_ranges", "tightened_candidates", "pruned_candidates", "cut_candidates", "cpu_ns",
                      "projection_cpu_ns", "bound_cpu_ns")
            fast_work.update({"refine_"+field: 0 for field in fields})
            fast_work.update(refine_column_cap=_TWO_SWITCH_REFINE_COLUMN_CAP, refine_sample_cap=_TWO_SWITCH_SIEVE_SAMPLE_CAP,
                             refine_scopes_per_layout=1)
            fast_work["refine_trigger_replays"] = list(_TWO_SWITCH_REFINE_REPLAYS)
            fast_work["refine_trigger_nfe"] = []
            fast_work["refine_trigger_upper_ue"] = []
        if batch_sieve:
            fields = ("calls", "scopes", "samples", "planned_columns", "planned_blocks", "applied_scopes", "applied_samples",
                      "fallbacks", "columns", "blocks", "tightened_candidates", "pruned_candidates", "cut_candidates", "cpu_ns",
                      "phase_cpu_ns", "projection_cpu_ns", "bound_cpu_ns")
            fast_work.update({"batch_sieve_"+field: 0 for field in fields})
            fast_work.update(batch_sieve_trigger_limit=2, batch_sieve_sample_cap=_TWO_SWITCH_BATCH_SAMPLES,
                             batch_sieve_column_block=_TWO_SWITCH_BATCH_COLUMNS, batch_sieve_replay_spacing=_TWO_SWITCH_BATCH_REPLAYS)
            fast_work["batch_sieve_trigger_nfe"] = []
            fast_work["batch_sieve_trigger_upper_ue"] = []
        if batch_first:
            fields = ("replays", "witness_normal_replays", "witness_improvement_replays", "witness_deferred_replays",
                      "pauses", "resumes", "guard_failures")
            fast_work.update({"batch_first_"+field: 0 for field in fields})
        if warm_batch:
            fast_work["warm_batch_enabled"] = warm_enabled
            fast_work["warm_batch_presieve_skipped"] = warm_enabled
            fast_work["warm_batch_anchor_rows_skipped"] = 2*len(ledger.layouts) if warm_enabled else 0
            fast_work["warm_batch_restores"] = 0
        if fused_batch:
            fast_work["fused_batch_tables"] = 0
        if shared_port:
            fields = ("tables", "compile_cpu_ns", "attempts", "rows", "fallbacks", "cpu_ns", "max_error_ue")
            fast_work.update({"shared_port_"+field: 0 for field in fields})
        if focus_witness:
            fast_work.update(focused_witness_replays=0, focused_witness_global_prunes=0)
        if replay_cuts:
            fields = ("replays", "rows", "pruned", "witness_cpu_ns", "cpu_ns")
            fast_work.update({"replay_cut_"+field: 0 for field in fields})
            fast_work["replay_cut_trigger_nfe"] = None
            fast_work["replay_cut_candidates_left"] = None
            fast_work["replay_cut_skipped_second"] = False
        if spectrum_probe:
            fields = ("calls", "rows", "pruned", "setup_cpu_ns", "cpu_ns")
            fast_work.update({"spectrum_probe_"+field: 0 for field in fields})
        if probe:
            begin = process_time_ns()
            exact = ledger.peak_replay
            probe_replay = exact if isinstance(exact, _FastPeakReplay) else _FastPeakReplay(ledger.oracle)
            elapsed = process_time_ns()-begin
            ledger.lower_bound_cpu += elapsed
            fields = ("calls", "waveforms", "bounded", "tightened", "pruned", "replayed", "fallbacks", "fft_cpu_ns",
                      "bound_cpu_ns")
            fast_work.update({"probe_"+field: 0 for field in fields})
            fast_work.update(probe_limit=_TWO_SWITCH_PROBE_LIMIT, probe_scopes_per_candidate=1,
                             probe_cpu_ns=elapsed, probe_prefill_cpu_ns=elapsed)
        if complement and not vertex_complement:
            begin = process_time_ns()
            complement_layouts = _two_switch_complement_proof(ledger.oracle, ledger.layouts, ledger.n)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work.update(complement_setup_cpu_ns=elapsed, complement_error_cap_ue=_TWO_SWITCH_COMPLEMENT_ERROR_CAP_UE)
        if port_complement:
            begin = process_time_ns()
            complement_layouts = _two_switch_complement_proof(ledger.oracle, ledger.layouts, ledger.n,
                                                             port_only=True, vectorized=unified_port,
                                                             screen_reject=coarse_residual or startup_batch or endpoint_update or seam_sweep or getattr(ledger,"carry_rows",False),
                                                             rectangular_residual=startup_batch or endpoint_update or seam_sweep)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work.update(port_complement_cpu_ns=elapsed)
        if chip_batch:
            fast_work["chip_batch_majority_scopes"] = 0
        if unified_port:
            fast_work.update(unified_port_projections=0, unified_port_table_calls=0, unified_port_table_cpu_ns=0)
        if short_upper:
            fast_work.update(short_upper_trials=0, short_upper_improvements=0, short_upper_cpu_ns=0)
        if boundary_probe:
            fast_work.update(boundary_probe_calls=0, boundary_probe_pruned=0, boundary_probe_cpu_ns=0)
            fast_work["boundary_probe_indices"] = []
        if boundary_cuts:
            fast_work.update(boundary_cut_rows=0, boundary_cut_pruned=0)
        if convex_replay:
            fast_work.update(convex_replay_calls=0, convex_replay_reduced=0, convex_replay_full=0,
                             convex_replay_unlearned=0, convex_replay_reduce_cpu_ns=0, convex_replay_setup_cpu_ns=0)
            fast_work["convex_replay_vertices"] = []
        if coarse_batch:
            fast_work.update(coarse_batch_rows=_TWO_SWITCH_COARSE_ROWS, coarse_batch_scopes=0, coarse_batch_columns=0,
                             coarse_batch_screened=0, coarse_batch_full_pairs=0, coarse_batch_saved_pairs=0)
        if competing_grid:
            fast_work.update(competing_grid_calls=0, competing_grid_scopes=0, competing_grid_samples=0,
                             competing_grid_columns=0, competing_grid_pruned=0, competing_grid_cpu_ns=0)
            fast_work["competing_grid_trigger_nfe"] = fast_work["competing_grid_trigger_upper_ue"] = None
        if sampled_upper:
            fast_work.update(sampled_upper_nominations=0, sampled_upper_replays=0, sampled_upper_improvements=0)
            fast_work["sampled_upper_before_ue"] = fast_work["sampled_upper_after_ue"] = None
        if basis_replay:
            fast_work.update(basis_replay_calls=0, basis_replay_rank=5, basis_replay_transforms=0, basis_replay_full=0,
                             basis_replay_used=0, basis_replay_max_margin_ue=0., basis_replay_cpu_ns=0,
                             basis_replay_setup_cpu_ns=0)
        if deferred_transfer:
            fast_work.update(deferred_transfer_queued=0, deferred_transfer_flushed=0,
                             deferred_transfer_materialized=0, deferred_transfer_discarded=0)
        if symmetry_first:
            fast_work.update(symmetry_first_replays=0, symmetry_first_reordered=0, symmetry_first_refreshes=0)
            fast_work["symmetry_first_layout"] = None
            fast_work["symmetry_first_start_ue"] = fast_work["symmetry_first_best_ue"] = None
        if tile_sieve:
            fast_work.update(tile_sieve_width=_TWO_SWITCH_TILE_WIDTH, tile_sieve_calls=0, tile_sieve_scanned_groups=0,
                             tile_sieve_screened_columns=0, tile_sieve_saved_pairs=0, tile_sieve_cpu_ns=0)
        if boundary_first or fused_period:
            fast_work.update(boundary_first_scalar_corners=0, boundary_first_promoted_corners=0,
                             boundary_first_scalar_rows=0)
        if fused_period:
            fast_work.update(fused_period_mass_tables=0, fused_period_mass_hits=0, fused_period_transforms=0)
        if startup_batch:
            fast_work["startup_batch_anchor_cpu_ns"] = ledger.batch_anchor_cpu_ns
        if spectral_vertex:
            fast_work.update(spectral_vertex_calls=0, spectral_vertex_attempts=0, spectral_vertex_reduced=0,
                             spectral_vertex_fallbacks=0, spectral_vertex_layouts=0, spectral_vertex_margin_ue=0.,
                             spectral_vertex_cpu_ns=0, spectral_vertex_projection_cpu_ns=0, spectral_vertex_setup_cpu_ns=0,
                             spectral_vertex_factored_layouts=0)
        if merged_port:
            fast_work.update(merged_port_calls=0, merged_port_attempts=0, merged_port_reduced=0,
                             merged_port_score_only=0, merged_port_fallbacks=0, merged_port_layouts=0,
                             merged_port_margin_ue=0., merged_port_mapping_residual=0.,
                             merged_port_cpu_ns=0, merged_port_prepare_cpu_ns=0, merged_port_setup_cpu_ns=0)
            fast_work["merged_port_indices"] = []
        if frontier_bounds:
            fast_work.update(frontier_dense_visits=0, frontier_sparse_visits=0, frontier_sparse_calls=0,
                             frontier_compactions=0, frontier_before_witness_prunes=0)
        if endpoint_update:
            fast_work.update(endpoint_update_calls=0, endpoint_update_values=0)
        if seam_sweep:
            fast_work.update(seam_sweep_columns=0, seam_sweep_dense_columns=0, seam_sweep_replays=0,
                             seam_sweep_score_only=0, seam_sweep_witness_only=0)
        if adverse_frontier:
            fast_work["adverse_attempts_by_layout"] = {}
            fast_work.update(adverse_trial_rows=0, adverse_source_rejects=0, adverse_tested_pairs=0,
                             adverse_applied_rows=0, adverse_prunes=0, adverse_cpu_ns=0)
        if adverse_transfer:
            fast_work.update(adverse_transfer_calls=0, adverse_transfer_rows=0, adverse_transfer_prunes=0,
                             adverse_transfer_cpu_ns=0, adverse_transfer_pairs=0)
        spectrum_mass = (ledger.channel_mass if getattr(ledger,"channel_grid",False)
                         else np.abs(model.spectrum).sum(axis=0).reshape(-1, 2))
        angular = model.angular

        @lru_cache(maxsize=128)
        def phase(sample):
            return np.exp(sample*angular)
    previous_transfers = ledger.deferred_transfers
    previous_sweep = ledger.seam_sweep_work
    try:
        if hull:
            begin = process_time_ns()
            original_selective = ledger.selective_replay
            exact = ledger.peak_replay
            if not isinstance(exact, _FastPeakReplay):
                exact = _FastPeakReplay(ledger.oracle)
            hull_replay = _TwoSwitchHullReplay(exact, count_layouts=True) if complement else _TwoSwitchHullReplay(exact)
            ledger.selective_replay = hull_replay
            learned = sum(bank.active_rows for bank in ledger.banks.values())
            transferred = sum(bank.transferred_rows for bank in ledger.banks.values())
            setup = process_time_ns()-begin
            ledger.preparation_cpu += setup
        elif merged_port and isinstance(ledger.peak_replay, _FastPeakReplay):
            begin = process_time_ns()
            ledger.selective_replay = _MergedPortReplay(ledger.peak_replay, fast_work)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work["merged_port_setup_cpu_ns"] = elapsed
        elif spectral_vertex and isinstance(ledger.peak_replay, _FastPeakReplay):
            begin = process_time_ns()
            ledger.selective_replay = _SpectralVertexReplay(ledger.peak_replay, fast_work, factor_vertices=factored_vertex)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work["spectral_vertex_setup_cpu_ns"] = elapsed
        elif convex_replay and isinstance(ledger.peak_replay, _FastPeakReplay):
            begin = process_time_ns()
            ledger.selective_replay = _TwoSwitchConvexReplay(ledger.peak_replay, fast_work)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work["convex_replay_setup_cpu_ns"] = elapsed
        elif basis_replay and isinstance(ledger.peak_replay, _FastPeakReplay):
            begin = process_time_ns()
            ledger.selective_replay = _BoundaryBasisReplay(ledger.peak_replay, fast_work)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work["basis_replay_setup_cpu_ns"] = elapsed
        if vertex_complement:
            begin = process_time_ns()
            complement_layouts = _two_switch_complement_proof(ledger.oracle, ledger.layouts, ledger.n, hull=hull_replay)
            elapsed = process_time_ns()-begin
            ledger.preparation_cpu += elapsed
            fast_work.update(complement_setup_cpu_ns=elapsed, complement_error_cap_ue=_TWO_SWITCH_COMPLEMENT_ERROR_CAP_UE)
        if fast:
            witness_clock = process_time_ns()
            for layout, bank in ledger.banks.items():
                bank.two_switch_rows = provider(bank.model, phase, spectrum_mass, fast_work, *options)
                if not warm_enabled:
                    _learn_two_switch_anchor(ledger, layout, bank, fast_work, hull_replay)
            ledger.witness_cpu += process_time_ns()-witness_clock
        if deferred_transfer:
            ledger.deferred_transfers = {layout: [] for layout in ledger.layouts}, fast_work
        if seam_sweep and isinstance(ledger.peak_replay, _FastPeakReplay) and ledger.active_pairs is None:
            ledger.seam_sweep_work = fast_work
        scopes = _restricted_scopes(ledger, exact_two=True, fast_two=fast, direct_two=direct or packed,
                                    sieve_work=fast_work if sieve else None, refine_work=fast_work if refined else None,
                                    probe_replay=probe_replay, complement_layouts=complement_layouts,
                                    batch_sieve_work=fast_work if batch_sieve else None, batch_first=batch_first,
                                    warm_batch=warm_enabled)
    finally:
        ledger.seam_sweep_work = previous_sweep
        if deferred_transfer and ledger.deferred_transfers is not previous_transfers:
            queues, _ = ledger.deferred_transfers
            fast_work["deferred_transfer_discarded"] = sum(len(rows) for rows in queues.values())
            ledger.deferred_transfers = previous_transfers
        if hull_replay is not None or convex_replay or basis_replay or spectral_vertex or merged_port:
            ledger.selective_replay = original_selective
        if fast:
            for bank in ledger.banks.values():
                if getattr(ledger,"carry_rows",False) and unified_port:
                    bank.opening_rows = bank.two_switch_rows
                bank.two_switch_rows = None
    if fast:
        phases = phase.cache_info()
        phase.cache_clear()
        fast_work.update(phase_hits=phases.hits, phase_misses=phases.misses,
                         replay_cpu_ns=ledger.replay_cpu-replay_ns, witness_cpu_ns=ledger.witness_cpu-witness_ns,
                         bound_cpu_ns=ledger.lower_bound_cpu-bound_ns, anchor_cpu_ns=ledger.anchor_cpu_ns)
    if blocked_pulse:
        fast_work["blocked_pulse_effective_rows"] = fast_work["blocked_pulse_rows"]-fast_work["blocked_pulse_source_fallbacks"]
    if hull_replay is not None:
        if retain_hull:
            ledger.orbit_hull = hull_replay
        work = hull_replay.work
        fast_work.update(hull_calls=work["calls"], hull_reduced=work["partial_replays"], hull_fallbacks=work["full_replays"],
                         hull_setup_cpu_ns=setup, hull_retained_boundaries=len(hull_replay.vertices),
                         hull_max_mapping_residual=float(hull_replay.residuals.max(initial=0.)),
                         hull_learned_rows=sum(bank.active_rows for bank in ledger.banks.values())-learned,
                         hull_transferred_rows=sum(bank.transferred_rows for bank in ledger.banks.values())-transferred)
        fast_work["hull_retained_indices"] = hull_replay.vertices.tolist()
        for key in ("full_required", "fallback_bound", "fallback_order", "fallback_position", "fallback_incumbent",
                    "restored_boundaries", "full_boundaries", "ports_cpu_ns", "partial_cpu_ns", "full_cpu_ns"):
            fast_work["hull_"+key] = work[key]
    if complement or port_complement:
        for row in scopes:
            layout = row["layout"]
            reduced = 0 if port_complement else hull_replay.reduced_by_layout[layout]
            replays = row["replayed_in_domain"]
            complement_layouts[layout].update(domain_lower_ue=row["lower_ue"], replays=replays, reduced_replays=reduced,
                                               full_replays=replays-reduced,
                                               representative_lower_ue=row.get("representative_lower_ue", row["lower_ue"]),
                                               representative_upper_ue=row.get("representative_upper_ue", row["upper_ue"]),
                                               representative_candidate=row.get("representative_candidate", row["candidate"]))
        if port_complement:
            fast_work["port_complement_layouts"] = complement_layouts
        else:
            fast_work["complement_layouts"] = complement_layouts
            fast_work["complement_guard_boundaries"] = complement_layouts[ledger.layouts[0]]["complement_guard_boundaries"]
    extraction = process_time_ns()
    zero_layout, zero = min(ledger.elites[0].items(), key=lambda row: (row[1][0], row[0], row[1][1]))
    measured = [row for row in scopes if row["upper_ue"] is not None]
    winner = min(measured, key=lambda row: (row["upper_ue"], row["layout"]), default=None)
    lower = min(row["lower_ue"] for row in scopes)
    upper = winner["upper_ue"] if winner is not None else None
    layers = [
        {"switches": 0, "denominator": 2*len(ledger.layouts), "replayed": ledger.by_layer[0],
         "lower_ue": zero[0], "upper_ue": zero[0], "candidate": _candidate(zero_layout, zero[1], ledger.n),
         "closed": True},
        {"switches": 2, "denominator": sum(row["denominator"] for row in scopes),
         "replayed": sum(row["replayed_in_domain"] for row in scopes), "lower_ue": lower, "upper_ue": upper,
         "candidate": winner["candidate"] if winner is not None else None,
         "closed": upper is not None and upper-lower <= _TOLERANCE_UE},
    ]
    elapsed = process_time_ns()-clock
    pulse_setup = 0
    if isinstance(original_selective, _ShortPulseReplay):
        fast_work.update(original_selective.work)
        pulse_setup = original_selective.work["short_pulse_setup_cpu_ns"]
    return {"layers": layers, "cpu_ns": elapsed+(ledger.anchor_cpu_ns+pulse_setup if fast else 0),
            "extraction_cpu_ns": elapsed-(extraction-clock),
            "nfe_before": before, "nfe_after": len(ledger.history)} | ({"fast_work": dict(fast_work)} if fast else {})


def _packed_cyclic_vectors(masks, n, *, scratch=None):
    """Unpack the binary columns directly into one BLAS-ready allocation."""
    bits = np.unpackbits(masks.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1)[:, -n:]
    out = np.empty((len(bits), 3*n+1)) if scratch is None else scratch[:len(bits)]
    out[:, 0] = 1.
    out[:, 1:n+1] = bits
    prev = np.roll(bits, 1, axis=1)
    out[:, n+1:2*n+1] = bits > prev
    out[:, 2*n+1:] = bits < prev
    return out.T


def _cyclic_affine_paths(rows, n, cap):
    """Batch integer ring pricing. Return (cost, high-bit-first mask) for both starts and every even k."""
    if not (2<=cap<=n<=64 and cap%2==0 and rows.dtype==np.int64 and rows.shape[1]==3*n+1):
        raise ValueError("Expected integral short-ring affine rows and an even cap")
    if not (np.all(rows>-(1<<50)) and np.all(rows<(1<<50))):
        raise OverflowError("Cyclic pricing coefficient outside int64 accumulation range")
    # With two chips the start and transition parity uniquely identify the current chip.
    current = ((np.arange(cap+1)[None,:]^np.arange(2)[:,None])&1).astype(bool)[:,:,None]
    cost = np.full((2,cap+1,len(rows)),1<<60,dtype=np.int64)
    paths = np.zeros_like(cost,dtype=np.uint64)
    cost[:,0] = rows[:,0]
    cost[1,0] += rows[:,1]
    paths[1,0] = 1
    for i in range(1,n):
        cross = cost[:,:-1]+np.where(current[:,1:],rows[:,1+n+i],rows[:,1+2*n+i])
        take = (cross < cost[:,1:]) | ((cross == cost[:,1:]) & (paths[:,:-1] < paths[:,1:]))
        cost[:,1:] = np.where(take,cross,cost[:,1:])
        paths[:,1:] = np.where(take,paths[:,:-1],paths[:,1:])
        cost += np.where(current,rows[:,1+i],0)
        paths <<= 1
        paths |= current
    best,masks = cost[:,::2].copy(),paths[:,::2].copy()
    # A path with an odd number of transitions must also pay for the closing edge.
    closed = cost[:,1::2]+np.where(current[:,:1],rows[:,1+n],rows[:,1+2*n])
    take = (closed<best[:,1:]) | ((closed==best[:,1:]) & (paths[:,1::2]<masks[:,1:]))
    best[:,1:] = np.where(take,closed,best[:,1:])
    masks[:,1:] = np.where(take,paths[:,1::2],masks[:,1:])
    return best,masks


def _envelope_paths(rows,n,cap,origin,width=8):
    """Bounded-width DP over a cyclic binary string. Unassigned tasks keep the start chip."""
    # The entry V[first,t] excludes the temporary return edge into the
    # unassigned suffix. The parity of t determines the current chip.
    first = np.arange(2)[:,None,None,None]
    odd = (np.arange(cap+1)[None,:,None,None]&1).astype(bool)
    chip = first ^ odd
    values = np.full((2,cap+1,width,len(rows)),np.inf)
    values[0,0,0] = rows[:,0]
    values[1,0,0] = rows[:,0]+rows[:,1:n+1].sum(axis=1)
    paths = np.zeros((2,cap+1,width),dtype=np.uint64)
    paths[1,0,0] = np.uint64((1<<n)-1)
    base = (np.arange(2*(cap+1))*2*width).reshape(2,cap+1,1)
    for t in range(1,n):
        i = (origin+t)%n
        j = (i+1)%n
        # Two predecessors. The first keeps the chip and the second pays
        # the directional boundary coefficient at the newly assigned task.
        changed = np.full_like(values,np.inf)
        changed[:,1:] = values[:,:-1]+np.where(chip[:,1:],rows[:,1+n+i],rows[:,1+2*n+i])
        candidates = np.concatenate((values,changed),axis=2)
        candidates += (chip-first)*rows[:,1+i]
        seam = np.where(odd,np.where(first,rows[:,1+n+j],rows[:,1+2*n+j]),0.)
        score = np.abs(candidates+seam).max(axis=3)
        selected = base+np.argsort(score,axis=2,kind="stable")[:,:,:width]
        values = candidates.reshape(-1,len(rows))[selected]
        crossed = np.roll(paths,1,axis=1)
        paths = np.concatenate((paths,crossed),axis=2).ravel()[selected]
        paths ^= odd[...,0].astype(np.uint64)*np.uint64(1<<(n-1-i))
    # At termination j is the true cyclic seam. Reconstruct features from
    # the emitted masks to check each surviving envelope and terminal count.
    live = np.isfinite(values[...,0])
    masks = paths[live]
    predicted = np.abs(values+seam).max(axis=3)[live]
    columns = _packed_cyclic_vectors(masks,n)
    actual = np.abs(rows @ columns).max(axis=0)
    counts = columns[n+1:].sum(axis=0).astype(np.intp)
    expected = np.broadcast_to(2*((np.arange(cap+1)+1)//2)[None,:,None],live.shape)[live]
    if not np.array_equal(counts,expected) or not np.allclose(predicted,actual,rtol=1e-11,atol=1e-9):
        raise ArithmeticError("Cyclic terminal switch count or affine envelope mismatch")
    return masks,counts,actual


def _response_paths(rows, features, n, cap, work, verify):
    """Generate exact-layer minimizers of successive affine mixtures."""
    # Use the best observed anchor under each cap as the initial response.
    activity = (rows @ features).T
    source = np.abs(activity).argmax(axis=1)
    signed = rows[source]*np.where(activity[np.arange(len(source)),source,None]<0,-1.,1.)
    # The pair of starting chips and the terminal switch layer each keep
    # their own mixture. The next plane is selected by that path's worst row.
    repeats = 2*(cap//2-1)
    batch = np.repeat(signed,repeats,axis=0)
    first = np.tile(np.repeat([0,1],cap//2-1),len(source))
    layer = np.tile(np.arange(2,cap//2+1),2*len(source))
    archive = []
    for j in range(12):
        quantized = np.rint(batch*1.e8).astype(np.int64)
        values, paths = _cyclic_affine_paths(quantized,n,cap)
        if j==0 and verify:
            _check_affine_prices(quantized[0],n,cap,values,paths,work)
        masks = paths[first,layer,np.arange(len(layer))]
        archive.append(masks.reshape(len(source),2,-1).transpose(1,2,0))
        work["dp_rows"] += len(batch)
        work["dp_paths"] += len(batch)*(cap-2)
        work["dp_responses"] += len(masks)
        if j<11:
            amplitude = rows @ _packed_cyclic_vectors(masks,n)
            worst = np.abs(amplitude).argmax(axis=0)
            plane = rows[worst]*np.where(amplitude[worst,np.arange(len(worst)),None]<0,-1.,1.)
            batch += (plane-batch)*(2./(j+3))
    return np.concatenate(archive,axis=2)


def _check_affine_prices(row,n,cap,values,paths,work):
    from cyclelab.opt.implicit import price_switch_layers
    for (first,k),expected in price_switch_layers(row,n,cap).items():
        if expected!=(int(values[first,k//2,0]),int(paths[first,k//2,0])):
            raise ArithmeticError("Batched affine pricing disagrees with integer ring DP")
        work["dp_checks"] += 1


def _affine_layer_start(ledger,work,seed,*,rank,refine,expand):
    """Price a family of proximal witness objectives. Only measured schedules can enter the front."""
    n,cap = ledger.n,ledger.cap
    rng = Random(seed)
    begin = len(ledger.history)
    start = process_time_ns()
    levels = ledger.levels[2:]
    for place in ledger.layouts:
        if not ledger.banks[place].rows:
            _,mask,scores,extrema = ledger.elites[0][place]
            ledger.learn(place,_design(place,mask,n),scores,extrema)
    for cycle in range(6):
        if not ledger.can_replay():
            break
        before = len(ledger.history)
        for place in ledger.layouts:
            if not ledger.can_replay():
                break
            clock = process_time_ns()
            # At each measured anchor orient each peak-trough pair towards its active sign.
            rows = np.asarray(tuple(ledger.banks[place].rows.values()))
            centers = [entry[1] for k in ledger.levels if (entry:=ledger.elites[k].get(place)) is not None]
            features = _packed_cyclic_vectors(np.asarray(centers,dtype=np.uint64),n)
            signal = (rows @ features).T
            top = np.argsort(-np.abs(signal),axis=1,kind="stable")[:,:8]
            active = rows[top]*np.where(np.take_along_axis(signal,top,axis=1)<0,-1.,1.)[:,:,None]
            slopes = np.stack([active[:,:count].mean(axis=1) for count in (1,2,4,8)],axis=1)
            # Hamming distance is affine in the mask bits. Vary its weight by
            # the observed bit sensitivities, with one unrestricted objective.
            move = 1.-2.*features[1:n+1].T
            rates = np.abs(slopes[:,:,1:n+1])
            penalties = np.stack([np.zeros(rates.shape[:2]),*np.quantile(rates,(.5,.9,.99),axis=2)],axis=2)
            linear = np.repeat(slopes[:,:,None,:],4,axis=2)
            linear[:,:,:,1:n+1] += penalties[:,:,:,None]*move[:,None,None,:]
            # These nearest-integer costs rank proposals only. No rounded
            # value is used as a certified lower bound or scientific score.
            prices = np.rint(linear.reshape(-1,3*n+1)*1.e8).astype(np.int64)
            costs,paths = _cyclic_affine_paths(prices,n,cap)
            if cycle==0:
                _check_affine_prices(prices[0],n,cap,costs,paths,work)
            work["dp_rows"] += len(prices)
            work["dp_paths"] += paths[:,2:].size
            work["dp_cpu_ns"] += process_time_ns()-clock
            for k in levels:
                if not ledger.can_replay():
                    break
                pool = np.unique(paths[:,k//2].ravel())
                pool = np.asarray([mask for mask in pool if int(mask) not in ledger.observed[place]],dtype=np.uint64)
                if not len(pool):
                    continue
                work["dp_unseen"] += len(pool)
                if rank:
                    lower = np.abs(rows @ _packed_cyclic_vectors(pool,n)).max(axis=0)
                    order = np.argsort(lower,kind="stable")
                    work["cuts"] += len(rows)
                else:
                    order = rng.sample(range(len(pool)),len(pool))
                for index in order[:8]:
                    if not ledger.can_replay():
                        break
                    mask = int(pool[index])
                    if _switch_count(mask,n)!=k:
                        raise ArithmeticError("DP candidate lost the priced cyclic switch count")
                    prior = ledger.hv
                    ledger.measure(place,mask,"warm")
                    work["warm"] += 1
                    work["dp_scored"] += 1
                    work["dp_updates"] += int(ledger.hv>prior)
                    work["dp_k"+str(k)] += 1
        if refine and cycle%2==1:
            # Each represented layer gets one short, at-most-k interval
            # neighbourhood per layout. No initial heap or adaptive restart.
            for k in levels:
                for place,state in tuple(ledger.elites[k].items()):
                    if ledger.can_replay():
                        expand(place,state[1],k,16,exact=False)
        if len(ledger.history)==before:
            break
    work["dp_total_ns"] = process_time_ns()-start
    work["opening"] = len(ledger.history)-begin
    work["prefixes"] = sum(work["dp_k"+str(k)]>0 for k in levels)


def _cyclic_differences(diff, n):
    """Partition an XOR into disjoint runs, joining the wraparound run."""
    if not diff:
        return
    full = (1 << n)-1
    if diff == full:
        yield diff
        return
    while diff:
        low = diff & -diff
        run = diff & ~(diff+low)
        diff ^= run
        if low == 1 and diff >> (n-1):
            high = full ^ ((1 << (full ^ diff).bit_length())-1)
            run |= high
            diff ^= high
        yield run


def _short_exchanges(ledger,place,layers,donors,pools,work):
    """Borrow two separated short fragments from measured nonconstant donors."""
    n = ledger.n
    full = ledger.full
    for k in (0,2):
        if not layers[k] or k+4 not in pools:
            continue
        _,base = min(layers[k])
        # A contiguous subinterval is transferable iff every one of its
        # sites differs from the base in at least one *single* donor.
        diff = [m ^ base for m in donors if m not in (0,full,base,base ^ full)]
        fragments = []
        for width in range(1,2 if k==0 else 5):
            bits = (1 << width)-1
            for first in range(n):
                raw = bits << first
                span = (raw & full) | (raw >> n)
                if any(d & span == span for d in diff):
                    fragments.append(span)
        target = pools[k+4]
        before = len(target)
        for left,right in combinations(fragments,2):
            if left & right:
                continue
            child = base ^ (left | right)
            # The full +4 increment also rules out touching intervals.
            if _switch_count(child,n)==k+4 and child not in ledger.observed[place]:
                target.add(child)
        work["short_k"+str(k+4)] += len(target)-before


def _local_splits(ledger,place,pool,band,stats=None):
    """Reprice two separated fragments in the footprint of a measured extra run."""
    if not pool or not all(ledger.elites[k] for k in (2,4)):
        if stats is not None:
            stats["split_missing"] += 1
        return set()
    winners = [min(ledger.elites[k],key=lambda p:ledger.elites[k][p][0]) for k in (2,4)]
    if winners!=[place,place]:
        if stats is not None:
            stats["split_layout"] += 1
        return set()
    base,other = (ledger.elites[k][place][1] for k in (2,4))
    diff = base ^ other
    if _switch_count(diff,ledger.n)!=2:
        if stats is not None:
            stats["split_segments"] += 1
        return set()
    if diff.bit_count()>ledger.n//2:
        diff ^= ledger.full
    width = diff.bit_count()
    if stats is not None:
        stats["split_width"] += width
        stats["split_eligible"] += len(pool)
    zone = diff
    for _ in range(width):
        zone |= ((zone << 1) & ledger.full) | (zone >> (ledger.n-1)) | (zone >> 1) | ((zone & 1) << (ledger.n-1))
    result = set()
    for child in pool:
        moved = child ^ base
        if moved & ~zone or _switch_count(moved,ledger.n)!=4:
            continue
        if stats is not None:
            stats["split_in_zone"] += 1
        if band and abs(moved.bit_count()-width)>1:
            continue
        result.add(child)
    return result


def _adjacent_splits(ledger,place,pools,work):
    """Reprice fragments near the shorter cyclic difference of adjacent elites."""
    result = {}
    for k in ledger.levels[1:7]:
        if k+4 not in pools or not pools[k+4]:
            continue
        a,b = (ledger.elites[j].get(place) for j in (k,k+2))
        if a is None or b is None:
            continue
        base = a[1]
        diff = base ^ b[1]
        if diff.bit_count()>ledger.n//2:
            diff ^= ledger.full
        width = diff.bit_count()
        if not width:
            continue
        work["adjacent_pairs"] += 1
        # Every connected run of the minimum Hamming difference contributes
        # to one footprint. Keep one common 512-evaluation cap per layout.
        zone = diff
        for _ in range(width):
            zone |= ((zone << 1) & ledger.full) | (zone >> (ledger.n-1)) | (zone >> 1) | ((zone & 1) << (ledger.n-1))
        candidates = set()
        for child in pools[k+4]:
            moved = child ^ base
            if not (moved & ~zone) and abs(moved.bit_count()-width)<=1 and _switch_count(moved,ledger.n)==4:
                candidates.add(child)
        if candidates:
            result[k+4] = candidates
    return result


def _joint_intervals(ledger, work, rng, *, rank, subsets, fragments=False, low=False, split=None):
    """Recombine measured parents on their own layout, then replay fresh children."""
    started = process_time_ns()
    n = ledger.n
    for place, seen in ledger.observed.items():
        if not ledger.can_replay():
            break
        # Freeze this generation before the first replay. No reference front
        # or result from another run participates in parent selection.
        layers = {k:[] for k in ledger.levels}
        for mask, value in seen.items():
            layers[_switch_count(mask,n)].append((value,mask))
        if ledger.reuse_waves=="lazy":
            for states in layers.values():
                ledger._resolve_priority(place,states,donors=True)
        donors = [mask for states in layers.values() for _,mask in sorted(states)[:4]]
        bases = [min(states)[1] for states in layers.values() if states]
        pools = {k:set() for k in ledger.levels[2:]}
        if fragments:
            _short_exchanges(ledger,place,layers,donors,pools,work)
        for base in (() if low else bases):
            blocks = Counter()
            for donor in donors:
                runs = tuple(_cyclic_differences(base ^ donor,n))
                blocks.update(runs)
                if subsets:
                    # Generate several children by exchanging three
                    # or four complete runs, anchored at the measured base.
                    for length in (3,4):
                        for chosen in combinations(runs[:8],length):
                            child = base ^ sum(chosen)
                            k = _switch_count(child,n)
                            if k in pools and child not in seen:
                                pools[k].add(child)
            for a,b in combinations([m for m,_ in blocks.most_common(48)],2):
                if a & b or _switch_count(a | b,n)!=4:
                    continue
                child = base ^ (a | b)
                k = _switch_count(child,n)
                if k in pools and child not in seen:
                    pools[k].add(child)
        work["mix_parents"] += len(donors)
        work["mix_unique"] += sum(map(len,pools.values()))
        policy = getattr(ledger,"split_policy",None)
        if policy=="removed":
            extras = {}
        elif split and policy=="adjacent":
            extras = _adjacent_splits(ledger,place,pools,work)
            quota_left = 512
        else:
            extra = _local_splits(ledger,place,pools.get(6),split=="mix-band",work if policy else None) if split else set()
            extras = {6:extra} if extra else {}
        batches = [(k,pool,False) for k,pool in pools.items()]
        batches.extend((k,group,True) for k,group in extras.items())
        for k,pool,reprice in batches:
            if reprice:
                work["split_pool"] += len(pool)
                pool = pool.difference(seen)
                work["split_unseen"] += len(pool)
                # Give the local pool a separate pass only if it exceeds
                # one entire ordinary six-switch batch. The parent pool and
                # its original first-pass exposure are never filtered here.
                if policy=="off" or policy in ("overflow","adjacent") and len(pool)<=128:
                    work["split_saved"] += len(pool)
                    continue
            if not pool or not ledger.can_replay():
                continue
            masks = sorted(pool)
            quota = 512 if reprice else 128 if fragments and k<=6 else 32 if k<=14 else 16
            if policy=="adjacent" and reprice:
                quota = min(quota_left,quota)
                if not quota:
                    continue
            scope = None
            if rank:
                entries = np.asarray(masks,dtype=np.uint64)
                if fragments and len(entries)>2048:
                    rows = np.asarray(list(ledger.banks[place].rows.values()))
                    scores = np.concatenate([np.abs(rows @ _packed_cyclic_vectors(entries[i:i+1024],n)).max(axis=0)
                                             for i in range(0,len(entries),1024)])
                    entries = entries[np.argsort(scores,kind="stable")[:2048]]
                    work["mix_screened"] += len(masks)-len(entries)
                if not reprice and k in extras:
                    work["split_retained"] += len(extras[k].intersection(entries.tolist()))
                scope = ledger.install(place,"joint-intervals",entries,_packed_cyclic_vectors(entries,n))
            else:
                rng.shuffle(masks)
            try:
                for i in range(min(len(masks),quota)):
                    if not ledger.can_replay():
                        break
                    entry = scope.next() if rank else (masks[i],None)
                    if entry is None or not ledger.has_cpu():
                        break
                    mask,lower = entry
                    before = ledger.hv
                    ledger.measure(place,mask,"warm",lower)
                    work["warm"] += 1
                    work["mix_scored"] += 1
                    work["mix_k"+str(k)] += 1
                    work["mix_updates"] += int(ledger.hv>before)
                    if reprice:
                        work["split_scored"] += 1
                        work["split_updates"] += int(ledger.hv>before)
                        if policy=="adjacent":
                            quota_left -= 1
                            work["adjacent_scored_k"+str(k)] += 1
                            work["adjacent_updates_k"+str(k)] += int(ledger.hv>before)
            finally:
                if rank:
                    work["cuts"] += scope.rows_applied
                    del ledger.domains[place]
    work["mix_cpu_ns"] += process_time_ns()-started


def _empty_interval_rows(ledger, layout, center, allowed, indices):
    """Return the original eight-row stopping count only for a proven empty queue.

    Reuse the interval enclosure for the same masks, upper value and ordered
    witnesses. A straddled comparison or any survivor takes the dense path.
    """
    pending = allowed.copy()
    upper = inf
    for mask,value in ledger.observed[layout].items():
        index = indices.get(mask ^ center)
        if index is not None and allowed[index]:
            pending[index] = False
            upper = min(upper,value)
    if not isfinite(upper):
        return None
    positions = np.flatnonzero(pending)
    if not len(positions) or upper<=_TOLERANCE_UE:
        return 0
    n = ledger.n
    bounds = _IntervalBounds(positions,center,n,ledger.shifts,{})
    active = np.arange(len(positions))
    rows = np.asarray(list(ledger.banks[layout].rows.values()))
    for first in range(0,len(rows),8):
        group = rows[first:first+8]
        error = bounds.roundoff(group)
        if not isfinite(error) or error>.1*_TOLERANCE_UE:
            return None
        lower = bounds._bounds(group,active)
        lo = np.maximum(0.,np.nextafter(lower-error,-inf))
        hi = np.maximum(0.,np.nextafter(lower+error,inf))
        keep = upper-lo>_TOLERANCE_UE
        if np.any(keep != (upper-hi>_TOLERANCE_UE)):
            return None
        active = active[keep]
        if not len(active):
            return first+len(group)
    return None


def _frontier_beam(ledger, budget, seed, work, without, *, compact=False, sprint=False, ring_first=False, cluster=False,
                   descent=None, first_pass=None):
    """Grow one bidirectional exact-layer queue from the low-switch proof.

    Competing actions are scored against a common bank of affine lower
    bounds. Each action commits only a small replay batch before repricing.
    """
    rng = Random(seed)
    n = ledger.n
    maximum = ledger.cap
    drain = descent if descent in ("spent-one","spent-two","live-short","live-full","drain-first","drain-after") else None
    if drain:
        descent = "mix-band"
    reuse_empty = descent=="mix-reuse"
    cold_empty = descent=="mix-empty"
    buffered = cold_empty or descent=="mix-buffer"
    if reuse_empty or buffered:
        descent = "mix-band"
    dry_scopes = {}
    mix = descent in ("mix-pairs","mix-subsets","mix-short","mix-wide","mix-zone","mix-band")
    short = descent in ("bounded","steady")
    dominance = descent in ("front-bound","layout-bound","price-only")
    thin_queue = descent in ("front-bound","layout-bound","elite-only")
    beam = (descent is None or short or dominance or thin_queue or mix) and without not in ("beam","initial")
    cuts = without not in ("envelope","witness")
    spent, gain = Counter(), Counter()
    finish = min(budget, 2560 if short else 4352)
    cut_limit = 42000
    ledger.budget = finish
    if not cuts and without!="witness":
        # Keep the exact k=2 proof for all arms. Subsequent interval actions
        # sample their legal set without learned affine cuts.
        ledger.ring_warm = False

    # A domain remains live only until expand returns. Refill all columns
    # on the next expansion, without retaining views in the witness banks.
    scratch = np.empty((len(ledger.spans),3*n+1)) if (buffered or ledger.carry_rows or ledger.dense_guard or ledger.split_guard) and cuts and sprint else None
    indices = (dict(zip(ledger.spans.tolist(),range(len(ledger.spans))))
               if cold_empty and scratch is not None and ledger.deadline is None else None)

    def expand(layout, center, k, quota, *, exact=True):
        if not ledger.can_replay():
            return
        if reuse_empty and cuts and not exact:
            # A single interval changes at most two boundary bits. Above
            # that cap the mask sequence is identical. Any replay invalidates
            # the witness order and incumbent, even on the other layout.
            key = layout,center,min(k,_switch_count(center,n)+2)
            cached = dry_scopes.get(key)
            if cached is not None and cached[0]==len(ledger.history):
                work["cuts"] += cached[1]  # preserve the logical stop counter
                work["dry_cached_rows"] += cached[1]
                work["dry_hits"] += 1
                spent[k] += 0
                gain[k] *= .7
                return
        masks = ledger.spans ^ np.uint64(center)
        prev = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(n-1))
        counts = np.bitwise_count(masks ^ prev)
        if indices is not None and not exact:
            clock = process_time_ns()
            charged = _empty_interval_rows(ledger,layout,center,counts<=k,indices)
            work["empty_probe_ns"] += process_time_ns()-clock
            work["empty_probes"] += 1
            if charged is not None:
                work["empty_hits"] += 1
                work["empty_rows"] += charged
                work["cuts"] += charged
                work["bounded"] += 0
                work["warm"] += 0
                work["warm_updates"] += 0
                spent[k] += 0
                gain[k] *= .7
                return
        masks = masks[counts == k] if exact else masks[counts <= k]
        if not len(masks):
            return True
        before, hv = len(ledger.history), ledger.hv
        direction = _switch_count(center, n)
        tag = "rise" if exact and direction < k else "fall" if exact and direction > k else "warm"
        empty = False
        if cuts:
            if scratch is not None:
                started, previous = process_time_ns(),ledger.lower_bound_cpu
            columns = _packed_cyclic_vectors(masks,n,scratch=scratch) if sprint else _policy_vectors(masks,ledger.shifts)
            scope = ledger.install(layout,"exact-switch-cyclic-neighborhood",masks,columns,center,
                                   bulk_masks=scratch is not None)
            if scratch is not None:
                applied = ledger.lower_bound_cpu-previous
                build = process_time_ns()-started-applied
                work["buffer_domains"] += 1
                work["buffer_build_ns"] += build
                work["buffer_bound_ns"] += applied
                if before<500:
                    work["buffer_first_domains"] += 1
                    work["buffer_first_build_ns"] += build
                    work["buffer_first_bound_ns"] += applied
            try:
                if dominance and not exact:
                    # A column is dominated only by a measured point using no
                    # more switches. Preserve exact-k transfers as future donors.
                    ceiling = inf
                    limits = []
                    for layer in ledger.levels[:k//2+1]:
                        for place, state in ledger.elites[layer].items():
                            if descent!="layout-bound" or place==layout:
                                ceiling = min(ceiling,state[0])
                        limits.append(ceiling)
                    threshold = np.asarray(limits)[(counts[counts<=k]//2).astype(np.intp)]
                    pending = int(scope.pending.sum())
                    scope.pending &= scope.lower < threshold
                    work["priced_domains"] += 1
                    work["priced_columns"] += pending
                    work["dominated_columns"] += pending-int(scope.pending.sum())
                while ledger.can_replay() and len(ledger.history)-before < quota:
                    proposal = scope.next()
                    if proposal is None or not ledger.has_cpu():
                        empty = proposal is None
                        break
                    mask, lower = proposal
                    ledger.measure(layout, mask, tag, lower, center=center)
                work["bounded"] += len(ledger.history)-before
                work["cuts"] += scope.rows_applied
                if reuse_empty and not exact and before==len(ledger.history) and not scope.pending.any():
                    dry_scopes[key] = before,scope.rows_applied
                    work["dry_stored"] += 1
            finally:
                del ledger.domains[layout]
        else:
            for j in rng.sample(range(len(masks)), min(len(masks), 4*quota)):
                if not ledger.can_replay() or len(ledger.history)-before >= quota:
                    break
                mask = int(masks[j])
                if mask not in ledger.observed[layout]:
                    ledger.measure(layout, mask, tag, center=center)
        used = len(ledger.history)-before
        work[tag] += used
        work[tag+"_updates"] += int(ledger.hv > hv)
        spent[k] += used
        gain[k] = .7*gain[k]+.3*(ledger.hv-hv)
        return empty

    def promote():
        for k in ledger.levels[2:]:
            if ledger.elites[k]:
                center = min(ledger.elites[k].values(), key=lambda row: row[0])[1]
                for place in ledger.layouts:
                    for mask in (center, center ^ ledger.full):
                        if ledger.can_replay() and mask not in ledger.observed[place]:
                            ledger.measure(place, mask, "mirror")
                            work["mirror"] += 1

    def transfer():
        # Visit each reachable layer from both sides before repricing.
        # Inspect only domains the fixed route actually prices. A replay
        # cap is never evidence of exhaustion, even on the last column.
        observe = 0
        if drain in ("spent-one","spent-two") and not ring_first:
            if cuts:
                observe = 4 if drain=="spent-one" else 6
            else:
                work["exit_unranked"] += 1
        for k in ledger.levels[2:8]:
            parents = sorted(ledger.elites[k-2].items(), key=lambda item: item[1][0])
            if observe and not parents:
                work["no_parent"] += 1
            for layout, (_, center, _, _) in parents:
                if not observe:
                    expand(layout, center, k, 16)
                    continue
                before = len(ledger.history)
                empty = expand(layout, center, k, 16)
                used = len(ledger.history)-before
                work["tested_domains"] += 1
                work["empty_domains"] += int(bool(empty))
                work["capped_domains"] += int(used>=16)
                work["tested_nfe"] += used
                work["tested_k"+str(k)] += used
            if k==observe:
                reason = ("clock" if not ledger.has_cpu() else "budget" if not ledger.can_replay()
                          else "cuts" if work["cuts"]>=cut_limit else "parent" if work["no_parent"]
                          else "quota" if work["capped_domains"] else "served" if work["tested_nfe"]>=16
                          else "layer" if work["tested_domains"]==work["empty_domains"] else "incomplete")
                work["exit_"+reason+"_stop"] += 1
                work["exit_nfe"] = len(ledger.history)
                work["exit_cuts"] = work["cuts"]
                observe = 0
                if reason=="layer" and drained(layer=True):
                    return True
        for k in reversed(ledger.levels[2:7]):
            if k < maximum:
                for layout, (_, center, _, _) in sorted(ledger.elites[k+2].items(), key=lambda item: item[1][0]):
                    expand(layout, center, k, 10)
        promote()

    # Prefix actions admit every feasible lower layer, including a
    # cheaper return path. No exact-k constraint on the champion queue.
    def descend(k, quota, *, inspect=False):
        ledger.budget = min(finish, len(ledger.history)+quota)
        heaps = {}
        for place, observed in ledger.observed.items():
            if thin_queue:
                # Each layout contributes one champion per represented layer.
                # A displaced champion may finish its own interval but cannot
                # spawn an unbounded descent from dominated neighbours.
                queue = [(state[0],state[1]) for layer in ledger.levels if layer<=k
                         if (state:=ledger.elites[layer].get(place)) is not None]
            else:
                queue = [(value, mask) for mask, value in observed.items() if _switch_count(mask, n) <= k]
            heapify(queue)
            heaps[place] = queue
        visited = set()
        order = sorted(heaps, key=lambda place: heaps[place][0] if heaps[place] else (inf, 0))
        dry = 0
        guard = None
        while ledger.can_replay() and any(heaps.values()):
            if compact and (dry >= 18 or work["cuts"] >= cut_limit):
                guard = "dry" if dry>=18 else "cuts"
                break
            for place in order:
                queue = heaps[place]
                while queue:
                    if ledger.reuse_waves=="lazy":
                        ledger._resolve_priority(place,queue)
                    _, center = heappop(queue)
                    orbit = place, min(center, center ^ ledger.full)
                    if orbit in visited:
                        continue
                    visited.add(orbit)
                    start = len(ledger.history)
                    # Cap one center before the other layout is served.
                    left = ledger.budget-start
                    guard_priorities = ledger.reuse_waves=="guard"
                    if guard_priorities:
                        prior = ledger.phase_score_counts["priority_updates"]
                    expand(place, center, k, min(16,left) if descent=="balanced" else left, exact=False)
                    if guard_priorities and prior!=ledger.phase_score_counts["priority_updates"]:
                        queue[:] = [(ledger.observed[place][m],m) for _,m in queue]
                        heapify(queue)
                    dry = dry+1 if start == len(ledger.history) else 0
                    for i in range(start, len(ledger.history)):
                        _, bits = _initial_node(ledger.history[i]["candidate"], ledger.layouts, n)
                        if not thin_queue or ledger.elites[_switch_count(bits,n)][place][1]==bits:
                            heappush(queue, (ledger.observed[place][bits], bits))
                    break
        if descent=="plain-stop" or inspect:
            remaining = {(place,min(m,m ^ ledger.full)) for place,q in heaps.items() for _,m in q}-visited
            work["pending_centers"] = len(remaining)
            work["visited_centers"] = len(visited)
            work["dry_streak"] = dry
            if inspect:
                reason = ("clock" if not ledger.has_cpu() else "budget" if len(ledger.history)>=ledger.budget
                          else "cuts" if work["cuts"]>=cut_limit else guard or "queue")
                if reason!="cuts":
                    work["exit_"+reason] += 1
                work["exit_nfe"] = len(ledger.history)
                work["exit_cuts"] = work["cuts"]
            else:
                work["exit"] = guard or ("budget" if len(ledger.history)>=ledger.budget else "queue")
        ledger.budget = finish

    def live_queue(limit):
        # Count distinct still-unpriced schedules, without spending evaluations,
        # changing the parent order or drawing random numbers. Empty domains
        # contribute their witness cost, never a claim of queue exhaustion.
        began = process_time_ns()
        pending = set()
        for place,observed in ledger.observed.items():
            seen = set()
            for center in observed:
                orbit = min(center,center ^ ledger.full)
                if orbit in seen:
                    continue
                seen.add(orbit)
                masks = ledger.spans ^ np.uint64(center)
                prev = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(n-1))
                masks = masks[np.bitwise_count(masks ^ prev)<=maximum]
                if not len(masks):
                    continue
                scope = ledger.install(place,"exact-switch-cyclic-neighborhood",masks,
                                       _packed_cyclic_vectors(masks,n),center)
                try:
                    work["live_centers"] += 1
                    work["cuts"] += scope.rows_applied
                    for mask in masks[scope.pending]:
                        pending.add((place,int(mask)))
                        if len(pending)>=limit:
                            break
                finally:
                    del ledger.domains[place]
                if len(pending)>=limit or work["cuts"]>=cut_limit or not ledger.has_cpu():
                    break
            if len(pending)>=limit or work["cuts"]>=cut_limit or not ledger.has_cpu():
                break
        work["live_pending"] = len(pending)
        work["live_rows"] = work["cuts"]
        work["live_ns"] = process_time_ns()-began
        return len(pending)>=limit

    def drained(*,layer=False):
        if not ledger.can_replay() or not layer and (not work["exit_queue"] or work["pending_centers"]):
            return False
        ledger.budget = min(finish,len(ledger.history)+16)
        _joint_intervals(ledger,work,rng,rank=cuts,subsets=False,fragments=True,low=True)
        ledger.budget = finish
        if not work["mix_scored"]:
            work["drain_fallback"] += 1
            return False
        work["drain_taken"] += 1
        work["opening"] = len(ledger.history)-work["anchors_and_low"]
        work["prefixes"] = len(spent)
        ledger.budget,ledger.ring_warm = budget,False
        return True

    if descent in ("dp-envelope","dp-link"):
        clock = process_time_ns()
        start = len(ledger.history)
        descend(maximum,max(0,512-start))
        if descent=="dp-link":
            transfer()
        for cycle in range(3):
            for place in ledger.layouts:
                if not ledger.can_replay():
                    break
                tick = process_time_ns()
                rows = np.asarray(tuple(ledger.banks[place].rows.values()))
                paths,counts,scores = _envelope_paths(rows,n,maximum,cycle*n//3)
                work["dp_cpu_ns"] += process_time_ns()-tick
                work["dp_checks"] += len(paths)
                work["dp_paths"] += len(paths)
                work["dp_passes"] += 1
                for k in ledger.levels[2:]:
                    if not ledger.can_replay():
                        break
                    pool = [int(i) for i in np.flatnonzero(counts==k)
                            if int(paths[i]) not in ledger.observed[place]]
                    work["dp_unseen"] += len(pool)
                    if cuts:
                        pool.sort(key=lambda i:scores[i])
                        work["cuts"] += len(rows)
                    else:
                        rng.shuffle(pool)
                    for index in pool[:8]:
                        if not ledger.can_replay():
                            break
                        prior = ledger.hv
                        ledger.measure(place,int(paths[index]),"warm")
                        work["warm"] += 1
                        work["dp_scored"] += 1
                        work["dp_updates"] += int(ledger.hv>prior)
                        work["dp_k"+str(k)] += 1
            if cycle<2:
                # Keep room for both remaining layouts at every future origin.
                reserve = (2-cycle)*2*8*len(ledger.levels[2:])
                for k in ledger.levels[2:8]:
                    left = finish-len(ledger.history)-reserve
                    if left>0 and ledger.can_replay():
                        descend(k,min(256,left))
        work["dp_total_ns"] = process_time_ns()-clock
        work["opening"] = len(ledger.history)-start
        work["prefixes"] = sum(work["dp_k"+str(k)]>0 for k in ledger.levels[2:])
        ledger.budget,ledger.ring_warm = budget,False
        return
    if descent in ("dp-response","dp-orbit"):
        clock = process_time_ns()
        start = len(ledger.history)
        if descent=="dp-orbit":
            descend(maximum,max(0,512-start))
        for place in ledger.layouts:
            if not ledger.banks[place].rows:
                _,mask,scores,extrema = ledger.elites[0][place]
                ledger.learn(place,_design(place,mask,n),scores,extrema)
        # Keep all measured schedules, including non-elite intermediates,
        # available for the common interval descent.
        for cycle in range(2):
            for place in ledger.layouts:
                if not ledger.can_replay():
                    break
                tick = process_time_ns()
                rows = np.asarray(tuple(ledger.banks[place].rows.values()))
                centers = [item[1] for k in ledger.levels if (item:=ledger.elites[k].get(place)) is not None]
                features = _packed_cyclic_vectors(np.asarray(centers,dtype=np.uint64),n)
                paths = _response_paths(rows,features,n,maximum,work,cycle==0)
                work["dp_cpu_ns"] += process_time_ns()-tick
                for k in ledger.levels[2:]:
                    if not ledger.can_replay():
                        break
                    pool = np.unique(paths[:,k//2-2].ravel())
                    pool = np.asarray([mask for mask in pool if int(mask) not in ledger.observed[place]],dtype=np.uint64)
                    if not len(pool):
                        continue
                    work["dp_unseen"] += len(pool)
                    if cuts:
                        score = np.abs(rows @ _packed_cyclic_vectors(pool,n)).max(axis=0)
                        order = np.argsort(score,kind="stable")
                        work["cuts"] += len(rows)
                    else:
                        order = rng.sample(range(len(pool)),len(pool))
                    for i in order[:4]:
                        if not ledger.can_replay():
                            break
                        mask = int(pool[i])
                        if _switch_count(mask,n)!=k:
                            raise ArithmeticError("Cyclic response changed the terminal layer")
                        previous = ledger.hv
                        ledger.measure(place,mask,"warm")
                        work["warm"] += 1
                        work["dp_scored"] += 1
                        work["dp_updates"] += int(ledger.hv>previous)
                        work["dp_k"+str(k)] += 1
            for k in ledger.levels[2:8]:
                if ledger.can_replay():
                    descend(k,256)
        work["dp_total_ns"] = process_time_ns()-clock
        work["opening"] = len(ledger.history)-start
        work["prefixes"] = sum(work["dp_k"+str(k)]>0 for k in ledger.levels[2:])
        ledger.budget,ledger.ring_warm = budget,False
        return
    if descent in ("dp-direct","dp-refine"):
        _affine_layer_start(ledger,work,seed,rank=cuts,refine=descent=="dp-refine",expand=expand)
        ledger.budget,ledger.ring_warm = budget,False
        return
    if descent in ("base","open"):
        # Use the ordinary v1 cap loop, without its gap, depth or restart
        # policies. No area switch, cumulative gain queue or donor ladder.
        for k in (None,*ledger.levels[1:8]):
            before = len(ledger.history)
            if before>=finish or not ledger.has_cpu():
                break
            limit = maximum if k is None else k
            quota = 512-before if k is None else 256
            if cuts:
                ledger.oracle.cap = limit
                ledger.budget = min(finish,before+quota)
                if ledger.can_replay():
                    scopes = _neighborhoods(ledger,seed if k is None else seed+k//2-1,center_cap=k)
                    work["cuts"] += sum(scope["rows_applied"] for scope in scopes)
                work["warm"] += len(ledger.history)-before
                ledger.oracle.cap,ledger.budget = maximum,finish
            else:
                descend(limit,quota)
        if descent=="open" and ledger.can_replay():
            descend(maximum,finish)
    elif beam:
        if ring_first and (cuts or without=="witness") and ledger.can_replay():
            # Let the two proof incumbents form an unrestricted ring orbit
            # before the exact-k transfer modifies the queue.
            ledger.budget = min(finish, 256 if first_pass else 512)
            initial = len(ledger.history)
            _neighborhoods(ledger, seed)
            work["free_prefix"] = len(ledger.history)-initial
            ledger.budget = finish
        if drain and ring_first:
            work["exit_free"] += 1
        if drain in ("live-short","live-full") and not ring_first:
            if not cuts or live_queue(16 if drain=="live-short" else 64):
                work["exit_live" if cuts else "exit_unranked"] += 1
            else:
                descend(maximum,64,inspect=True)
                if drained():
                    return
        if drain=="drain-first" and not ring_first:
            descend(maximum,64,inspect=True)
            if drained():
                return
        if transfer():
            return
        inspect = drain=="drain-after" and not ring_first
        descend(maximum, max(0, 512-len(ledger.history)),inspect=inspect)
        if inspect and drained():
            return
        if cluster and 1 <= len(_current_front_layers(ledger)) <= 3:
            # Short fronts hide equilibria where the schedule needs a
            # compact cluster of alternating tasks and a distant long run
            # together. Rank complete rotations around the low-layer seams.
            for place, (_, anchor, _, _) in sorted(ledger.elites[2].items(), key=lambda item: item[1][0]):
                if not ledger.can_replay():
                    break
                frontier = anchor ^ ((anchor >> 1) | ((anchor & 1) << (n-1)))
                sites = {i for i in range(n) if frontier & (1 << i)}
                rows = np.asarray(list(ledger.banks[place].rows.values()))
                begin = len(ledger.history)
                for width in (4, 3, 5):
                    # The seam may coincide with either end of the cluster.
                    origins = sorted({(i+j) % n for i in sites for j in (0, 1, 1-2*width, 2-2*width)})
                    for origin in origins:
                        if not ledger.can_replay():
                            break
                        alternating = sum(1 << ((origin+2*j) % n) for j in range(width))
                        masks = ledger.spans ^ np.uint64(alternating)
                        prev = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(n-1))
                        counts = np.bitwise_count(masks ^ prev)
                        pool = masks[(counts >= 2*width) & (counts <= maximum)]
                        if not len(pool):
                            continue
                        if cuts:
                            scores = np.abs(rows @ _packed_cyclic_vectors(pool, n)).max(axis=0)
                            order = np.argsort(scores, kind="stable")[:8]
                        else:
                            order = rng.sample(range(len(pool)), min(8,len(pool)))
                        for index in order:
                            mask = int(pool[index])
                            if ledger.can_replay() and mask not in ledger.observed[place]:
                                prior = ledger.hv
                                ledger.measure(place, mask, "cluster")
                                work["cluster_updates"] += int(ledger.hv > prior)
                work["cluster"] += len(ledger.history)-begin
            promote()
        if compact and not ring_first and len(_current_front_layers(ledger)) <= 3:
            # A short front can hide a second high-switch basin. Expand
            # before committing the remaining prefix budget to small k.
            descend(maximum, 384 if first_pass else 1536 if sprint else 768)
        for k in ledger.levels[2:8]:
            if first_pass:
                # Only the measured area gain during this cap can earn a return.
                # Promotion, donor exchange and future observations do not vote.
                before,area = len(ledger.history),ledger.hv
                descend(k, first_pass//2 if ring_first else first_pass)
                work["first_scored"] += len(ledger.history)-before
                if ledger.hv>area:
                    work["return_mask"] |= 1 << (k//2)
            else:
                descend(k, 128 if ring_first else 256)
            promote()
        if mix:
            scratch = None
            _joint_intervals(ledger,work,rng,rank=cuts,subsets=descent in ("mix-subsets","mix-wide","mix-zone","mix-band"),
                             fragments=descent in ("mix-short","mix-wide","mix-zone","mix-band"),low=descent=="mix-short",
                             split=descent if descent in ("mix-zone","mix-band") else None)
            promote()
        if short or mix:
            # Do not revisit the active layers or restart an unrestricted
            # descent after a single pass. Give the rest to projected windows.
            work["opening"] = len(ledger.history)-work["anchors_and_low"]
            work["prefixes"] = len(spent)
            ledger.budget,ledger.ring_warm = budget,False
            return
        active = _current_front_layers(ledger) if cluster else ()
        if cluster and (ring_first or (active and max(active) == 2*(len(active)-1))) and ledger.last_hv_progress+768 < len(ledger.history):
            finish = min(finish, len(ledger.history)+256)
        # Finish one complete descending neighbourhood per active prefix
        # before a marginal HV estimate can route a second allocation.
        for k in [i for i in _current_front_layers(ledger) if i > 2][-3:]:
            if not ledger.can_replay():
                break
            descend(k, 768)
            promote()
        if compact and ledger.can_replay() and work["cuts"] < cut_limit:
            descend(maximum, finish)
        while not compact and ledger.can_replay():
            front = _current_front_layers(ledger)
            available = [k for k in front if k > 2][-3:] or [min(maximum, 4)]
            points = ledger.objectives()
            def priority(k):
                i = k//2
                trial = points.copy()
                value = points[i][1] if points[i][1] is not None else ledger.best_ue
                trial[i] = k, value-.02*ledger.scale/sqrt(1+spent[k]/96)
                return (int(spent[k] < 800), switch_hv(trial, maximum, ledger.scale)-ledger.hv+gain[k])
            k = max(available, key=priority)
            before = len(ledger.history)
            descend(k, 192)
            promote()
            if len(ledger.history) == before:
                break
    elif descent=="ramp":
        levels = ledger.levels[2:]
        for i,k in enumerate(levels):
            remain = finish-len(ledger.history)
            if remain<=0 or work["cuts"]>=cut_limit or not ledger.has_cpu():
                break
            descend(k,remain//(len(levels)-i))
    else:
        descend(maximum, finish)
    work["prefixes" if compact else "beam_actions"] = len(spent) if beam else 0
    ledger.budget, ledger.ring_warm = budget, False


def solve_cyclepareto_v3(oracle, start, seed, budget, seconds=None, *, without=None, cpu_probe=None,
                         beam=False, compact=False, sprint=False, tip=False, ring_first=False, cluster=False, allocate=False,
                         seam_route=None, descent=None, reuse_waves=False, split_policy=None, first_pass=None, extra_returns=True, clock_sample=None, real_witness=False):
    """Use only the evolving measured front for routing. Never consume the reference pool."""
    from copy import copy
    from cyclelab.opt.streamed import phase_strain_score

    if clock_sample is not None:
        clock_sample(None)
    ledger = _pareto_start(copy(oracle), start, budget, meter_anchors=True, indexed_scopes=True,
                           compact_stencil=True, port_cache_bytes=8*1024**2, seconds=seconds, cpu_probe=cpu_probe,
                           clock_sample=clock_sample)
    rng = Random(seed)
    work = Counter()
    ledger.ring_warm = True
    ledger.budget = min(budget, 512)
    proof = ({"layers":[],"cpu_ns":0} if without=="proof" else
             _close_light_two(ledger, unified_port=True, port_complement=True))
    closed = {2} if proof["layers"] and proof["layers"][1]["closed"] else set()
    work["anchors_and_low"] = len(ledger.history)
    if clock_sample is not None:
        clock_sample(ledger, "low")
    if real_witness:
        ledger.phase_score_counts.update(real_calls=0,real_checked=0,real_error_ue=0.)
        for bank in ledger.banks.values():
            bank.model.real_witness = ledger.phase_score_counts
    if ledger.cache_phase:
        setup = process_time_ns()
        phases = _OpeningPhase(ledger.banks[ledger.layouts[0]].model.angular)
        ledger.phase_score_counts.update(transfer_queued=0,transfer_used=0)
        for bank in ledger.banks.values():
            model = bank.model
            model.direct = phases
            model.packed_kernel = np.ascontiguousarray(model.kernel.transpose(1,2,0,3))
            model.product = np.empty_like(model.packed_kernel[0])
            bank.rows = _TransferRows(bank,ledger.phase_score_counts)
        ledger.prepare_cpu_since(setup)
    if ledger.prefix_ports and not ledger.dense_guard:
        ledger.prepare_projector()
    if split_policy:
        ledger.split_policy = split_policy
        ledger.reuse_columns = work
        work["closure_ns"] = proof["cpu_ns"]
        start_witness = ledger.witness_cpu
        start_replay = ledger.replay_cpu
    if reuse_waves:
        if reuse_waves=="lazy":
            ledger.reuse_columns = work
        work["closure_ns"] = proof["cpu_ns"]
        if ledger.uniform_projector is not None:
            ledger.reuse_waves = reuse_waves
            ledger.phase_score_counts.update(witness_cpu_ns=0,witness_fallback=0,witness_reused=0)
            if ledger.dense_guard:
                # All witness consumers saw exact scores. There are no
                # approximate priorities to disambiguate in this opening.
                ledger.reuse_waves = False
                ledger.phase_score_counts.update(priority_updates=0,priority_replays=0,priority_ns=0)
            elif reuse_waves in ("guard","lazy"):
                from cyclelab.opt.streamed import _CornerEnvelope
                model = ledger.uniform_model
                if len(model.vertices)==3 and np.all(model._distinct_weights>=0):
                    model._corner_envelope = _CornerEnvelope(model._distinct_weights)
                ledger.priority_index = {place:({},set()) for place in ledger.layouts}
                for place,seen in ledger.observed.items():
                    for mask,value in seen.items():
                        ledger.priority_index[place][0].setdefault(int(value*1.e8),[]).append(mask)
                ledger.phase_score_counts.update(priority_updates=0,priority_replays=0)
                if reuse_waves=="lazy":
                    ledger.priority_index = {place:set() for place in ledger.layouts}
                    ledger.phase_score_counts["priority_ns"] = 0
    if ledger.dense_guard:
        ledger.phase_score_counts.update(proof_end_ns=process_time_ns()-ledger.begin)
    elif ledger.share_spectrum:
        model = ledger.uniform_model
        if cpu_probe=="projected-integer" or ledger.prefix_ports:
            ledger.phase_score_counts["witness_check"] = model.hull
        if hasattr(model, "hull_ns"):
            ledger.phase_score_counts.update(hull_ns=model.hull_ns, verified_triangle=model.hull.get("service_triangle", False),
                hull_rows=len(model.hull["removed"]), hull_residual=model.hull["max_mapping_residual"])
        ledger.phase_score_counts.update(setup_ns=ledger.uniform_model.projected_setup_ns,
            first_ns=ledger.history[0]["cpu_ns"],five_ns=ledger.history[4]["cpu_ns"],
            proof_end_ns=process_time_ns()-ledger.begin)
    packed_score = descent is not None
    if descent=="packed":
        # Keep the complete R24 route. Change only the projected scorer.
        descent = None
    if descent and descent not in ("spent-one","spent-two","live-short","live-full","drain-first","drain-after","mix-empty","mix-buffer","mix-reuse","mix-pairs","mix-subsets","mix-short","mix-wide","mix-zone","mix-band","bounded","front-bound","layout-bound","price-only","elite-only"):
        cluster = ring_first = False
    elif allocate:
        # Compare the exact additional area at k=2 with the entire k=0
        # rectangle. Only a dominant two-switch basin warrants an early,
        # unrestricted orbit and alternating clusters at its seams.
        low = ledger.objectives()[:2]
        zero = switch_hv(low[:1], ledger.cap, ledger.scale)
        ring_first = bool((closed or without=="proof" and low[1][1] is not None) and switch_hv(low, ledger.cap, ledger.scale)-zero > zero)
        cluster = ring_first and seam_route is None
        work["dominant_two"] = int(ring_first)

    if beam or compact:
        _frontier_beam(ledger, budget, seed, work, without, compact=compact, sprint=sprint,
                       ring_first=ring_first, cluster=cluster,descent=descent,first_pass=first_pass)
        if descent=="plain-stop":
            return dict(counts=dict(work),low=proof["layers"],prefix_nfe=len(ledger.history),hv=ledger.hv)
    else:
        def transfer(source, target, quota):
            # A block whose two edges are both seams removes two switches;
            # two interior edges insert two. Enumerate the exact destination
            # and tighten its lower envelope after each measured candidate.
            direction = "rise" if target > source else "fall"
            for layout, (_, center, _, _) in sorted(ledger.elites[source].items(), key=lambda item: item[1][0]):
                if not ledger.can_replay():
                    break
                before = len(ledger.history)
                masks = ledger.spans[2:] ^ np.uint64(center)
                previous = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(ledger.n-1))
                counts = np.bitwise_count(masks ^ previous)
                masks = masks[counts == target]
                if not len(masks):
                    continue
                scope = ledger.install(layout, "exact-switch-cyclic-neighborhood", masks,
                                       _policy_vectors(masks, ledger.shifts), center)
                try:
                    while ledger.can_replay() and len(ledger.history)-before < quota:
                        entry = scope.next()
                        if entry is None or not ledger.has_cpu():
                            break
                        mask, lower = entry
                        hv = ledger.hv
                        ledger.measure(layout, mask, direction, lower, center=center)
                        work[direction] += 1
                        work[direction+"_updates"] += int(ledger.hv > hv)
                finally:
                    del ledger.domains[layout]

        if without != "migration":
            for k in ledger.levels[2:8]:
                transfer(k-2, k, 16)
            for k in reversed(ledger.levels[2:7]):
                if k < ledger.cap:
                    transfer(k+2, k, 10)
        def twins():
            # The two layouts have different transfer functions. A good schedule,
            # and its chip complement, are legal on either layout at the same k.
            for k in ledger.levels[2:]:
                if not ledger.elites[k]:
                    continue
                mask = min(ledger.elites[k].values(), key=lambda item: item[0])[1]
                for layout in ledger.layouts:
                    for candidate in (mask, mask ^ ledger.full):
                        if candidate in ledger.observed[layout] or not ledger.can_replay():
                            continue
                        hv = ledger.hv
                        ledger.measure(layout, candidate, "mirror")
                        work["mirror"] += 1
                        work["mirror_updates"] += int(ledger.hv > hv)

        if without != "migration":
            twins()
        before = len(ledger.history)
        if closed and ledger.can_replay():
            _neighborhoods(ledger, seed)
        work["warm"] = len(ledger.history)-before
        if without != "sweep":
            for k in ledger.levels[1:8]:
                if k in closed:
                    continue
                before = len(ledger.history)
                ledger.oracle.cap, ledger.budget = k, min(budget, before+256)
                if ledger.can_replay():
                    _neighborhoods(ledger, seed+k//2-1, center_cap=k)
                work["sweep"] += len(ledger.history)-before
                if without != "migration":
                    ledger.oracle.cap, ledger.budget = ledger.cap, budget
                    twins()
            for k in [i for i in _current_front_layers(ledger) if i > 2][-3:]:
                before, hv = len(ledger.history), ledger.hv
                ledger.oracle.cap, ledger.budget = k, min(budget, before+768)
                if ledger.can_replay():
                    _neighborhoods(ledger, seed+k//2-1, center_cap=k)
                work["depth"] += len(ledger.history)-before
                work["depth_updates"] += int(ledger.hv > hv)
                if without != "migration":
                    ledger.oracle.cap, ledger.budget = ledger.cap, budget
                    twins()
    ledger.oracle.cap, ledger.budget, ledger.ring_warm = ledger.cap, budget, False
    if split_policy:
        work["warm_witness_ns"] = ledger.witness_cpu-start_witness
        work["warm_replay_ns"] = ledger.replay_cpu-start_replay
        work["window_start_ns"] = process_time_ns()-ledger.begin
        ledger.reuse_columns = None
    if ledger.cache_phase:
        info = phases.phase.cache_info()
        ledger.phase_score_counts.update(phase_hits=info.hits,phase_misses=info.misses)
    if ledger.dense_guard:
        ledger.prepare_projector()
        model = ledger.uniform_model
        ledger.phase_score_counts.update(hull_ns=model.hull_ns,verified_triangle=model.hull.get("service_triangle",False),
            hull_rows=len(model.hull["removed"]),hull_residual=model.hull["max_mapping_residual"],
            setup_ns=model.projected_setup_ns,first_ns=ledger.history[0]["cpu_ns"],five_ns=ledger.history[4]["cpu_ns"],
            opening_witness_ns=work["warm_witness_ns"],opening_replay_ns=work["warm_replay_ns"],
            opening_bounds_ns=ledger.lower_bound_cpu)
    if ledger.carry_rows:
        # The pulse is linear in the same 3n+1 columns for every switch count.
        # Reuse the proof tables, never its cut limits or restricted domain.
        start = proof["fast_work"]
        end = ledger.banks[ledger.layouts[0]].opening_rows.work
        fields = ("shared_port_rows","blocked_pulse_rows","blocked_pulse_source_fallbacks")
        used, blocked, fallback = (end[k]-start.get(k,0) for k in fields)
        ledger.phase_score_counts.update(carried_rows=used+blocked-fallback, carried_fallback=fallback,
                                         carried_dense=end["direct_rows"]-start.get("direct_rows",0))
        for bank in ledger.banks.values():
            bank.opening_rows = None
    if reuse_waves:
        ledger.reuse_waves = False
        ledger.reuse_columns = None
        work["window_start_ns"] = process_time_ns()-ledger.begin
        work["window_start_nfe"] = len(ledger.history)
        if clock_sample is not None:
            clock_sample(ledger, "open")
            ledger.clock_sample = None
    if without != "projected" and ledger.uniform_projector is None and ledger.can_replay():
        tick = process_time_ns()
        if packed_score:
            from cyclelab.opt.streamed import projected_peak_replay
            score_model = projected_peak_replay(oracle,fast_reduce=False)
            ledger.phase_score = score_model.score
            ledger.mask_score = score_model.compile_mask_score()
        else:
            ledger.phase_score = phase_strain_score(oracle, "projected")
        ledger.prepare_cpu_since(tick)

    if tip and ledger.can_replay():
        # A dominated intermediate k can still be the only useful donor
        # for a distant knee. Traverse upper layers even when the running
        # front has ended, then send their best long runs back down.
        limit = min(ledger.cap, 20)
        path = list(range(6,limit+1,2))
        steps = [(k-2,k) for k in path]+[(k+2,k) for k in path[-2::-1]]
        for source, target in steps:
            if not ledger.can_replay():
                break
            tag = "up" if source < target else "down"
            for layout, (_,center,_,_) in sorted(ledger.elites[source].items(), key=lambda x:x[1][0]):
                if not ledger.can_replay():
                    break
                masks = ledger.spans ^ np.uint64(center)
                prev = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(ledger.n-1))
                counts = np.bitwise_count(masks ^ prev)
                options = masks[counts == target]
                if not len(options):
                    continue
                if without in ("envelope","witness"):
                    order = rng.sample(range(len(options)),min(128,len(options)))
                else:
                    rows = np.asarray(list(ledger.banks[layout].rows.values()))
                    columns = _packed_cyclic_vectors(options,ledger.n)
                    envelope = np.abs(rows @ columns).max(axis=0)
                    order = np.argsort(envelope,kind="stable")
                before = len(ledger.history)
                for index in order:
                    if not ledger.can_replay() or len(ledger.history)-before >= 32:
                        break
                    candidate = int(options[index])
                    if candidate in ledger.observed[layout]:
                        continue
                    prior = ledger.hv
                    ledger.measure_phase(layout,candidate,tag,center)
                    work[tag] += 1
                    work[tag+"_updates"] += int(ledger.hv > prior)
                    work["tip_transfers"] += 1

    def priority(available):
        # The expected marginal area is discounted by visits. A normalised
        # IGD+ distance to the local chord targets concave knees and the tip.
        points = ledger.objectives()
        front = []
        for k, value in points:
            if value is not None and (not front or value < front[-1][1]):
                front.append((k, value))
        tail, best = front[-1]
        knee = {}
        for (left, a), (middle, b), (right, c) in zip(front, front[1:], front[2:]):
            chord = a+(c-a)*(middle-left)/(right-left)
            knee[middle] = abs(b-chord)/ledger.scale
        def gain(k):
            width = sqrt(log(len(ledger.history))/(64+ledger.by_layer[k]))
            value = points[k//2][1]
            estimate = (best if value is None else value)-.08*ledger.scale*width
            trial = points.copy()
            trial[k//2] = k, estimate
            area = max(0., switch_hv(trial, ledger.cap, ledger.scale)-ledger.hv)
            distance = min(sqrt((max(0., y-estimate)/ledger.scale)**2
                                +(max(0, x-k)/ledger.cap)**2) for x, y in front)
            tip = .002 if tail <= k <= tail+2 else 0.
            return area+ledger.reward[k]+width*(.0005+tip+.05*distance+.1*knee.get(k, 0.))
        if work["routes"] % 3:
            work["refine"] += 1
            region = [k for k in available if tail <= k <= tail+2 or k in knee]
            if region:
                return region[(work["routes"]*2//3) % len(region)]
        return max(available, key=gain)

    # No witness is added after the affine search. Reuse the immutable
    # coefficient matrix and the first 96 columns in stable order. The
    # observed set still filters these proposals at the point of replay.
    use_cache = compact and without != "cache"
    matrices = {}
    windows = OrderedDict()

    def ranked_window(layout, center, target, sites):
        key = (layout, center, target, tuple(sites))
        if use_cache and key in windows:
            work["window_hits"] += 1
            windows.move_to_end(key)
            return windows[key]
        flips = np.zeros(1 << len(sites), dtype=np.uint64)
        for j, site in enumerate(sites):
            flips[1 << j:2 << j] = flips[:1 << j] | np.uint64(1 << site)
        masks = flips ^ np.uint64(center)
        prev = (masks >> np.uint64(1)) | ((masks & np.uint64(1)) << np.uint64(ledger.n-1))
        counts = np.bitwise_count(masks ^ prev)
        pool = masks[counts == target]
        if not len(pool):
            return ()
        if without=="witness":
            return rng.sample(list(pool),min(len(pool),96))
        if layout in matrices:
            work["matrix_hits"] += 1
            rows = matrices[layout]
        else:
            rows = np.asarray(tuple(ledger.banks[layout].rows.values()))
            if use_cache:
                matrices[layout] = rows
        columns = _packed_cyclic_vectors(pool, ledger.n) if sprint else _policy_vectors(pool, ledger.shifts)
        lower = np.abs(rows @ columns).max(axis=0)
        ranked = pool[np.argsort(lower, kind="stable")[:96]]
        if use_cache:
            windows[key] = ranked
            if len(windows) > 512:
                windows.popitem(last=False)
        return ranked

    def candidates(target, turn):
        nonlocal window_source
        window_source = target
        # Interleave both donors and layouts before granting a second ticket.
        sources = (target,) if seam_route or without in ("migration","local-donors","rotation") else (target-2, target+2, target)
        banks = []
        for k in sources:
            for layout, (_, center, scores, extrema) in ledger.elites.get(k, {}).items():
                if compact and not use_cache:
                    masks = ledger.stencil.ranked(layout, center, scores, extrema, target=target)[:8]
                else:
                    masks = ledger.stencil.first_unseen(layout, center, scores, extrema, target, 8)
                banks.append((k, layout, center, masks))
        # Resample a complete window around adjacent seams. Rank all
        # assignments with the cross-layout bank of measured peak cuts.
        # A fresh fixed draw per layer visit decouples the window from
        # fallback seeds and from the number of available donor layouts.
        origins = (target-2,target+2,target) if seam_route=="adjacent-window" else sources
        donors = [(k, layout, state) for k in origins for layout, state in ledger.elites.get(k, {}).items()]
        if donors:
            donors.sort(key=lambda item: item[2][0])
            if seam_route:
                draw = Random((seed<<32)+(target<<20)+visits[target])
                choose,anchor_u,start_u,other_u = (draw.random() for _ in range(4))
                k, location, (_, center, _, _) = donors[0 if turn % 3 else int(choose*len(donors))]
                window_source = k
            else:
                k, location, (_, center, _, _) = donors[0 if turn % 3 else rng.randrange(len(donors))]
            layout = location
            if without != "migration" and turn % 5 == 0:
                layout = next(name for name in ledger.layouts if name != location)
            if turn % 4 == 0:
                center ^= ledger.full
            edges = center ^ (((center << 1) & ledger.full) | (center >> (ledger.n-1)))
            seams = [i for i in range(ledger.n) if edges & (1 << i)]
            if seams:
                anchor = seams[int(anchor_u*len(seams))] if seam_route else rng.choice(seams)
                width = min(10, ledger.n)
                start = anchor-(int(start_u*width) if seam_route else rng.randrange(width))
                sites = [(start+i) % ledger.n for i in range(width)]
                if turn % 2:
                    other = seams[int(other_u*len(seams))] if seam_route else rng.choice(seams)
                    sites = list(dict.fromkeys(sites[:6]+[(other+j) % ledger.n for j in (-2,-1,0,1)]))
                for mask in ranked_window(layout, center, target, sites):
                    yield layout, int(mask), center, "window"
        if banks:
            offset = turn % len(banks)
            banks = banks[offset:]+banks[:offset]
        for j in range(8):
            for k, layout, center, masks in banks:
                if j < len(masks):
                    yield layout, int(masks[j]), center, "up" if k < target else "down" if k > target else "same"
        # A new legal phase seed is needed when no active stencil spans this layer.
        for _ in range(32):
            boundaries = set(rng.sample(range(ledger.n), target))
            mask, bit = 0, rng.randrange(2)
            for i in range(ledger.n):
                bit ^= i in boundaries
                mask = 2*mask+bit
            yield rng.choice(ledger.layouts), mask, None, "seed"

    visits,window_source = Counter(),None
    blocked = set(closed)
    timed_tail = bool(seam_route and seconds is not None)
    # Pay back productive first-pass caps once, after one complete window
    # rotation. They use the same exact-k proposals and CPU budget as all
    # other turns. Keep ordinary rotation independent of these extra visits.
    if first_pass:
        returns = [k for k in ledger.levels[2:8] if work["return_mask"] & (1 << (k//2))]
        work["first_limit"] = first_pass
        work["return_layers"] = len(returns)
        if not extra_returns:
            returns.clear()
    while ledger.can_replay():
        if timed_tail and len(ledger.history)>=15984:
            timed_tail = False
            # The clock keeps running while checking the other layout. Unlike
            # the fixed quota, any spare visits stay in the ordinary rotation.
            for layer in reversed(_current_front_layers(ledger)):
                if layer<4 or not ledger.can_replay():
                    break
                layout,(_,mask,_,_) = min(ledger.elites[layer].items(),key=lambda x:x[1][0])
                other = next(place for place in ledger.layouts if place!=layout)
                work["cross_checked"] += 1
                if mask in ledger.observed[other]:
                    work["cross_seen"] += 1
                    continue
                hv = ledger.hv
                ledger.measure_phase(other,mask,"cross",None)
                work["cross_scored"] += 1
                work["cross_hv_updates"] += int(ledger.hv>hv)
            if not ledger.can_replay():
                break
        available = [k for k in ledger.levels[1:] if k not in blocked]
        if not available:
            break
        missing = next((k for k in available if not ledger.elites[k]), None)
        returning = False
        if missing is not None:
            target = missing
        elif first_pass and returns and work["routes"]>=len(ledger.levels)-1 and returns[0] in available:
            returning = True
            target = returns.pop(0)
            work["returns"] += 1
        elif seam_route or without in ("sweep","uniform","rotation"):
            index = work["routes"]-work["returns"] if first_pass else work["routes"]
            target = available[index % len(available)]
        else:
            target = priority(available)
            work["adaptive"] += 1
        before, prior = len(ledger.history), ledger.hv
        work["routes"] += 1
        if seam_route:
            visits[target] += 1
        proposals = candidates(target, work["routes"])
        if ledger.pareto_cpu_probe:
            proposals = ledger.meter_candidates(proposals)
        for layout, mask, center, source in proposals:
            if not ledger.can_replay() or len(ledger.history)-before >= 16:
                break
            if mask in ledger.observed[layout]:
                continue
            if _switch_count(mask, ledger.n) != target:
                raise ArithmeticError("Invalid exact-switch transfer")
            hv = ledger.hv
            ledger.measure_phase(layout, mask, source, center)
            work[source] += 1
            work[source+"_updates"] += int(ledger.hv > hv)
            if seam_route and source=="window":
                tag = "cross_window" if window_source!=target else "local_window"
                work[tag] += 1
                work[tag+"_updates"] += int(ledger.hv>hv)
                if target in (8,16,20):
                    work[tag+"_k"+str(target)] += 1
                    work[tag+"_updates_k"+str(target)] += int(ledger.hv>hv)
        if returning:
            work["return_scored"] += len(ledger.history)-before
            work["return_updates"] += int(ledger.hv>prior)
        ledger.reward[target] = .75*ledger.reward[target]+.25*(ledger.hv-prior)
        if len(ledger.history) == before:
            blocked.add(target)
        else:
            blocked = set(closed)

    if compact:
        work["stencil_hits"] = ledger.stencil.reused
        work["rank_hits"] = ledger.stencil.reused_ranks
    revision = "r15" if tip else "r14" if sprint else "r11" if compact else ("r7" if beam else "r3")
    if allocate:
        revision = "r18"
    elif ring_first:
        revision = "r16"
    elif cluster:
        revision = "r17"
    result = _finish_pareto(ledger, "CyclePareto-v3-"+revision, {"v3": dict(work)})
    if ledger.service_lookup:
        from cyclelab.opt.streamed import peak_replay
        reference = peak_replay(oracle)
        if not all(np.array_equal(getattr(reference,k),getattr(ledger.peak_replay,k))
                   for k in ("_sample_task","_sample_kind")):
            raise ArithmeticError("Single-pass service grid disagrees with original")
        result["phase_scoring"].update(service_grid_exact=True)
    if ledger.early_axis:
        worst = 0.
        for place,freq,values,indices in ledger.early_samples:
            model = ledger.peak_replay
            orig,loc = model._summarize_ports(model._ports_from_spectrum(place,freq,time_last=True))
            worst = max(worst,float(np.max(np.abs(values-orig))))
            if worst>_TOLERANCE_UE or not np.array_equal(indices,loc):
                raise ArithmeticError("Early replay changed a boundary or peak index")
        result["phase_scoring"].update(early_checked=len(ledger.early_samples),early_error_ue=worst)
    if ledger.packed_guard:
        worst = 0.
        for place,freq,values,indices in getattr(ledger,"port_samples",()):
            model = ledger.peak_replay
            orig,loc = model._summarize_ports(model._ports_from_spectrum(place,freq,time_last=True))
            worst = max(worst,float(np.max(np.abs(values-orig))))
            if worst>_TOLERANCE_UE or not np.array_equal(indices,loc):
                raise ArithmeticError("Packed port replay changed a boundary or its extrema")
        result["phase_scoring"].update(packed_checked=len(getattr(ledger,"port_samples",())),
                                        packed_error_ue=worst)
    if ledger.channel_grid:
        # Audit after the two measured deadlines, inside the charged job.
        reference = rfft(power_basis(oracle.trace,oracle.dt),axis=1).reshape(3*ledger.n+1,-1)
        if (not np.array_equal(reference,ledger.banks[ledger.layouts[0]].model.spectrum)
                or not np.array_equal(np.abs(reference).sum(axis=0).reshape(-1,2),ledger.channel_mass)):
            raise ArithmeticError("Service-grid spectrum or mass differs from the affine basis")
        result["phase_scoring"].update(channel_match=True,channel_cpu_ns=ledger.channel_cpu_ns,
                                       channel_columns=2*ledger.n+2)
    result["low_switch_closure"] = proof["layers"]
    result["low_switch_closure_cpu_ns"] = proof["cpu_ns"]
    return result


def solve_placement_tail(oracle, start, seed, budget, *, seam_route=None, without=None, descent=None, split_policy=None):
    """Reserve one 16-score route for cross-placement probes at the attained frontier."""
    begin, wall = process_time_ns(), monotonic_ns()
    result = solve_cyclepareto_v3(oracle, start, seed, budget-16, compact=True, sprint=True,
                                  tip=True, cluster=True, allocate=True, seam_route=seam_route, without=without, descent=descent,
                                  split_policy=split_policy)
    if descent=="plain-stop":
        return result
    history = result["history"]
    if len(history)!=budget-16 or result["termination"]!="replay-budget":
        raise ArithmeticError("Incomplete placement prefix")
    seen = {row["candidate"] for row in history}
    scale = min(row["strain_ue"] for row in history[:4])
    best = {}
    for row in history:
        k = row["switches"]
        entry = row["strain_ue"],row["candidate"]
        if k not in best or entry<best[k]:
            best[k] = entry
    # Budget for at most 15 open nonzero layers above the certified two-switch layer.
    frontier, low = [],inf
    for k,(value,name) in sorted(best.items()):
        if value<low:
            low = value
            if k>=4:
                frontier.append((k,name))
    frontier.reverse()
    work = result["counts"]["v3"]
    work.update(cross_checked=len(frontier),cross_seen=0,cross_scored=0,cross_improved=0,
                tail_replays=0,tail_updates=0)
    def probe(k, name, cross=False):
        if name in seen:
            work["cross_seen"] += int(cross)
            return
        layout,bits = name.split(":")
        if len(history)>=budget or sum(c!=bits[i-1] for i,c in enumerate(bits))!=k:
            raise ArithmeticError("Invalid placement probe")
        tick = process_time_ns()
        score = oracle((layout,*[int(c=="B") for c in bits]))
        result["full_replay_cpu_ns"] += process_time_ns()-tick
        seen.add(name)
        work["tail_replays"] += 1
        work["cross_scored"] += int(cross)
        work["cross_improved"] += int(cross and score<best[k][0]-_TOLERANCE_UE)
        best[k] = min(best[k],(score,name))
        hv = switch_hv([(s,v[0]) for s,v in sorted(best.items())],oracle.cap,scale)
        work["tail_updates"] += int(hv>history[-1]["hv"]+1e-12)
        if score<result["best_ue"]:
            result["candidate"],result["best_ue"] = name,score
        result["counts"]["replays_by_switch_layer"][k//2] += 1
        history.append(dict(replays=len(history)+1,candidate=name,strain_ue=score,switches=k,
                            best_ue=result["best_ue"],hv=hv,cpu_ns=process_time_ns()-begin))

    for k,name in frontier:
        layout,bits = name.split(":")
        probe(k,("edge:" if layout=="interior" else "interior:")+bits,True)
    # Spend the unused slots on nearby cyclic phase shifts in both placements.
    # If all rotations are known, use seeded legal two-seam changes.
    donors = frontier or [(k,best[k][1]) for k in sorted(best,reverse=True) if k>=4]
    for offset in range(1,len(start.split(":")[1])):
        if len(history)==budget:
            break
        for k,name in donors:
            layout,bits = name.split(":")
            rotated = bits[offset:]+bits[:offset]
            for place in (layout,"edge" if layout=="interior" else "interior"):
                if len(history)<budget:
                    probe(k,place+":"+rotated)
            if len(history)==budget:
                break
    rng = Random(seed)
    for _ in range(512):
        if len(history)==budget:
            break
        _,name = rng.choice(donors)
        place,bits = name.split(":")
        i,j = sorted(rng.sample(range(len(bits)),2))
        bits = bits[:i]+bits[i:j].translate(str.maketrans("AB","BA"))+bits[j:]
        k = sum(c!=bits[i-1] for i,c in enumerate(bits))
        if 4<=k<=oracle.cap:
            probe(k,place+":"+bits)
    if len(history)!=budget or len(seen)!=budget:
        raise ArithmeticError("Incomplete placement tail")
    front, low = [],inf
    for layer in result["layers"]:
        k = layer["switches"]
        if k in best:
            value,name = best[k]
            layer["upper_ue"] = value
            if value<low:
                front.append(dict(switches=k,strain_ue=value,candidate=name))
                low = value
    result["replays_by_move"]["placement_tail"] = work["tail_replays"]
    result.update(method="CyclePareto-v3-placement-r19",unique_replays=len(history),front=front,
                  hv_lower=history[-1]["hv"],cpu_ns=process_time_ns()-begin,elapsed_ns=monotonic_ns()-wall)
    return result


def _current_front_layers(ledger):
    front, incumbent = [], inf
    for k, value in ledger.objectives():
        if value is not None and value < incumbent:
            front.append(k)
            incumbent = value
    return front


def solve_anytime_pls(oracle, start, seed, budget, *, seconds=None, cpu_probe=None):
    """First-improvement Pareto local search with an archive and seeded restarts."""
    ledger = _pareto_start(oracle, start, budget, seconds=seconds, cpu_probe=cpu_probe)
    rng = Random(seed)
    moves = _Neighborhood(ledger.n, ledger.cap, ledger.layouts)
    visited = set()
    expanded = first_improvements = restarts = 0

    def front_nodes():
        front, incumbent = [], inf
        for level in ledger.levels:
            if ledger.elites[level]:
                place, elite = min(ledger.elites[level].items(), key=lambda item: (item[1][0], item[0], item[1][1]))
                if elite[0] < incumbent:
                    front.append((place, elite[1]))
                    incumbent = elite[0]
        return front

    while ledger.can_replay():
        ready = [node for node in front_nodes() if node not in visited]
        if not ready:
            for _ in range(64):
                before = process_time_ns() if ledger.pareto_cpu_probe else None
                place, policy = rng.choice(ledger.layouts), moves.random_policy(rng)
                if before is not None:
                    ledger.candidate_cpu += process_time_ns()-before
                if policy not in ledger.observed[place]:
                    ledger.measure(place, policy, "pls-restart")
                    ready = [(place, policy)]
                    restarts += 1
                    break
            if not ready:
                break
        place, center = rng.choice(ready)
        expanded += 1
        before = process_time_ns() if ledger.pareto_cpu_probe else None
        proposals = list(moves.proposals((place, center), rng))
        rng.shuffle(proposals)
        if before is not None:
            ledger.candidate_cpu += process_time_ns()-before
        improved = False
        for (layout, policy), _ in proposals:
            if not ledger.can_replay():
                break
            before = process_time_ns() if ledger.pareto_cpu_probe else None
            rejected = policy in ledger.observed[layout] or not moves.feasible(policy)
            if before is not None:
                ledger.filter_cpu += process_time_ns()-before
            if rejected:
                continue
            prior = ledger.hv
            ledger.measure(layout, policy, "pls-neighbor")
            if ledger.hv > prior:
                first_improvements += 1
                improved = True
                break
        if not improved:
            visited.add((place, center))
    counts = {"pls_expanded": expanded, "pls_first_improvements": first_improvements, "pls_restarts": restarts}
    return _finish_pareto(ledger, "anytime-pls", counts)


def solve_external_pareto(oracle, start, seed, budget, method, *, baseline_repair=None, seconds=None, cpu_probe=None):
    """Run author COMO or discrete pymoo against the common replay ledger."""
    ledger = _pareto_start(oracle, start, budget, seconds=seconds, cpu_probe=cpu_probe)
    layers = ledger.cap//2+1
    calls = 0

    def evaluate(layout, chip, edges):
        nonlocal calls
        calls += 1
        edges = set(edges)
        if len(edges) > ledger.cap or len(edges) % 2:
            raise ArithmeticError("The comparator emitted an invalid cyclic transition set")
        tick = process_time_ns() if ledger.pareto_cpu_probe else None
        mask = int(chip)
        for i in range(1, ledger.n):
            chip ^= i in edges
            mask = (mask << 1) | chip
        place = ledger.layouts[layout]
        if tick is not None:
            ledger.candidate_cpu += process_time_ns()-tick
            tick = process_time_ns()
        unseen = mask not in ledger.observed[place]
        if tick is not None:
            ledger.filter_cpu += process_time_ns()-tick
        if unseen:
            ledger.measure(place, mask, method)
        return ledger.observed[place][mask]/ledger.scale, len(edges)/ledger.cap

    if method == "como-catcmawm":
        from cmaes._comocatcmawm import COMOCatCMAwM

        optimizer = COMOCatCMAwM(x_space=[(0., 1.)]*ledger.n, z_space=[range(layers)],
                                c_space=[2, 2], reference_point=[1.1, 1.1], seed=seed)
        author_limit = 128*budget if baseline_repair is None else (1 if baseline_repair == "fixture" else 127*budget)
        rounds = 0
        while ledger.can_replay() and calls < author_limit:
            batch = []
            for sample in optimizer.ask_iter():
                if baseline_repair is not None and calls == author_limit:
                    break
                layout, chip = map(int, sample.c.argmax(axis=1))
                edges = np.argsort(sample.x, kind="stable")[:2*int(sample.z[0])]
                score = evaluate(layout, chip, edges)
                batch.append((sample, score))
                if not ledger.can_replay():
                    break
            if not batch or baseline_repair is not None and calls == author_limit and ledger.can_replay():
                break
            optimizer.tell(batch)
            rounds += 1
        if baseline_repair is not None:
            author_proposals = calls
            fallback_start = len(ledger.history)
            if ledger.can_replay():
                # Each even cyclic transition set, starting chip and layout
                # describes one schedule, so at most `budget` checks are needed.
                universe = ((layout, chip, edges) for k in range(0, ledger.cap+1, 2)
                            for edges in combinations(range(ledger.n), k)
                            for layout in range(len(ledger.layouts)) for chip in (0, 1))
                for layout, chip, edges in islice(universe, budget):
                    if not ledger.can_replay():
                        break
                    evaluate(layout, chip, edges)
            return _finish_pareto(ledger, method, {"external_proposals": calls, "external_rounds": rounds,
                "author_proposals": author_proposals, "completion_checks": calls-author_proposals,
                "completion_replays": len(ledger.history)-fallback_start})
    else:
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.algorithms.moo.sms import SMSEMOA
        from pymoo.core.problem import Problem
        from pymoo.core.repair import Repair
        from pymoo.operators.crossover.pntx import TwoPointCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation

        class CyclicRepair(Repair):
            def _do(self, problem, vectors, random_state=None, **kwargs):
                tick = process_time_ns() if ledger.pareto_cpu_probe else None
                rng = random_state if random_state is not None else sampling_rng
                for vector in vectors:
                    edges = np.flatnonzero(vector[2:])
                    valid = min(len(edges)-len(edges)%2, ledger.cap)
                    if valid < len(edges):
                        vector[2+rng.choice(edges, len(edges)-valid, replace=False)] = False
                if tick is not None:
                    ledger.filter_cpu += process_time_ns()-tick
                return vectors

        class PhysicalProblem(Problem):
            def _evaluate(self, vectors, out, *args, **kwargs):
                objectives = []
                for vector in vectors:
                    if not ledger.can_replay():
                        raise EvaluationBudgetReached
                    layout, chip = map(int, vector[:2])
                    objectives.append(evaluate(layout, chip, np.flatnonzero(vector[2:])))
                out["F"] = np.array(objectives)

        class EvaluationBudgetReached(Exception):
            pass

        class MeteredCrossover(TwoPointCrossover):
            def _do(self, *args, **kwargs):
                tick = process_time_ns()
                value = super()._do(*args, **kwargs)
                ledger.candidate_cpu += process_time_ns()-tick
                return value

        class MeteredMutation(BitflipMutation):
            def _do(self, *args, **kwargs):
                tick = process_time_ns()
                value = super()._do(*args, **kwargs)
                ledger.candidate_cpu += process_time_ns()-tick
                return value

        tick = process_time_ns() if ledger.pareto_cpu_probe else None
        population = 40
        weights = np.linspace(0, 1, population)
        sampling_rng = np.random.default_rng(seed)
        sampling = np.zeros((population, ledger.n+2), dtype=bool)
        sampling[:, :2] = sampling_rng.integers(2, size=(population, 2))
        for vector in sampling:
            vector[2+sampling_rng.choice(ledger.n, 2*int(sampling_rng.integers(layers)), replace=False)] = True
        for i, row in enumerate(ledger.history):
            layout, mask = _initial_node(row["candidate"], ledger.layouts, ledger.n)
            bits = [(mask >> j) & 1 for j in reversed(range(ledger.n))]
            sampling[i, :2] = ledger.layouts.index(layout), bits[0]
            sampling[i, 2:] = [bit != bits[j-1] for j, bit in enumerate(bits)]
        if tick is not None:
            ledger.candidate_cpu += process_time_ns()-tick
        crossover = MeteredCrossover if ledger.pareto_cpu_probe else TwoPointCrossover
        mutation = MeteredMutation if ledger.pareto_cpu_probe else BitflipMutation
        operators = {"sampling": sampling, "crossover": crossover(prob=.9),
                     "mutation": mutation(prob=1., prob_var=1/(ledger.n+2)), "repair": CyclicRepair()}
        if method == "moea-d":
            optimizer = MOEAD(np.column_stack((weights, 1-weights)), n_neighbors=10, **operators)
        else:
            optimizer = {"nsga-ii": NSGA2, "sms-emoa": SMSEMOA}[method](pop_size=population, **operators)
        optimizer.setup(PhysicalProblem(n_var=ledger.n+2, n_obj=2, xl=0., xu=1., vtype=bool),
                        termination=("n_eval", 128*budget), seed=seed)
        rounds = 0
        while ledger.can_replay() and optimizer.has_next():
            try:
                optimizer.next()
            except EvaluationBudgetReached:
                break
            rounds += 1
    return _finish_pareto(ledger, method, {"external_proposals": calls, "external_rounds": rounds})


def _finish_pareto(ledger, method, diagnostics):
    front, incumbent = [], inf
    points = ledger.objectives()
    layers = []
    for k, value in points:
        layers.append({"switches": k, "lower_ue": 0., "upper_ue": value})
        if value is not None and value < incumbent:
            place, elite = min(ledger.elites[k].items(), key=lambda item: (item[1][0], item[0], item[1][1]))
            front.append({"switches": k, "strain_ue": value, "candidate": _candidate(place, elite[1], ledger.n)})
            incumbent = value
    score_work = {"phase_scoring": ledger.phase_score_counts} if (
        ledger.phase_score is not None or ledger.uniform_projector is not None) else {}
    return {**_costs(ledger), **score_work, "method": method,
            "candidate": _candidate(*ledger.best, ledger.n),
            "best_ue": ledger.best_ue, "history": ledger.history, "layers": layers, "front": front,
            "hv_lower": ledger.hv, "hv_upper": 1.21,
            "termination": ("replay-budget" if len(ledger.history) == ledger.budget else
                            "layer-stalled" if ledger.has_cpu() else "cpu-budget"),
            "counts": {"replays_by_switch_layer": [ledger.by_layer[k] for k in ledger.levels], **diagnostics},
            "cpu_by_phase_ns": {"phase_proposals": ledger.proposal_ns},
            "phase_stencil": {"compiles": ledger.stencil.compiles, "reused": ledger.stencil.reused,
                              "ranks": ledger.stencil.ranks, "reused_ranks": ledger.stencil.reused_ranks}}


def _restricted_scopes(ledger, *, paired_intervals=False, exact_two=False, fast_two=False, direct_two=False,
                       sieve_work=None, refine_work=None, probe_replay=None, complement_layouts=None, batch_sieve_work=None,
                       batch_first=False, warm_batch=False):
    if not ledger.has_cpu():
        return _unprepared_restricted(ledger, exact_two=exact_two)
    masks = ledger.spans[2:] if exact_two else ledger.spans if ledger.oracle.cap >= 2 else ledger.spans[:2]
    frontier = batch_sieve_work is not None and "frontier_compactions" in batch_sieve_work
    if frontier:
        ledger.frontier_upper = inf
    clock = process_time_ns()
    vectors = None if fast_two else _policy_vectors(masks, ledger.shifts)
    ledger.prepare_cpu_since(clock)
    scope = "exact-two-switches" if exact_two else "at-most-two-switches"
    domains = []
    for layout in ledger.layouts:
        options = {}
        if complement_layouts is not None and not complement_layouts[layout]["fallback"]:
            options["complement_error"] = complement_layouts[layout]["error_ue"]
        domain = ledger.install(layout, scope, masks, vectors, fast_two=fast_two, direct_two=direct_two, **options)
        if frontier:
            domain.frontier_work = batch_sieve_work
            if "endpoint_update_calls" in batch_sieve_work:
                domain.endpoint_slots = np.arange(2*domain.n+1) % domain.n
        domains.append(domain)
    if sieve_work is not None and not warm_batch and ledger.can_replay():
        _sample_two_switch_lower(ledger, domains, sieve_work)
    for mask in (0, ledger.full):
        for layout in ledger.layouts:
            if ledger.can_replay() and mask not in ledger.observed[layout]:
                ledger.measure(layout, mask, "restricted-constant")
    # Retain both layout representatives for legacy scopes. Exact-two only
    # needs a global champion and a certified lower bound on both layouts.
    first_replay = len(ledger.history)
    pause_learning = batch_failed = False
    focused = batch_sieve_work is not None and "focused_witness_replays" in batch_sieve_work
    symmetric = []
    if batch_sieve_work is not None and "symmetry_first_layout" in batch_sieve_work:
        symmetric = [index for index, domain in enumerate(domains) if isinstance(domain, _ComplementTwoSwitchDomain)]
    preferred = symmetric[0] if len(symmetric) == 1 and len(domains) == 2 else None
    cut_replays = [] if focused and "replay_cut_replays" in batch_sieve_work else None
    spectrum_probe = (_TwoSwitchSpectrumProbe(ledger, batch_sieve_work)
                      if focused and "spectrum_probe_calls" in batch_sieve_work else None)
    short_positions = None
    if focused and "short_upper_trials" in batch_sieve_work:
        begin = process_time_ns()
        lengths = domains[0].ends-domains[0].starts
        short_positions = np.flatnonzero(np.minimum(lengths, ledger.n-lengths) <= 2)
        elapsed = process_time_ns()-begin
        batch_sieve_work["short_upper_cpu_ns"] += elapsed
        ledger.lower_bound_cpu += elapsed
    boundary_probe = None
    if focused and "boundary_probe_calls" in batch_sieve_work and isinstance(ledger.peak_replay, _FastPeakReplay):
        begin = process_time_ns()
        boundary_probe = _TwoSwitchBoundaryProbe(ledger, batch_sieve_work)
        elapsed = process_time_ns()-begin
        batch_sieve_work["boundary_probe_cpu_ns"] += elapsed
        ledger.lower_bound_cpu += elapsed
    while ledger.can_replay():
        if paired_intervals and len(ledger.history) == min(32, max(8, ledger.budget//3)):
            _try_pairs(ledger, *ledger.best)
        if not ledger.can_replay():
            break
        eligible = [(proposal[1], index, proposal[0]) for index, domain in enumerate(domains)
                    if (proposal := domain.next()) is not None]
        if not eligible or not ledger.can_replay():
            break
        lower, index, mask = min(eligible)
        symmetry_visit = reordered = False
        probed = False
        precomputed = None
        if exact_two:
            upper = min(domain.upper for domain in domains)
            if upper-lower <= _TOLERANCE_UE:
                break
            if ledger.deferred_transfers is not None and _flush_two_switch_transfers(ledger, domains[index].layout):
                continue
            if (batch_sieve_work is not None and not batch_failed and isfinite(upper)
                    and not batch_sieve_work.get("replay_cut_skipped_second")):
                calls = batch_sieve_work["batch_sieve_calls"]
                if (not calls or calls == 1 and batch_sieve_work["batch_sieve_applied_scopes"]
                        and len(ledger.history)-batch_sieve_work["batch_sieve_trigger_nfe"][0] >= _TWO_SWITCH_BATCH_REPLAYS):
                    if calls == 1 and cut_replays is not None:
                        _apply_replayed_two_switch_cuts(ledger, domains, cut_replays, upper, batch_sieve_work)
                        remaining = sum(np.count_nonzero(domain.pending & (upper-domain.lower > _TOLERANCE_UE))
                                        for domain in domains)
                        batch_sieve_work["replay_cut_candidates_left"] = remaining
                        if remaining <= 4:
                            batch_sieve_work["replay_cut_skipped_second"] = True
                            batch_sieve_work["batch_first_resumes"] += int(pause_learning)
                            pause_learning = False
                            continue
                    previous_fallbacks = batch_sieve_work["batch_sieve_fallbacks"] if batch_first else 0
                    upper_candidates = [] if calls == 0 and "sampled_upper_nominations" in batch_sieve_work else None
                    if ledger.deferred_transfers is not None:
                        for domain in domains:
                            competing = domain.next()
                            if competing is not None and upper-competing[1] > _TOLERANCE_UE:
                                _flush_two_switch_transfers(ledger, domain.layout)
                    _batch_sample_two_switch_lower(ledger, domains, upper, batch_sieve_work,
                                                   active_samples=None if spectrum_probe is None else spectrum_probe.scopes,
                                                   upper_candidates=upper_candidates)
                    if batch_first:
                        batch_failed = batch_sieve_work["batch_sieve_fallbacks"] > previous_fallbacks
                        batch_sieve_work["batch_first_guard_failures"] += int(batch_failed)
                        if warm_batch and calls == 0 and (batch_failed or not batch_sieve_work["batch_sieve_applied_scopes"]):
                            _restore_warm_two_switch(ledger, domains, batch_sieve_work)
                            batch_failed = True
                        pause = not batch_failed and calls == 0 and bool(batch_sieve_work["batch_sieve_applied_scopes"])
                        batch_sieve_work["batch_first_pauses"] += int(pause and not pause_learning)
                        batch_sieve_work["batch_first_resumes"] += int(pause_learning and not pause)
                        pause_learning = pause
                        if pause and upper_candidates is not None:
                            _replay_sampled_upper_candidates(ledger, upper_candidates, batch_sieve_work)
                    continue
            if (batch_sieve_work is not None and not batch_failed and isfinite(upper)
                    and batch_sieve_work["batch_sieve_applied_scopes"] and domains[index].upper > upper+_TOLERANCE_UE
                    and batch_sieve_work.get("competing_grid_calls") == 0
                    and _sweep_competing_two_switch_grid(ledger, (domains[index],), upper, batch_sieve_work)):
                continue
            if (refine_work is not None and isfinite(upper)
                    and (batch_sieve_work is None or batch_failed or not batch_sieve_work["batch_sieve_applied_scopes"])):
                refined = refine_work["refine_triggers"]
                if (refined < len(_TWO_SWITCH_REFINE_REPLAYS)
                        and len(ledger.history)-first_replay >= _TWO_SWITCH_REFINE_REPLAYS[refined]):
                    _refine_two_switch_lower(ledger, domains, upper, refine_work)
                    continue
            if probe_replay is not None and isfinite(upper) and refine_work["probe_calls"] < _TWO_SWITCH_PROBE_LIMIT:
                probed = True
                lower, pruned = _probe_two_switch_lower(ledger, domains[index], mask, lower, upper, probe_replay, refine_work)
                if pruned:
                    continue
            if spectrum_probe is not None and not batch_failed and batch_sieve_work["batch_sieve_calls"] == 2:
                if spectrum_probe.refine(domains[index], mask, upper):
                    continue
            if boundary_probe is not None and not batch_failed and batch_sieve_work["batch_sieve_calls"] == 2:
                rejected, precomputed = boundary_probe.evaluate(domains[index], mask, upper)
                if rejected:
                    continue
            if preferred is not None and pause_learning:
                favored = next((item for item in eligible if item[1] == preferred), None)
                if favored is None or upper-favored[0] <= _TOLERANCE_UE:
                    preferred = None
                else:
                    reordered = index != preferred
                    lower, index, mask = favored
                    symmetry_visit = True
            if focused and not batch_failed and batch_sieve_work["batch_sieve_applied_scopes"]:
                clock = process_time_ns()
                narrow = len(ledger.history)-first_replay < 24
                for domain in domains:
                    # A certified cutoff at a real incumbent stays valid
                    # when later replays lower the incumbent.
                    if frontier:
                        batch_sieve_work["focused_witness_global_prunes"] += domain.global_cut(upper)
                    else:
                        lower_values = domain.discounted(domain.lower) if isinstance(domain, _ComplementTwoSwitchDomain) else domain.lower
                        cut = domain.pending & (upper-lower_values <= _TOLERANCE_UE)
                        domain.pending[cut] = False
                        batch_sieve_work["focused_witness_global_prunes"] += int(np.count_nonzero(cut))
                    ledger.banks[domain.layout].two_switch_rows.witness_limit = 2 if narrow else _ROWS_PER_REPLAY
                if frontier:
                    ledger.frontier_upper = upper
                batch_sieve_work["focused_witness_replays"] += int(narrow)
                ledger.lower_bound_cpu += process_time_ns()-clock
        short_trial = False
        if pause_learning and short_positions is not None and batch_sieve_work["short_upper_trials"] < 4:
            begin = process_time_ns()
            priority = []
            for i, domain in enumerate(domains):
                positions = short_positions[domain.pending[short_positions]]
                if len(positions):
                    values = domain.lower[positions]
                    if isinstance(domain, _ComplementTwoSwitchDomain):
                        values = domain.discounted(values)
                    choice = int(values.argmin())
                    if upper-values[choice] > _TOLERANCE_UE:
                        priority.append((float(values[choice]), i, int(domain.masks[positions[choice]])))
            if priority:
                lower, index, mask = min(priority)
                short_trial = True
                batch_sieve_work["short_upper_trials"] += 1
            elapsed = process_time_ns()-begin
            batch_sieve_work["short_upper_cpu_ns"] += elapsed
            ledger.lower_bound_cpu += elapsed
        if pause_learning:
            layout = domains[index].layout
            observation = ledger.measure(layout, mask, "restricted-pending", lower, learn_below=upper)
            improved = ledger.history[-1]["strain_ue"] < upper
            if symmetry_visit:
                if not batch_sieve_work["symmetry_first_replays"]:
                    batch_sieve_work["symmetry_first_layout"] = layout
                    batch_sieve_work["symmetry_first_start_ue"] = upper
                batch_sieve_work["symmetry_first_replays"] += 1
                batch_sieve_work["symmetry_first_reordered"] += int(reordered)
                batch_sieve_work["symmetry_first_refreshes"] += int(improved)
                batch_sieve_work["symmetry_first_best_ue"] = min(upper, ledger.history[-1]["strain_ue"])
            if short_trial:
                batch_sieve_work["short_upper_improvements"] += int(improved)
            key = "batch_first_witness_improvement_replays" if improved else "batch_first_witness_deferred_replays"
            batch_sieve_work[key] += 1
            domain = domains[index]
            if (not improved and "adverse_attempts_by_layout" in batch_sieve_work
                    and not isinstance(domain, _ComplementTwoSwitchDomain)
                    and domain.upper > upper+_TOLERANCE_UE
                    and batch_sieve_work["adverse_attempts_by_layout"].get(layout, 0) < 2):
                _cut_adverse_two_switch_frontier(ledger, domain, observation, upper, batch_sieve_work)
            if cut_replays is not None and not improved:
                cut_replays.append((layout, ledger.history[-1]["strain_ue"], lower, *observation))
                batch_sieve_work["replay_cut_replays"] += 1
        else:
            if precomputed is None:
                ledger.measure(domains[index].layout, mask, "restricted-pending", lower)
            else:
                ledger.measure(domains[index].layout, mask, "restricted-pending", lower, precomputed=precomputed)
            if batch_first:
                batch_sieve_work["batch_first_witness_normal_replays"] += 1
        if batch_first:
            batch_sieve_work["batch_first_replays"] += 1
        if probed:
            refine_work["probe_replayed"] += 1
    evidence = [domain.evidence() for domain in domains]
    ledger.domains.clear()
    return evidence


def _initial_denominator(ledger):
    masks = ledger.n*(ledger.n-1)+2 if ledger.oracle.cap >= 2 else 2
    return masks*len(ledger.layouts)


def _unprepared_restricted(ledger, *, exact_two=False):
    """Retain any measured upper bounds when CPU expires during preparation."""
    scope = "exact-two-switches" if exact_two else "at-most-two-switches"
    denominator = ledger.n*(ledger.n-1) if exact_two else _initial_denominator(ledger)//len(ledger.layouts)
    allowed = (2,) if exact_two else (0, 2)
    evidence = []
    for layout in ledger.layouts:
        known = {mask: value for mask, value in ledger.observed[layout].items() if _switch_count(mask, ledger.n) in allowed}
        champion = min(known, key=known.get) if known else None
        upper = known[champion] if champion is not None else None
        lower = upper if len(known) == denominator else 0.
        gap = upper-lower if upper is not None else None
        closed = gap is not None and gap <= _TOLERANCE_UE
        evidence.append({
            "layout": layout, "scope": scope, "center": None,
            "candidate": _candidate(layout, champion, ledger.n) if champion is not None else None,
            "lower_ue": lower, "upper_ue": upper, "gap_ue": gap, "closed": closed,
            "denominator": denominator, "replayed_in_domain": len(known), "pending": 0 if closed else denominator-len(known),
            "rows_applied": 0, "pending_candidate_row_pairs": 0, "matrix_candidate_row_pairs": 0, "tightened_candidates": 0,
        })
    return evidence


def _escape(ledger, seeds, layout, rng, centers):
    for _ in range(_ESCAPE_ATTEMPTS):
        mask = seeds.random_policy(rng)
        canonical = min(mask, mask ^ ledger.full)
        if canonical not in centers and mask not in ledger.observed[layout]:
            return mask
    return None


class _JumpIntervalRank:
    """Rank fixed cyclic intervals with reusable scratch and time-contiguous rows."""

    def __init__(self, n, starts, ends, cap):
        self.n, self.cap = n, cap
        self.starts = np.asarray(starts, dtype=np.intp)
        self.ends = np.asarray(ends, dtype=np.intp)
        self.stops = self.ends % n
        self.groups = []
        # The jump grid repeats the same sorted widths at every start. Each
        # arithmetic run of widths is a view into the original time axis.
        count, remainder = divmod(len(self.starts), n)
        widths = self.ends[:count]
        if (not count or remainder or widths[0] < 1 or widths[-1] > n or np.any(np.diff(widths) <= 0)
                or not np.array_equal(self.starts, np.repeat(np.arange(n), count))
                or not np.array_equal(self.ends-self.starts, np.tile(widths, n))):
            return
        extent = int(self.ends[-1])
        self.long = np.empty((3, 24, extent+1))
        self.long[:2, :, 0] = 0.
        self.short = np.empty((3, 24, n))
        self.work = np.empty((2, 4, 24, n))
        self.lower = np.empty((count, n))
        windows = np.lib.stride_tricks.sliding_window_view(self.long, n, axis=2)
        windows = windows.transpose(0, 2, 1, 3)
        i = 0
        while i < count:
            step = widths[i+1]-widths[i] if i+1 < count else 1
            j = i+1
            while j < min(i+4, count) and widths[j]-widths[j-1] == step:
                j += 1
            task, edge, exit_edge = windows[:, widths[i]:widths[j-1]+1:step]
            self.groups.append((task, edge, exit_edge, self.lower[i:j]))
            i = j

    def _leading(self, values, visited=None):
        # Keep every boundary tie, in the original grid order, before the
        # stable sort. Discarded scores remain available for an exact refill.
        if visited is not None:
            # A new witness order changes all scores, but a measured interval
            # at this exact layout and centre remains measured forever.
            start = process_time_ns()
            values = np.where(visited, np.inf, values)
            tick = process_time_ns()
            self.timing["mask_ns"] += tick-start
        elif getattr(self,"time_first",False):
            tick = process_time_ns()
        cut = np.partition(values, 255)[255] if len(values)>256 else np.inf
        partial = np.isfinite(cut)
        first = np.flatnonzero(values <= cut if partial else np.isfinite(values))
        if visited is not None or getattr(self,"time_first",False):
            split = process_time_ns()
            self.timing["partition_ns"] += split-tick
        order = first[np.argsort(values[first], kind="stable")][::-1].tolist()
        if visited is not None or getattr(self,"time_first",False):
            self.timing["sort_ns"] += process_time_ns()-split
        return [order, values if partial and len(first) < len(values) else None]

    def __call__(self, rows, source, leading=False, visited=None):
        n, size = self.n, len(rows)
        bits = source[1:n+1].astype(np.int8)
        if not self.groups or size > 24:
            center = int.from_bytes(np.packbits(bits).tobytes(), "big") >> (-n % 8)
            base, delta, current, changes = _interval_deltas(
                rows, center, n, self.starts, self.ends, np.arange(n, dtype=np.uint64)[::-1])
            lower = np.abs(base[:, None]+delta).max(axis=0)
            legal = current+changes <= self.cap
        else:
            rise = source[n+1:2*n+1].astype(bool)
            fall = source[2*n+1:].astype(bool)
            moved = rise | fall
            zeros, ones = (bits == 0) & ~moved, (bits == 1) & ~moved
            task, up, down = rows[:, 1:n+1], rows[:, n+1:2*n+1], rows[:, 2*n+1:]
            task_sum, edge_sum, exit_edge = self.long[:, :size]
            original, enter, temp = self.short[:, :size]
            reverse = edge_sum[:, 1:n+1]
            for out, positive, negative in ((original, rise, fall), (reverse, fall, rise),
                                             (enter, zeros, ones), (exit_edge[:, :n], ones, zeros)):
                np.multiply(up, positive, out=out)
                np.multiply(down, negative, out=temp)
                out += temp
            base = rows[:, 0] + task @ bits + original.sum(axis=1)
            reverse -= original
            enter -= original
            exit_edge[:, :n] -= original
            np.multiply(task, 1-2*bits, out=task_sum[:, 1:n+1])
            # Continue each scan in the original order only to the last
            # endpoint. Adding a period total to a prefix would round twice.
            for prefix in (task_sum, edge_sum):
                values = prefix[:, 1:]
                values[:, n:] = values[:, :values.shape[1]-n]
                np.cumsum(values, axis=1, out=values)
            exit_edge[:, n:] = exit_edge[:, :exit_edge.shape[1]-n]
            for task_end, edge_end, leave, result in self.groups:
                delta, other = self.work[:, :len(result), :size]
                np.subtract(task_end[:, :size], task_sum[:, :n], out=delta)
                np.subtract(edge_end[:, :size], edge_sum[:, 1:n+1], out=other)
                delta += other
                np.add(enter, leave[:, :size], out=other)
                delta += other
                np.add(base[:, None], delta, out=delta)
                np.abs(delta, out=delta)
                np.max(delta, axis=1, out=result)
            # The caller owns a persistent rank snapshot, never a scratch view.
            lower = self.lower.T.flatten()
            current = int(moved.sum())
            if current+2 <= self.cap:
                if leading:
                    return lower, self._leading(lower,visited)
                return lower, np.argsort(lower, kind="stable")[::-1].tolist()
            change = 1-2*moved.astype(np.int8)
            legal = current+(change[self.starts]+change[self.stops]) <= self.cap
        scores = np.where(legal, lower, np.inf)
        if leading:
            return lower, self._leading(scores,visited)
        order = np.argsort(scores, kind="stable")
        return lower, order[legal[order]][::-1].tolist()


def _interval_deltas(rows, center, n, starts, ends, shifts):
    bits = (np.asarray(_design(None, center, n)[1:], dtype=np.int8) if n > 64 else
            ((np.uint64(center) >> shifts) & np.uint64(1)).astype(np.int8))
    previous = np.roll(bits, 1)
    moved = bits != previous
    task, up, down = rows[:, 1:n+1], rows[:, n+1:2*n+1], rows[:, 2*n+1:]
    original = up*(bits > previous) + down*(bits < previous)
    reversed_edges = up*(bits < previous) + down*(bits > previous)
    enter_edges = up*((1-bits) > previous) + down*((1-bits) < previous)
    exit_edges = up*(bits > (1-previous)) + down*(bits < (1-previous))

    def doubled_prefix(values):
        return np.column_stack((np.zeros(len(rows)), np.cumsum(np.tile(values, (1, 2)), axis=1)))

    task_sum = doubled_prefix(task*(1-2*bits))
    edge_sum = doubled_prefix(reversed_edges-original)
    stops = ends % n
    delta = task_sum[:, ends]-task_sum[:, starts]
    delta += edge_sum[:, ends]-edge_sum[:, starts+1]
    delta += (enter_edges-original)[:, starts] + (exit_edges-original)[:, stops]
    switch_delta = (1-2*moved[starts].astype(np.int8)) + (1-2*moved[stops].astype(np.int8))
    baseline = rows[:, 0] + task @ bits + original.sum(axis=1)
    return baseline, delta, int(moved.sum()), switch_delta


def _pair_floor(values):
    return np.maximum(np.nextafter(values-2*_AFFINE_PADDING_UE, -inf), 0.)


def _stable_first_four(values):
    positions = (np.flatnonzero(values <= np.partition(values, 3)[3]) if len(values) > 4
                 else np.arange(len(values)))
    return positions[np.argsort(values[positions], kind="stable")[:4]]


def _compact_pair_ranks(ledger, anchor, deltas, eligible, limit, score_cut=None):
    """Keep the stable full-row top four using certified subset floors."""
    ledger.pair_columns += len(eligible)
    if not len(eligible):
        return []
    if ledger.pair_ablation != "six-witness" and len(anchor) > 6 and len(eligible) > 4:
        if ledger.pair_ablation_work is not None:
            ledger.pair_ablation_work["six_witness_filters"] += 1
        strongest = np.argsort(-np.abs(anchor), kind="stable")[:6]
        floor = _pair_floor(np.abs(anchor[strongest, None]+deltas[np.ix_(strongest, eligible)]).max(axis=0))
        admissible = floor < limit if score_cut is None else score_cut(floor)
        if np.count_nonzero(admissible) > 4:
            # Four complete scores bound the fourth exact rank from above.
            # Keep equality to preserve the original order of tied columns.
            sample = eligible[_stable_first_four(floor)]
            fourth_upper = _pair_floor(np.abs(anchor[:, None]+deltas[:, sample]).max(axis=0)).max()
            ledger.pair_full_columns += len(sample)
            admissible &= floor <= fourth_upper
        eligible = eligible[admissible]
    lower = _pair_floor(np.abs(anchor[:, None]+deltas[:, eligible]).max(axis=0))
    ledger.pair_full_columns += len(eligible)
    keep = _stable_first_four(lower)
    return zip(eligible[keep], lower[keep], strict=True)


def _pair_seen_masks(ledger, layout, observed, compact):
    work = ledger.pair_ablation_work
    if not compact or work is None or ledger.pair_ablation == "sort-reuse":
        masks = np.fromiter(observed, dtype=np.uint64)
        if compact:
            masks.sort()
            if work is not None:
                work["full_sorts"] += 1
        return masks
    previous = ledger.pair_sorted.get(layout)
    if previous is None:
        masks = np.fromiter(observed, dtype=np.uint64)
        masks.sort()
        work["full_sorts"] += 1
    elif len(previous) == len(observed):
        work["cache_reuses"] += 1
        return previous
    else:
        # The measurement ledger only appends distinct masks, preserving their insertion order.
        tail = np.fromiter(islice(observed, len(previous), None), dtype=np.uint64)
        tail.sort()
        masks = np.empty(len(observed), dtype=np.uint64)
        masks[np.arange(len(previous))+np.searchsorted(tail, previous)] = previous
        masks[np.arange(len(tail))+np.searchsorted(previous, tail)] = tail
        work["incremental_sorts"] += 1
    ledger.pair_sorted[layout] = masks
    return masks


def _paired_proposals(ledger, layout, center, *, exact_k=None):
    bank = ledger.banks[layout].rows
    if not bank or ledger.n < 4:
        return []
    count = ledger.n
    spans = ledger.spans[2:]
    starts = np.repeat(np.arange(count), count-1)
    ends = starts + np.tile(np.arange(1, count), count)
    rows = tuple(bank.values())
    active_count = 0
    if ledger.active_pairs is not None:
        model = ledger.banks[layout].model
        active = ledger.active_pairs[layout, center]
        local = tuple(model.mappings[b] @ model.port_difference((corner, first, last))
                      for b, corner, first, last in active)
        active_count = len(local)
        rows = (*local, *rows)
    rows = np.stack(rows)
    base, deltas, switches, changes = _interval_deltas(rows, center, count, starts, ends, ledger.shifts)
    single_scores = np.abs(base[:, None]+deltas).max(axis=0)
    partners = list(np.argsort(single_scores, kind="stable")[:8])
    witnesses = range(active_count) if active_count else np.argsort(-np.abs(base), kind="stable")[:6]
    for row in witnesses:
        direction = 1 if base[row] >= 0 else -1
        partners.extend(np.argsort(direction*deltas[row], kind="stable")[:3])

    observed = ledger.observed[layout]
    limit = observed[center] + _AFFINE_PADDING_UE
    compare = ledger.score_compare
    score_cut = None if compare is None else lambda lower: compare.offset_cut(
        layout, center, lower, _AFFINE_PADDING_UE, "pair-proposals")
    compact = ledger.compact_pairs and not active_count
    seen = _pair_seen_masks(ledger, layout, observed, compact)
    ranked = {}
    for partner in dict.fromkeys(partners):
        if not ledger.has_cpu():
            break
        span = int(spans[partner])
        left = ((span << 1) | (span >> (count-1))) & ledger.full
        right = (span >> 1) | ((span & 1) << (count-1))
        migrations = switches+changes[partner]+changes
        admissible = migrations <= ledger.oracle.cap if exact_k is None else migrations == exact_k
        eligible = np.flatnonzero(((spans & np.uint64(span | left | right)) == 0) & admissible)
        if not len(eligible):
            continue
        masks = np.uint64(center ^ span) ^ spans[eligible]
        if compact:
            positions = np.searchsorted(seen, masks)
            fresh = (positions == len(seen)) | (seen[np.minimum(positions, len(seen)-1)] != masks)
            anchor = base + deltas[:, partner]
            for column, lower in _compact_pair_ranks(ledger, anchor, deltas, eligible[fresh], limit, score_cut):
                if (lower < limit if score_cut is None else score_cut(lower)):
                    ranked[int(np.uint64(center ^ span) ^ spans[column])] = float(lower), float(lower)
            continue
        fresh = ~np.isin(masks, seen)
        combined = np.abs((base+deltas[:, partner])[:, None]+deltas[:, eligible[fresh]])
        values = combined.max(axis=0)
        masks = masks[fresh]
        # The one-task gaps keep the two sets of changed transition edges
        # disjoint. Each pair's waveform and switch changes therefore add.
        lower = np.maximum(np.nextafter(values-2*_AFFINE_PADDING_UE, -inf), 0.)
        priority = (combined[:active_count].max(axis=0) if active_count else lower)
        ledger.pair_columns += len(masks)
        ledger.pair_full_columns += len(masks)
        for index in np.argsort(priority, kind="stable")[:4]:
            if (lower[index] < limit if score_cut is None else score_cut(lower[index])):
                ranked[int(masks[index])] = float(priority[index]), float(lower[index])
    return [(lower, mask) for _, lower, mask in sorted((rank, lower, mask)
                                                       for mask, (rank, lower) in ranked.items())[:3]]


def _try_pairs(ledger, layout, center, *, exact_k=None):
    clock = process_time_ns()
    anchor = center
    paired = _paired_proposals(ledger, layout, center, exact_k=exact_k)
    elapsed = process_time_ns()-clock
    ledger.lower_bound_cpu += elapsed
    ledger.paired_proposal_cpu += elapsed
    observed = ledger.observed[layout]
    compare = ledger.score_compare
    for lower, mask in paired:
        if not ledger.can_replay():
            break
        eligible = (lower < observed[center]+_AFFINE_PADDING_UE if compare is None else
                    compare.offset_cut(layout, center, lower, _AFFINE_PADDING_UE, "pair-replay-cut"))
        if eligible:
            ledger.measure(layout, mask, "paired-interval", lower, center=anchor)
            ledger.paired_candidates.add(ledger.history[-1]["candidate"])
            improved = (observed[mask] < observed[center] if compare is None else
                        compare.less((layout, mask), (layout, center), "pair-center"))
            if improved:
                ledger.paired_improvements += 1
                center = mask
    return center


def _mip_escape(ledger, layout, center, work, *, exact_k=None, diversity=None, free_count=20, time_limit=.12):
    from warnings import catch_warnings, filterwarnings

    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    begin = process_time_ns()
    n = ledger.n
    current = np.asarray([(center >> (n-1-i)) & 1 for i in range(n)])
    witness_rows = np.asarray(list(ledger.banks[layout].rows.values()))
    if not len(witness_rows):
        return center
    features = np.r_[1., schedule_vector(_design(layout, center, n)[1:])]
    order = np.argsort(-np.abs(witness_rows@features), kind="stable")[:24]
    active = witness_rows[order]
    strength = np.abs(active[:, 1:]).reshape(-1, 3, n).sum(axis=0)
    sensitivity = strength[0]+strength[1:].sum(axis=0)+np.roll(strength[1:].sum(axis=0), -1)
    rank = np.argsort(-sensitivity, kind="stable")
    free = (rank[:free_count] if diversity is None else
            np.r_[rank[:12], diversity.sample(rank[12:36].tolist(), free_count-12)])
    low, high = np.r_[current, np.zeros(2*n+1)], np.r_[current, np.ones(2*n), np.inf]
    low[free], high[free] = 0., 1.
    coefficients, lb, ub = [], [], []

    def add(items, a=-np.inf, b=np.inf):
        row = np.zeros(3*n+1)
        for index, value in items:
            row[index] += value
        coefficients.append(row)
        lb.append(a)
        ub.append(b)

    for i in range(n):
        prev, up, down = (i-1) % n, n+i, 2*n+i
        add(((up, 1.), (down, -1.), (i, -1.), (prev, 1.)), 0., 0.)
        add(((up, 1.), (i, -1.)), b=0.)
        add(((up, 1.), (prev, 1.)), b=1.)
        add(((down, 1.), (prev, -1.)), b=0.)
        add(((down, 1.), (i, 1.)), b=1.)
    add(((i, 1.) for i in range(n, 3*n)), a=-np.inf if exact_k is None else exact_k,
        b=ledger.oracle.cap if exact_k is None else exact_k)
    for source in active:
        for sign in (-1, 1):
            add([*((i, sign*value) for i, value in enumerate(source[1:])), (3*n, -1.)], b=-sign*source[0])

    def exclude(mask):
        bits = [(mask >> (n-1-int(i))) & 1 for i in free]
        add(((i, 1-2*x) for i, x in zip(free, bits, strict=True)), a=1-sum(bits))

    exclude(center)
    initial = center
    objective = np.zeros(3*n+1)
    objective[-1] = 1.
    integrality = np.r_[np.ones(n), np.zeros(2*n+1)]
    for _ in range(2):
        if not ledger.can_replay() or work["calls"] >= 28:
            break
        work["calls"] += 1
        with catch_warnings():
            filterwarnings("ignore", message="Unrecognized options detected:.*")
            result = milp(objective, integrality=integrality, bounds=Bounds(low, high),
                          constraints=LinearConstraint(csc_matrix(coefficients), lb, ub),
                          options={"time_limit": time_limit, "mip_rel_gap": 0., "threads": 1})
        work["optimal_subproblems"] += int(result.status == 0)
        if result.x is None:
            continue
        values = np.rint(result.x[:n]).astype(int)
        mask = int("".join(map(str, values)), 2)
        migrations = _switch_count(mask, n)
        if (np.max(abs(result.x[:n]-values)) > 1e-5 or not np.all(values >= low[:n]) or not np.all(values <= high[:n])
                or migrations > ledger.oracle.cap or exact_k is not None and migrations != exact_k):
            raise ArithmeticError("The local MIP proposed an infeasible cyclic assignment")
        exclude(mask)
        if mask in ledger.observed[layout]:
            work["duplicates"] += 1
            continue
        ledger.measure(layout, mask, "active-task-mip", center=initial)
        work["replays"] += 1
        if ledger.observed[layout][mask] < ledger.observed[layout][center]:
            center = mask
            work["improvements"] += 1
        # The true replay supplies refreshed cuts for a second separated solution.
        for source in list(ledger.banks[layout].rows.values())[-4:]:
            for sign in (-1, 1):
                add([*((i, sign*value) for i, value in enumerate(source[1:])), (3*n, -1.)], b=-sign*source[0])
    work["total_cpu_ns"] += process_time_ns()-begin
    return center


def _neighborhoods(ledger, seed, *, paired_intervals=False, center_cap=None, indexed_centers=True, escape=None,
                   stalled_pairs=None, mip_work=None, diverse_mip=False, layer_pairs=None):
    from heapq import heapify, heappop, heappush

    rng = Random(seed)
    generator = _Neighborhood(ledger.n, ledger.oracle.cap, ledger.layouts)
    centers = {layout: set() for layout in ledger.layouts}
    layouts = (ledger.best[0], next(name for name in ledger.layouts if name != ledger.best[0]))
    queues = None
    if indexed_centers and center_cap is not None and not paired_intervals and isinstance(ledger, _ParetoLedger):
        # Capped Pareto passes add one measured policy at a time. Maintain the
        # same (measured strain, mask) order without rescanning the shared ledger.
        queues = {layout: [(score, mask) for mask, score in ledger.observed[layout].items()
                           if _switch_count(mask, ledger.n) <= center_cap] for layout in layouts}
        for queue in queues.values():
            heapify(queue)
    rounds, evidence, exhausted = 0, [], set()
    restarts = {}
    next_pair_probe = len(ledger.history)+256
    next_mip_probe, mip_best = len(ledger.history)+512, ledger.best_ue
    mip_rng = Random(seed ^ 0x2510) if diverse_mip else None
    pair_layouts = set()
    while ledger.can_replay() and len(exhausted) != len(layouts):
        layout = layouts[rounds % len(layouts)]
        rounds += 1
        if layout in exhausted:
            continue
        observed = ledger.observed[layout]
        if layout in restarts:
            center = restarts.pop(layout)
        elif queues is None:
            unused = (mask for mask in observed if min(mask, mask ^ ledger.full) not in centers[layout]
                      and (center_cap is None or _switch_count(mask, ledger.n) <= center_cap))
            center = ledger.select_center(layout, unused)
        else:
            queue = queues[layout]
            center = None
            while queue:
                score, mask = heappop(queue)
                if min(mask, mask ^ ledger.full) not in centers[layout]:
                    center = mask
                    if (ledger.prefix_enabled or ledger.fft_variant is not None) and queue and queue[0][0] <= score+_SCAN_TIE_UE:
                        ties = [(ledger.scan_exact_score(layout, mask), mask)]
                        while queue and queue[0][0] <= score+_SCAN_TIE_UE:
                            _, alternate = heappop(queue)
                            if min(alternate, alternate ^ ledger.full) not in centers[layout]:
                                ties.append((ledger.scan_exact_score(layout, alternate), alternate))
                        ties.sort()
                        center = ties[0][1]
                        for item in ties[1:]:
                            heappush(queue, item)
                    break
        if center is None:
            center = _escape(ledger, generator, layout, rng, centers[layout])
            if center is None:
                exhausted.add(layout)
                continue
            if not ledger.can_replay():
                break
            ledger.measure(layout, center, "escape")
        centers[layout].add(min(center, center ^ ledger.full))
        if not ledger.can_replay():
            break
        if layer_pairs is not None and layout not in pair_layouts:
            pair_layouts.add(layout)
            state = ledger.elites[center_cap].get(layout)
            anchor = state[1] if state is not None else center
            before = len(ledger.history)
            winner = _try_pairs(ledger, layout, anchor, exact_k=center_cap)
            work = layer_pairs.setdefault(center_cap, [0, 0, 0])
            work[0] += 1
            work[1] += len(ledger.history)-before
            work[2] += winner != anchor
            if queues is not None:
                for row in ledger.history[before:]:
                    _, mask = _initial_node(row["candidate"], ledger.layouts, ledger.n)
                    heappush(queues[layout], (ledger.observed[layout][mask], mask))
            if winner != anchor and min(winner, winner ^ ledger.full) not in centers[layout]:
                restarts[layout] = winner
        if paired_intervals:
            center = _try_pairs(ledger, layout, center)
            centers[layout].add(min(center, center ^ ledger.full))
        if not ledger.can_replay():
            break
        clock = process_time_ns()
        masks = ledger.candidates_for_center(center)
        lazy_vectors = (ledger.interval_bounds is not None or ledger.lookup_work is not None
                        or ledger.active_column_work is not None)
        vectors = None if lazy_vectors else _policy_vectors(masks, ledger.shifts)
        ledger.prepare_cpu_since(clock)
        if ledger.pareto_cpu_probe:
            ledger.candidate_cpu += process_time_ns()-clock
        scope = ledger.install(layout, "champion-xor-cyclic-interval", masks, vectors, center)
        prior_best = ledger.best_ue
        while ledger.can_replay() and (proposal := scope.next()) is not None:
            if not ledger.can_replay():
                break
            mask, lower = proposal
            ledger.measure(layout, mask, "neighborhood-pending", lower)
            if queues is not None and _switch_count(mask, ledger.n) <= center_cap:
                heappush(queues[layout], (observed[mask], mask))
        closure = scope.evidence()
        evidence.append(closure)
        if ledger.audit_bound_scopes:
            ledger.record_bound_scope(closure)
        del ledger.domains[layout], scope, vectors
        if stalled_pairs is not None and ledger.best_ue < prior_best:
            next_pair_probe = len(ledger.history)+256
        if (stalled_pairs is not None and closure["closed"] and ledger.can_replay()
                and len(ledger.history) >= next_pair_probe and closure["upper_ue"] >= observed[center]):
            before = len(ledger.history)
            next_pair_probe = before+256
            restart = _try_pairs(ledger, layout, center)
            stalled_pairs["triggers"] += 1
            stalled_pairs["replays"] += len(ledger.history)-before
            stalled_pairs["improvements"] += restart != center
            if min(restart, restart ^ ledger.full) not in centers[layout]:
                restarts[layout] = restart
        if escape is not None and closure["closed"] and ledger.can_replay():
            restart = escape.run(ledger, layout, center, centers[layout])
            if restart is not None and min(restart, restart ^ ledger.full) not in centers[layout]:
                restarts[layout] = restart
        if mip_work is not None and ledger.best_ue < mip_best:
            mip_best, next_mip_probe = ledger.best_ue, len(ledger.history)+512
        if (mip_work is not None and len(ledger.history) >= next_mip_probe and mip_work["calls"] < 28
                and mip_work["total_cpu_ns"] < 6_000_000_000 and ledger.can_replay()):
            location, winner = ledger.best
            if diverse_mip and mip_work["calls"] % 4 >= 2:
                other = next(name for name in ledger.layouts if name != location)
                if ledger.observed[other]:
                    location = other
                    winner = min(ledger.observed[other], key=lambda mask: (ledger.observed[other][mask], mask))
            before = ledger.best_ue
            restart = _mip_escape(ledger, location, winner, mip_work, diversity=mip_rng)
            mip_work["global_improvements"] += ledger.best_ue < before
            next_mip_probe = len(ledger.history)+512
            if restart != winner:
                restarts[location] = restart
    return evidence


def _validate(oracle, seconds, *, max_tasks=64):
    n = len(oracle.trace["releases_ms"])
    if (len(oracle.kernels) != 2 or len(oracle.mappings) != 25 or not 2 <= n <= max_tasks or oracle.cap < 0
            or seconds is not None and (not isfinite(seconds) or seconds <= 0)):
        raise ValueError("Expected two layouts, 25 boundaries and a valid ring CPU budget")


def _costs(ledger):
    costs = {"unique_replays": len(ledger.history), "cpu_ns": process_time_ns()-ledger.begin,
            "elapsed_ns": monotonic_ns()-ledger.wall_start, "replays_by_move": dict(ledger.sources),
            "preparation_cpu_ns": ledger.preparation_cpu, "full_replay_cpu_ns": ledger.replay_cpu,
            "witness_cpu_ns": ledger.witness_cpu, "lower_bound_cpu_ns": ledger.lower_bound_cpu,
            "paired_proposal_cpu_ns": ledger.paired_proposal_cpu, "pair_columns": ledger.pair_columns,
            "pair_full_columns": ledger.pair_full_columns,
            "witness_port_cache_hits": sum(bank.model.port_cache_hits for bank in ledger.banks.values()),
            "witness_port_cache_misses": sum(bank.model.port_cache_misses for bank in ledger.banks.values()),
            "witness_port_cache_peaks": [bank.model.port_cache_peak for bank in ledger.banks.values()],
            "active_witness_rows": sum(bank.active_rows for bank in ledger.banks.values()),
            "transferred_witness_rows": sum(bank.transferred_rows for bank in ledger.banks.values())}
    if ledger.pair_ablation_work is not None:
        costs["pair_ablation"] = ledger.pair_ablation_work
    if ledger.prefix_enabled:
        costs["prefix"] = ledger.scan_replay.diagnostics()
    if ledger.fft_variant is not None:
        costs[ledger.fft_variant] = ledger.scan_replay.diagnostics()
    if ledger.interval_bounds is not None:
        costs["interval_bounds"] = ledger.interval_bounds
    if ledger.witness_replay is not None:
        costs["early_witness"] = ledger.witness_replay.work
    if ledger.witness_direct is not None:
        costs["witness_direct"] = ledger.witness_direct.work
    if ledger.selective_work is not None:
        costs["selective_witness"] = ledger.selective_work
    if ledger.witness_route is not None:
        costs["witness_route_sha256"] = ledger.witness_route.hexdigest()
    if ledger.port_work is not None:
        costs["port_transform"] = ledger.port_work
    if ledger.score_compare is not None:
        costs["score_comparisons"] = ledger.score_compare.work
    if ledger.scope_work is not None:
        costs["indexed_scopes"] = ledger.scope_work
    if ledger.deferred_work is not None:
        costs["deferred_bounds"] = ledger.deferred_work
    if ledger.lookup_work is not None:
        costs["initial_lookup"] = ledger.lookup_work
    if ledger.active_column_work is not None:
        costs["active_columns"] = ledger.active_column_work
    if ledger.port_sample_bytes:
        models = [bank.model for bank in ledger.banks.values()]
        costs["witness_samples"] = {
            "table_bytes": [model.sample_bytes for model in models],
            "corners": [len(model.sample_tables) for model in models],
            "rejected_corners": sum(len(model.sample_rejected) for model in models),
            "sample_pairs": sum(model.sample_pairs for model in models),
            "dense_pairs": sum(model.sample_fallbacks for model in models),
            "build_cpu_ns": sum(model.sample_build_ns for model in models),
            "probe_max_ue": max((model.sample_probe_error_ue for model in models), default=0.),
        }
    if ledger.audit_bound_scopes:
        costs["bound_scopes"] = ledger.bound_scopes
    return costs


def _cycleopt_sampled_two_switch_floor(bank, n, deadline, anchor_rows=None):
    """Bound each interval by ranges on shared original time samples."""
    model = bank.model
    packed = _PackedPairRows.pack(model.spectrum)
    mass = np.abs(model.spectrum).sum(axis=0).reshape(-1, 2)

    @lru_cache(maxsize=96)
    def phase(time):
        return np.exp(time*model.angular)

    builder = _PackedPairRows(model, phase, mass, Counter(), packed)
    first = np.repeat(np.arange(n), n-1)
    last = first+np.tile(np.arange(1, n), n)
    floor = np.zeros(len(first))
    contexts = {}
    for boundary, corner, lo, hi in reversed(anchor_rows or bank.rows):
        if len(contexts) == 4:
            break
        contexts.setdefault((boundary, corner), (lo, hi))
    for (boundary, corner), extrema in contexts.items():
        if process_time_ns() >= deadline:
            break
        samples = tuple(dict.fromkeys((*extrema, *(i*model.bins//64 for i in range(64)))))
        rows = builder.sampled_rows(boundary, corner, samples)
        if rows is None:
            continue
        prefix = np.c_[np.zeros(len(rows)), np.cumsum(np.tile(rows[:, 1:n+1], (1, 2)), axis=1)]
        entry = rows[:, n+1:2*n+1]-prefix[:, :n]
        exit = prefix+rows[:, 2*n+1+np.arange(2*n+1) % n]+rows[:, :1]
        scale = max(1., float(np.abs(rows).sum(axis=1).max()))
        padding = _AFFINE_PADDING_UE+2*_TWO_SWITCH_PROJECTION_PADDING_UE+256*(3*n+1)*np.finfo(float).eps*scale
        for i in range(0, len(first), 512):
            if process_time_ns() >= deadline:
                break
            chunk = slice(i, i+512)
            levels = exit[:, last[chunk]]+entry[:, first[chunk]]
            spread = np.maximum(0., levels.max(axis=0))-np.minimum(0., levels.min(axis=0))
            floor[chunk] = np.maximum(floor[chunk], np.nextafter(spread-padding, -inf))
    return floor


def _cycleopt_two_switch_closure(ledger, seconds, *, sampled_grid=False, max_share=None, anchors=None):
    """Close the full two-switch layer where the sampled lower bounds suffice."""
    begin = process_time_ns()
    portion = max_share if max_share is not None else (.15 if sampled_grid else .10)
    end = begin+(int(seconds*portion*1e9) if seconds is not None else 1_500_000_000)
    replay_stop = min(ledger.budget, len(ledger.history)+512)
    n = ledger.n
    sampled = {}
    cuts = {name: set() for name in ledger.layouts}
    finished = set()
    while len(finished) < len(ledger.layouts) and ledger.can_replay() and process_time_ns() < end:
        for layout in ledger.layouts:
            if layout in finished or not ledger.can_replay() or process_time_ns() >= end or len(ledger.history) >= replay_stop:
                continue
            bank = ledger.banks[layout]
            if sampled_grid:
                new = {}
                if layout not in sampled:
                    masks, _ = _two_switch_candidates(0, n, ())
                    # Later macro jumps evict precisely the low-switch extrema
                    # needed here. Reuse the original rows without replaying.
                    saved = anchors[layout] if anchors is not None else None
                    sampled[layout] = masks, _cycleopt_sampled_two_switch_floor(bank, n, end, saved)
                    if saved:
                        new.update(saved)
                new.update((key, row) for key, row in bank.rows.items() if key not in cuts[layout])
                cuts[layout].update(new)
                rows = np.asarray(list(new.values())).reshape(-1, 3*n+1)
                masks, old_bounds = sampled[layout]
            else:
                rows = np.asarray(list(bank.rows.values()))[-12:].reshape(-1, 3*n+1)
                old_bounds = 0.
            new_masks, bounds = _two_switch_candidates(0, n, rows)
            if not sampled_grid:
                masks = new_masks
            maximum_row_scale = float(np.abs(rows).sum(axis=1).max(initial=0.))
            padding = _AFFINE_PADDING_UE + 128*(3*n+1)*np.finfo(float).eps*max(1., maximum_row_scale)
            bounds = np.maximum(np.nextafter(bounds-padding, -inf), old_bounds)
            sampled[layout] = masks, bounds
            observed = ledger.observed[layout]
            upper = min((value for mask, value in observed.items() if _switch_count(mask, n) == 2), default=inf)
            before = len(ledger.history)
            for i in np.argsort(bounds, kind="stable"):
                lower = float(bounds[i])
                if lower >= upper-_TOLERANCE_UE:
                    finished.add(layout)
                    break
                mask = int(masks[i])
                if mask in observed:
                    continue
                if (len(ledger.history) >= min(replay_stop, before+(4 if sampled_grid else 12)) or not ledger.can_replay()
                        or process_time_ns() >= end):
                    break
                ledger.measure(layout, mask, "cycleopt-v2-k2-closure", lower)
                upper = min(upper, observed[mask])
            else:
                finished.add(layout)
        if len(ledger.history) >= replay_stop:
            break
    evidence = []
    for layout, observed in ledger.observed.items():
        measured = [value for mask, value in observed.items() if _switch_count(mask, n) == 2]
        upper = min(measured, default=inf)
        if layout in sampled:
            masks, bounds = sampled[layout]
            lower = min((float(bound) for mask, bound in zip(masks, bounds, strict=True) if int(mask) not in observed), default=upper)
            lower = min(upper, lower)
        else:
            lower = 0.
        evidence.append({"layout": layout, "switches": 2, "feasible_schedules": n*(n-1), "unique_replays": len(measured),
                         "lower_ue": lower, "upper_ue": upper if isfinite(upper) else None,
                         "closed": isfinite(upper) and upper-lower <= _TOLERANCE_UE})
    return evidence


def _paired_intervals(base, delta, current, changes, cap, order, starts, stops, n):
    """Combine intervals only when their task and incident edge sets are disjoint."""
    # An edit which helps one tight row may be poor on its own. Include
    # complementary directions before pricing the two changes together.
    direction = np.copysign(1., base[:8, None])*delta[:8]
    extremes = np.argpartition(direction, 5, axis=1)[:, :6]
    leading = np.unique(np.r_[order[:32], extremes.ravel()])
    partners = np.unique(np.r_[order[:96], extremes.ravel()])
    distance = (starts[partners]-starts[leading, None]) % n
    widths = stops-starts
    # The leading pool is a subset of partners, so order shared pairs once.
    valid = ((distance > widths[leading, None]) & (distance+widths[partners] < n)
             & (current+changes[leading, None]+changes[partners] <= cap)
             & ((leading[:, None] < partners) | ~np.isin(partners, leading)))
    i,j = np.nonzero(valid)
    if not len(i):
        return
    a,b = leading[i],partners[j]
    scores = np.abs(base[:, None]+delta[:, a]+delta[:, b]).max(axis=0)
    count = min(128, len(scores))
    top = np.argpartition(scores, count-1)[:count]
    for index in top[np.argsort(scores[top], kind="stable")]:
        yield a[index], b[index], float(scores[index])


def _spread_windows(rng, edges, n):
    sites = rng.sample(edges, min(4,len(edges)))
    sites.extend(rng.sample([i for i in range(n) if i not in sites],8-len(sites)))
    for group in (sites[:4],sites[4:]):
        edits = [(0,0)]
        for site in group:
            bit = 1 << site
            change = bit | (1 << ((site-1) % n))
            edits += [(mask^bit, signs^change) for mask,signs in edits]
        yield edits


def _compact_jump_shortlist(rows, profile, low, top, binary, pool, scratch, lazy=None, reuse=False):
    """Find the window masks that can enter the first 20; None requests the full GEMM."""
    source, guard = profile
    if not isfinite(guard) or guard > .25*_AFFINE_PADDING_UE:
        return None
    n = (len(source)-1)//3
    # A flip at task i changes its own bit and the directed edges into i
    # and i+1. Include each incident edge only once, including the wrap.
    sites = [n-group[bit][0].bit_length() for group in (low, top) for bit in (1, 2, 4, 8)]
    edges = np.asarray(sorted(set(sites).union((i+1) % n for i in sites)))
    columns = np.concatenate((np.asarray(sites)+1, edges+n+1, edges+2*n+1))
    fixed = source.copy()
    fixed[columns] = 0.
    if lazy is None:
        values = scratch[:len(columns), :len(binary)]
        values[:8] = binary.T[sites]
        current, previous = binary.T[edges], binary.T[edges-1]
    else:
        toggles, center, seams, cap, observed, tally = lazy
        # Map each task to its toggle bit; row 8 is the constant zero.
        # Only these eight sites and their incident edges can change.
        lookup = np.full(n,8,dtype=np.intp)
        lookup[sites] = np.arange(8)
        policy = source[1:n+1].astype(np.uint8)
        values = scratch[:len(columns)]
        values[:8] = toggles[:8] ^ policy[sites,None]
        current = toggles[lookup[edges]] ^ policy[edges,None]
        previous = toggles[lookup[edges-1]] ^ policy[edges-1,None]
    values[8:8+len(edges)] = current > previous
    values[8+len(edges):] = current < previous
    scores = rows[:, columns] @ values
    scores += (rows @ fixed)[:, None]
    bounds = np.abs(scores).max(axis=0)
    if lazy is not None:
        # At most twenty unseen blocks can enter the joint top twenty.
        # The next ordered price bounds every remaining block, legal or not.
        keep = []
        scanned = 0
        for j in np.argsort(bounds, kind="stable").tolist():
            if len(keep) == 20:
                if bounds[j]-bounds[keep[-1]] <= guard:
                    return None
                break
            scanned += 1
            code = j+1
            a, e = low[code & 15]
            b, f = top[code >> 4]
            candidate = center ^ a ^ b
            if candidate not in observed and candidate not in pool and (seams ^ e ^ f).bit_count() <= cap:
                keep.append(j)
        tally["expanded"] += scanned
        indices = np.asarray(keep,dtype=np.intp)
        bounds = bounds[indices]
    # Include the unchanged ring entries in the cutoff. Any unresolved
    # block order or cutoff tie needs the original matrix dimensions.
    prices = np.concatenate((bounds, [v for _, v in pool.values()]))
    order = np.argsort(prices, kind="stable")[:21]
    block = order < len(bounds)
    if np.any((block[:-1] | block[1:]) & (np.diff(prices[order]) <= guard)):
        return None
    selected = order[:20][block[:20]]
    if reuse:
        # Both possible order changes and cutoff ties were excluded above.
        # Move each bound outwards by less than the tested rank separation.
        return selected, np.maximum(0.,bounds[selected]-.5*guard)
    return np.sort(indices[selected] if lazy is not None else selected)


def _close_pair_edits(ledger, bands, evaluate):
    """Bound every one- or two-task edit of a fixed incumbent without a cyclic sweep."""
    start = len(ledger.history)
    best,place,center = min(bands.values())
    n = ledger.n
    observed = ledger.observed[place]
    stamp = process_time_ns()
    rows = np.asarray(tuple(ledger.banks[place].rows.values()))
    pending = []
    illegal = known = excluded = 0
    # Every mask is unique and the largest possible unresolved set fits.
    for i in range(n):
        first = center ^ (1 << i)
        for j in range(i+1):
            mask = first if i==j else first ^ (1 << j)
            if _switch_count(mask,n)>ledger.oracle.cap:
                illegal += 1
            elif mask in observed:
                known += 1
            else:
                pending.append(mask)
    ledger.lower_bound_cpu += process_time_ns()-stamp
    for off in range(0,len(pending),128):
        if not ledger.can_replay():
            break
        chunk = pending[off:off+128]
        stamp = process_time_ns()
        lower = np.max(np.abs(rows @ _policy_vectors(chunk,ledger.shifts)),axis=0)
        ledger.lower_bound_cpu += process_time_ns()-stamp
        for mask,price in zip(chunk,lower,strict=True):
            if price > ledger.best_ue + _AFFINE_PADDING_UE:
                excluded += 1
            elif ledger.can_replay():
                evaluate(place,mask,"pair_check",float(price))
            else:
                break
    scored = len(ledger.history)-start
    return dict(layout=place,center=_candidate(place,center,n),start=start,total=n*(n+1)//2,
                illegal=illegal,known=known,excluded=excluded,scored=scored,
                missing=len(pending)-excluded-scored,gain_ue=best-min(bands.values())[0])


def _refine_jump_bands(ledger, bands, probes, chosen, evaluate, spans, starts, stops, rng, without, *, stratify=False,
                       span_pairs=False, rank_first=False, fast_rank=False, allocation=None, feedback=None,
                       score_all=False, local_bands=None, cadence=None, compact_rank=False, lazy_rank=False,
                       certified=False, sweep=False, adapt=False, leading=False):
    """Admit or rule out each mask once against its own exact switch layer."""
    n = ledger.n
    pair_close = leading=="pair-close"
    if pair_close:
        leading = "stream"
    full = (1 << n)-1
    cap = ledger.oracle.cap
    rejected = {layout: set() for layout in ledger.layouts}
    counts = Counter()
    rounds, dry = 0, 0
    chosen_bands = []
    routed = improved = lead_changes = 0
    if allocation:
        ranges = ((2,12),(14,24),(26,32),(34,cap-8),(cap-6,cap))
        visits = [0]*len(ranges)
        spread_rng = Random(0)
        spread_rng.setstate(rng.getstate())
    if rank_first:
        prefix = sha256()
        prefix_count = prefix_cpu = 0
        exclusions = [0,0]
        maintenance = [0,0]
        refinement_start = len(ledger.history)
    fast_rank = rank_first and fast_rank and not span_pairs
    compact_rank = compact_rank and fast_rank and score_all and feedback is None and without != "blocks" and n >= 64
    lazy_rank = lazy_rank and compact_rank
    if compact_rank:
        shortlist = dict(attempts=0,fallbacks=0,columns=0,replayed=0)
        if adapt:
            shortlist.update(direct=0,priced=0,checked=0,max_error_ue=0.)
        if lazy_rank:
            toggles = np.zeros((9,255),dtype=np.uint8)
            toggles[:8] = np.unpackbits(np.arange(1,256,dtype=np.uint8)[:,None],axis=1,bitorder="little").T
            shortlist["expanded"] = 0
    cache_rank = fast_rank and without != "rank_cache"
    rank_hits = 0
    if cadence:
        interval_work = {"rounds":0,"scored":0,"updates":0,"cpu_ns":0}
    rerank = feedback is not None and feedback["arm"] == "rerank"
    if local_bands is not None:
        low = [local_bands[place][2][0] for place in ledger.layouts]
        balanced = max(low) <= 1.01*min(low)
        relay = {"balanced":balanced,"turns":0,"layouts":[0,0],"updates":0}
    if fast_rank:
        tick = process_time_ns()
        if certified:
            interval_rank = _JumpIntervalRank(n, starts, stops, cap)
            rank_work = {"calls":0, "checked":0}
            if leading:
                rank_work.update(partial=0, refills=0, prefix_hits=0, prefix_calls=0, prefix_rank_ns=0)
                if leading in ("cursor","stream"):
                    consumed = OrderedDict()
                    if leading == "stream":
                        interval_rank.time_first = True
                        rank_work.update(tables=0,revisits=0,prefix_tables=0,prefix_visit_ns=0)
                    rank_work.update(marked=0, reused=0, mask_ns=0, partition_ns=0, sort_ns=0,
                                     visit_ns=0, refill_ns=0)
                    interval_rank.timing = rank_work
        # A rotated nibble flips the same incident edges at any center.
        # Adjacent nibbles also cover the unsplit eight-bit window.
        rotations = []
        if without != "blocks":
            for i in range(n):
                words = [((v << i) | (v >> (n-i))) & full for v in range(16)]
                rotations.append([(v, v ^ ((v >> 1) | ((v & 1) << (n-1)))) for v in words])
            if compact_rank:
                scratch = np.empty((40, 255))
            vectors = np.empty((40 if compact_rank else 255, 3*n+1))
            vectors[:, 0] = 1.
            width = (n+7)//8
        ranks = OrderedDict()
        ledger.lower_bound_cpu += process_time_ns()-tick
    # Preserve the independent macro seeds if all three centers collapse
    # above the initialized bands. High-k refinements retain the other turns.
    macro_limit = max(k for k in probes if k <= 32)
    # One snapshot per cut bank. The champion is monotone within each band,
    # so an excluded policy stays excluded after either layout improves.
    reserve = n*(n//2)
    closure = None
    tail = None
    while ledger.can_replay() and dry < 40:
        if pair_close and ledger.budget-len(ledger.history) <= n*(n+1)//2+20:
            if ledger.budget-len(ledger.history)<=n*(n+1)//2 or prefix_count<4096:
                raise ArithmeticError("Incomplete budget for the pair coverage check")
            closure = _close_pair_edits(ledger,bands,evaluate)
            prefix_count += closure["scored"]
            break
        if sweep and ledger.budget-len(ledger.history) <= reserve+20:
            # Reserve a complete cyclic neighbourhood *before* the next
            # tranche. The center stays fixed even if its neighbours improve.
            start = len(ledger.history)
            if start+reserve >= ledger.budget or prefix_count < 4096:
                raise ArithmeticError("Insufficient room for the reserved cyclic sweep")
            best, place, center = min(bands.values())
            seen = ledger.observed[place]
            reused = illegal = 0
            for j in range(reserve):
                if not ledger.can_replay():
                    break
                width, offset = divmod(j,n)
                block = ((1 << (width+1))-1) << offset
                bits = center ^ ((block & full) | (block >> n))
                if _switch_count(bits,n) > cap:
                    illegal += 1
                elif bits in seen:
                    reused += 1
                else:
                    evaluate(place,bits,"ring")
            scored = len(ledger.history)-start
            prefix_count += scored
            tail = {"start":start,"total":reserve,"scored":scored,"known":reused,"illegal":illegal,
                    "missing":reserve-scored-reused-illegal, "gain_ue":best-min(bands.values())[0]}
            break
        interval = (rounds < 64 if cadence == "lead" else rounds % 8 in (2,6) if cadence == "pulse" else False)
        if interval:
            start_cpu = process_time_ns()
            start_best = ledger.best_ue
            start_scored = len(ledger.history)
        if rounds % 8 == 0:
            chosen_bands = [k for _, k in sorted((v,k) for k,v in bands.items() if k >= 2)[:3]]
        k = chosen_bands[rounds % len(chosen_bands)]
        if rounds % 4 == 3:
            k = min(bands, key=bands.get)
        alternate = (stratify and rounds % 2 == 0 and routed < 96 and min(chosen_bands) > macro_limit
                     and min(bands, key=bands.get) > macro_limit)
        if allocation:
            alternate = rounds % 4 == 0
        if alternate:
            if allocation:
                # Revisit a newly populated band as soon as it has a measured center.
                for index in sorted(range(len(ranges)), key=lambda i:(visits[i], (i-routed//5)%5)):
                    lo,hi = ranges[index]
                    center_k = min((z for z in bands if lo <= z <= hi),key=bands.get,default=None)
                    if center_k is not None:
                        k = center_k
                        visits[index] += 1
                        break
            else:
                limit = min(macro_limit, 12) if routed % 24 < 8 else macro_limit
                k = min((level for level in bands if 2 <= level <= limit), key=bands.get)
            old_center = bands[k][0]
            old_best = min(bands.values())[0]
            routed += 1
        rounds += 1
        tick = process_time_ns()
        _, place, center = bands[k]
        if rounds % 5 == 0:
            center ^= full
        redirect = local_bands is not None and not alternate and rounds % 35 != 0 and rounds % 7 == 0
        if redirect:
            # A layer winner from one layout need not be a good starting
            # policy for the other. Revisit each layout's own measured seed.
            if balanced:
                place = ledger.layouts[relay["turns"] % len(ledger.layouts)]
                elite = local_bands[place]
                k = 2 if relay["turns"] % 4 < 2 else min(elite,key=elite.get)
                _, center = elite[k]
            relay["turns"] += 1
            relay["layouts"][ledger.layouts.index(place)] += 1
            previous_best = ledger.best_ue
        elif rounds % 7 == 0:
            place = next(l for l in ledger.layouts if l != place)
        chosen[k] += 1
        observed, pruned = ledger.observed[place], rejected[place]
        bank = ledger.banks[place]
        if cache_rank:
            # Learning and transfer replace rows, and touching an existing
            # witness changes the stable order even without a new row.
            key = place, center, bank.active_rows, bank.transferred_rows, tuple(bank.rows)
            snapshot = ranks.get(key)
        visited = None
        if leading == "stream" and cache_rank:
            # The first visit pays only for its partial order. Allocate a
            # compact visit map on reuse, independent of changes in witnesses.
            identity = place, center
            if identity in consumed:
                rank_work["revisits"] += 1
                visited = consumed[identity]
                if visited is None:
                    visited = bytearray(len(spans))
                    consumed[identity] = visited
                    rank_work["tables"] += 1
                consumed.move_to_end(identity)
            else:
                consumed[identity] = None
                if len(consumed)>32:
                    consumed.popitem(last=False)
        elif leading == "cursor":
            identity = place, center
            visited = consumed.get(identity)
            if visited is None:
                visited = np.zeros(len(spans),dtype=bool)
                consumed[identity] = visited
                if len(consumed) > 32:
                    consumed.popitem(last=False)
            else:
                consumed.move_to_end(identity)
        if not cache_rank or snapshot is None:
            raw = np.asarray(list(bank.rows.values()))
            # Rank signed witnesses by tightness at the actual center. Recently
            # observed extrema can be far away from the current thermal phase.
            source = np.r_[1., schedule_vector(_design(place, center, n)[1:])]
            rows = raw[np.argsort(-np.abs(raw @ source), kind="stable")[:24]]
            if certified:
                mask = np.frombuffer(visited,dtype=bool) if leading=="stream" and visited is not None else visited
                lower, remaining = interval_rank(rows, source, leading, mask)
                if mask is not None:
                    rank_work["reused"] += int(np.count_nonzero(mask))
                if leading:
                    rank_work["partial"] += int(remaining[1] is not None)
                rank_work["calls"] += 1
                verify = rank_work["calls"] <= 8 or rank_work["calls"]%1024 == 0
            if not certified or verify:
                base, delta, current, changes = _interval_deltas(rows, center, n, starts, stops, ledger.shifts)
                original = np.abs(base[:,None]+delta).max(axis=0)
                legal = current+changes <= cap
                order = np.argsort(np.where(legal, original, np.inf), kind="stable")
                if certified:
                    ranked = remaining[0] if leading else remaining
                    expected = order[legal[order]]
                    if visited is not None:
                        if any(center ^ spans[i] not in observed for i in np.flatnonzero(visited).tolist()):
                            raise ArithmeticError("A skipped interval had no previous measurement")
                        expected = expected[~mask[expected]]
                    if (not np.array_equal(lower,original)
                            or (not leading or remaining[1] is None) and len(ranked) != len(expected)
                            or ranked != expected[:len(ranked)][::-1].tolist()):
                        raise ArithmeticError("The cyclic grid changed an interval witness or its stable rank")
                    rank_work["checked"] += 1
                else:
                    lower = original
                    if fast_rank:
                        remaining = order[legal[order]][::-1].tolist()
            if fast_rank:
                snapshot = rows, lower, remaining
                if compact_rank:
                    # Cover both dot-product orders and both candidates in
                    # each comparison, including the split constant term.
                    guard = 32*np.finfo(float).eps*rows.shape[1]*float(np.abs(rows).sum(axis=1).max())
                    snapshot += ((source, guard),)
                if cache_rank:
                    ranks[key] = snapshot
                    if len(ranks) > 16:
                        ranks.popitem(last=False)
        else:
            rank_hits += 1
        if fast_rank:
            rows, lower, remaining = snapshot[:3] if compact_rank else snapshot
            if visited is not None or leading=="stream":
                visit_tick = process_time_ns()
            if leading:
                cursor = remaining
                remaining = cursor[0]
            # Only discard a contiguous prefix. An unchosen interval keeps
            # its original rank across subsequent visits to this center.
            while remaining:
                bits = center ^ spans[remaining[-1]]
                if bits not in observed and bits not in pruned:
                    break
                if visited is not None and bits in observed and not visited[remaining[-1]]:
                    visited[remaining[-1]] = True
                    rank_work["marked"] += 1
                remaining.pop()
            order = reversed(remaining)
        pool = {}
        for j in order:
            bits = center ^ spans[j]
            if bits not in observed and bits not in pruned and (fast_rank or current+changes[j] <= cap):
                pool[bits] = ("ring", float(lower[j]))
            if len(pool) >= (64 if interval or without == "blocks" else 24):
                break
        if visited is not None or leading=="stream":
            refill_tick = process_time_ns()
            rank_work["visit_ns"] += refill_tick-visit_tick
        target_size = 64 if leading=="stream" and (interval or without=="blocks") else 24
        if leading and len(pool) < target_size and cursor[1] is not None:
            # No unvisited entry precedes the cursor. Preserve the current
            # insertion order while completing the same stable legal list.
            scores = cursor[1]
            valid = np.flatnonzero(np.isfinite(scores))
            order = valid[np.argsort(scores[valid], kind="stable")]
            cursor[:] = [order[::-1].tolist(), None]
            rank_work["refills"] += 1
            for j in reversed(cursor[0]):
                bits = center ^ spans[j]
                if bits not in observed and bits not in pruned:
                    pool[bits] = ("ring", float(lower[j]))
                elif visited is not None and bits in observed and not visited[j]:
                    visited[j] = True
                    rank_work["marked"] += 1
                if len(pool) == target_size:
                    break
            if visited is not None or leading=="stream":
                rank_work["refill_ns"] += process_time_ns()-refill_tick
        if span_pairs and rounds % 3 == 1:
            pairs = _paired_intervals(base, delta, current, changes, cap, order, starts, stops, n)
            if rounds == 1:
                pairs = list(pairs)
                if pairs:
                    masks = [center ^ spans[i] ^ spans[j] for i,j,_ in pairs]
                    direct = np.abs(rows @ _policy_vectors(masks, ledger.shifts)).max(axis=0)
                    if (any(_switch_count(mask,n) > cap for mask in masks)
                            or max(abs(price-pair[2]) for price,pair in zip(direct,pairs,strict=True)) > _AFFINE_PADDING_UE):
                        raise ArithmeticError("Direct cyclic rows disagree with the combined interval bounds")
            limit = len(pool)+48
            for i,j,floor in pairs:
                bits = center ^ spans[i] ^ spans[j]
                if bits not in observed and bits not in pruned:
                    pool.setdefault(bits, ("disjoint", floor))
                if len(pool) >= limit:
                    break
        if without != "blocks" and not interval:
            # Split the window between any two seams, not just diametrically
            # opposite ones. The 8-bit table includes all four-state edits
            # of each seam pair, block replacements and joint jumps.
            seams = center ^ ((center >> 1) | ((center & 1) << (n-1)))
            edges = [i for i in range(n) if seams & (1 << i)]
            pivot = rng.choice(edges) if edges else rng.randrange(n)
            split = rounds % 3 != 0
            shift = (pivot-(1 if split else 3)) % n
            others = [i for i in edges if 5 <= (i-pivot) % n <= n-5]
            other = ((rng.choice(others)-1) if others and rounds % 2 else shift+rng.randrange(5,n-4)) % n
            if fast_rank:
                masks = []
                dispersed = alternate and allocation == "scatter"
                if dispersed:
                    low, top = _spread_windows(spread_rng,edges,n)
                else:
                    low, top = rotations[shift], rotations[other if split else (shift+4) % n]
                selection = None
                if lazy_rank:
                    shortlist["attempts"] += 1
                    shortlist["columns"] += 255
                    selection = _compact_jump_shortlist(rows,snapshot[3],low,top,None,pool,scratch,
                                                        (toggles,center,seams,cap,observed,shortlist))
                    if selection is not None:
                        masks = [center ^ low[code & 15][0] ^ top[code >> 4][0] for code in (selection+1).tolist()]
                    else:
                        shortlist["fallbacks"] += 1
                if selection is None:
                    for high, flip in top:
                        origin, moved = center ^ high, seams ^ flip
                        for word, edges_changed in low if high else low[1:]:
                            bits = origin ^ word
                            if (bits not in pool and bits not in observed and bits not in pruned
                                    and (moved ^ edges_changed).bit_count() <= cap):
                                masks.append(bits)
                if lazy_rank:
                    shortlist["replayed"] += len(masks)
                    if len(masks) > len(vectors):
                        vectors = np.empty((255,3*n+1))
                        vectors[:,0] = 1.
                if masks:
                    packed = b"".join(mask.to_bytes(width, "big") for mask in masks)
                    binary = np.unpackbits(np.frombuffer(packed, np.uint8).reshape(-1, width), axis=1)[:, -n:]
                    if compact_rank and not lazy_rank and len(masks) > 40:
                        shortlist["attempts"] += 1
                        shortlist["columns"] += len(masks)
                        selected = _compact_jump_shortlist(rows, snapshot[3], low, top, binary, pool, scratch,
                                                           reuse=adapt)
                        if adapt and selected is not None:
                            indices, prices = selected
                            shortlist["direct"] += len(indices)
                            shortlist["priced"] += int(len(indices)>0)
                            if len(indices) and (shortlist["priced"] <= 8 or shortlist["priced"] % 1024 == 0):
                                sample = binary[indices]
                                previous = np.roll(sample,1,axis=1)
                                columns = vectors[:len(indices)]
                                columns[:,1:n+1] = sample
                                columns[:,n+1:2*n+1] = sample > previous
                                columns[:,2*n+1:] = sample < previous
                                original = np.abs(rows @ columns.T).max(axis=0)
                                error = float(np.abs(original-prices).max())
                                if not isfinite(error) or error > _AFFINE_PADDING_UE:
                                    raise ArithmeticError("Sparse block pricing disagrees with its full cyclic vector")
                                shortlist["max_error_ue"] = max(shortlist["max_error_ue"],error)
                                shortlist["checked"] += 1
                            kind = "scatter" if dispersed else "paired" if split else "window"
                            pool.update((masks[i],(kind,value)) for i,value in
                                        zip(indices.tolist(),prices.tolist(),strict=True))
                            masks = []
                        elif selected is not None:
                            masks = [masks[i] for i in selected]
                            binary = binary[selected]
                        elif len(masks) > len(vectors):
                            vectors = np.empty((255, 3*n+1))
                            vectors[:, 0] = 1.
                        shortlist["fallbacks"] += int(selected is None)
                        shortlist["replayed"] += len(masks)
                    if masks:
                        # Only a full-length float64 projection supplies the
                        # witness passed to the evaluator, in original order.
                        previous = np.roll(binary, 1, axis=1)
                        columns = vectors[:len(masks)]
                        columns[:, 1:n+1] = binary
                        columns[:, n+1:2*n+1] = binary > previous
                        columns[:, 2*n+1:] = binary < previous
                        bounds = np.abs(rows @ columns.T).max(axis=0)
                        kind = "scatter" if dispersed else "paired" if split else "window"
                        pool.update(zip(masks, zip([kind]*len(masks), bounds.tolist(), strict=True), strict=True))
            else:
                masks = {}
                for pattern in range(1,256):
                    part = pattern & 15 if split else pattern
                    bits = center ^ (((part << shift) | (part >> (n-shift))) & full)
                    if split:
                        part = pattern >> 4
                        bits ^= ((part << other) | (part >> (n-other))) & full
                    if (bits not in pool and bits not in observed and bits not in pruned
                            and _switch_count(bits,n) <= cap):
                        masks[bits] = "paired" if split else "window"
                if masks:
                    bounds = np.abs(rows @ _policy_vectors(list(masks), ledger.shifts)).max(axis=0)
                    pool.update((bits, (masks[bits], float(v))) for bits,v in zip(masks,bounds,strict=True))
        # Reprice after each small replay tranche. Exclusions use only
        # feasible champions and global peak-pair rows, never a forecast.
        if rank_first:
            # Preserve the unfiltered top-20 order. A certified non-winner
            # occupies its own turn exactly as it would after projection.
            tranche = nsmallest(40 if rerank else 20, ((v, bits, kind) for bits,(kind,v) in pool.items()))
            if rerank and tranche:
                # The initial 24 rows are tight at the center. A distant
                # mask can instead be limited by a different peak pair.
                start = process_time_ns()
                shortlist = np.asarray([b for _,b,_ in tranche],dtype=object if n > 64 else np.uint64)
                exact_rows = np.asarray(list(bank.rows.values()))
                prices = np.abs(exact_rows @ _policy_vectors(shortlist,ledger.shifts)).max(axis=0)
                revised = sorted((max(v,float(p)),b,label)
                                 for (v,b,label),p in zip(tranche,prices,strict=True))[:20]
                feedback["actions"] += 1
                feedback["changed"] += int(any(x[1] != y[1] for x,y in zip(tranche,revised)))
                feedback["raised"] += sum(float(p) > v+_AFFINE_PADDING_UE
                                          for (v,_,_),p in zip(tranche,prices,strict=True))
                feedback["cpu_ns"] += process_time_ns()-start
                tranche = revised
            if feedback is not None:
                feedback["available"] = not rerank and feedback["actions"] < 256
        else:
            queue = []
            for bits, (kind, floor) in pool.items():
                level = _switch_count(bits,n)
                incumbent = bands.get(level)
                if (without != "envelope" and incumbent and floor > incumbent[0]+_AFFINE_PADDING_UE
                        and len(pruned) < 350000):
                    pruned.add(bits)
                    counts[kind] += 1
                else:
                    queue.append((floor, bits, kind))
        ledger.lower_bound_cpu += process_time_ns()-tick
        dry = 0 if pool else dry+1
        for floor, bits, kind in (tranche if rank_first else nsmallest(20,queue)):
            if not ledger.can_replay():
                break
            skip = False
            if rank_first:
                if not score_all and without != "envelope":
                    tick = process_time_ns()
                    owner = bands.get(_switch_count(bits,n))
                    skip = owner is not None and floor > owner[0]+_AFFINE_PADDING_UE
                    if skip:
                        pruned.add(bits)
                        counts[kind] += 1
                    done = process_time_ns()
                    for pos,seconds in enumerate((15,30)):
                        if done-ledger.begin <= seconds*10**9:
                            exclusions[pos] += int(skip)
                            maintenance[pos] += done-tick
            if not skip:
                if rank_first:
                    before = len(ledger.history)
                evaluate(place, bits, kind, floor)
                if rank_first and len(ledger.history) == before:
                    # The second budget check in evaluate may close the window.
                    break
            if rank_first:
                if prefix_count < 4096:
                    prefix.update(place.encode("ascii")+int(bits).to_bytes(24, "big"))
                prefix_count += 1
                if prefix_count == 4096:
                    prefix_cpu = process_time_ns()-ledger.begin
                    if leading:
                        rank_work.update(prefix_hits=rank_hits, prefix_calls=rank_work["calls"],
                                         prefix_rank_ns=ledger.lower_bound_cpu)
                        if leading=="stream":
                            rank_work.update(prefix_tables=rank_work["tables"],prefix_visit_ns=rank_work["visit_ns"])
        if interval:
            interval_work["rounds"] += 1
            interval_work["scored"] += len(ledger.history)-start_scored
            interval_work["updates"] += int(ledger.best_ue < start_best-_TOLERANCE_UE)
            interval_work["cpu_ns"] += process_time_ns()-start_cpu
        if redirect:
            relay["updates"] += int(ledger.best_ue < previous_best-_TOLERANCE_UE)
        if alternate:
            improved += int(bands[k][0] < old_center-_TOLERANCE_UE)
            lead_changes += int(min(bands.values())[0] < old_best-_TOLERANCE_UE)

    return {"steps": rounds, "excluded": dict(counts), "excluded_unique": sum(map(len,rejected.values())),
            **({"grid_rank":rank_work} if certified else {}),
            **({"sweep":tail} if sweep else {}),
            **({"pair_closure":closure} if pair_close else {}),
            **({"rank_hits":rank_hits} if score_all else {}),
            **({"shortlist":shortlist} if compact_rank else {}),
            **({"relay":relay} if local_bands is not None else {}),
            **({"interval_work":interval_work} if cadence else {}),
            **({"stratum_turns":visits} if allocation else {}),
            **({"ordered": {"prefix_sha256":prefix.hexdigest(), "prefix_cpu_ns":prefix_cpu,
                             "considered":prefix_count, "start_nfe":refinement_start,
                             "exclusions":exclusions, "filter_cpu_ns":maintenance,
                             "ranking_cpu_ns":ledger.lower_bound_cpu, "witness_cpu_ns":ledger.witness_cpu,
                             "replay_cpu_ns":ledger.replay_cpu}} if rank_first else {}),
            **({"routed": routed, "band_updates": improved, "lead_updates": lead_changes} if stratify else {}),
            "scored": len(ledger.history), "resolved": len(ledger.history)+sum(counts.values())}


class _AllPortWaves:
    """Retain the five physical ports at each corner. Reduce all 25 maps for every score."""

    def __init__(self, oracle):
        self.exact = _FastPeakReplay(oracle)
        self.bins = oracle.bins
        self.transfers = {k:np.ascontiguousarray(v.transpose(2,1,0)).reshape(2,8,5,-1)
                          for k,v in oracle.kernels.items()}
        self.response = np.empty_like(next(iter(self.transfers.values()))[0])
        self.histories = np.empty((8,25,self.bins))
        self.spreads = np.empty((8,25))
        self.maps = np.ascontiguousarray(self.exact._maps.T)
        self.workspace_bytes = sum(v.nbytes for v in (
            self.response,self.histories,self.maps,self.spreads,*self.transfers.values()))

    def reduce(self,wave):
        np.matmul(self.maps,wave,out=self.histories)
        np.ptp(self.histories,axis=-1,out=self.spreads)
        return float(self.spreads.max())

    def _project(self,design):
        power = rfft(self.exact._power(design[1:]),axis=0)
        np.einsum("cbpf,fc->bpf",self.transfers[design[0]],power,out=self.response)
        wave = irfft(self.response,n=self.bins,axis=-1)
        wave *= 1.e6
        return wave,self.reduce(wave)


def _projected_envelope(model, layout):
    """Bound every binary service schedule using the four adjacent bit states."""
    n, bins = model._exact._jobs, model.oracle.bins
    if n % 2:
        raise ValueError("An even cyclic service grid is required for the alternating probes")
    # At every sample power depends on at most the current and preceding
    # choices. The two constants and the complementary alternating policies
    # therefore bracket both the common and differential chip powers.
    powers = np.asarray([model._exact._power(x) for x in
                         ((0,)*n, (1,)*n, (0,1)*(n//2), (1,0)*(n//2))])
    left, right = powers.transpose(2,0,1)
    pair = np.stack((left+right,left-right), axis=1)
    lo, hi = pair.min(axis=0), pair.max(axis=0)
    middle, radius = rfft(.5*(hi+lo)), rfft(.5*(hi-lo))
    transfer = model.transfers[layout]
    a, b = transfer
    kernels = .5*np.stack((a+b,a-b), axis=0)
    maps = model.oracle.mappings[model.vertices]
    lead = int(np.linalg.norm(maps,axis=1).argmax())
    limits = np.full(a.shape[:2], np.inf)
    # y = s*y_lead + e. A channel is dominated whenever the measured
    # range of the retained set exceeds osc(e)/(1-s). Propagate the
    # input box through the signed impulse response of the difference.
    for scale in (0., .5, .75, .875, .9375, .96875, .984375):
        diff = kernels-scale*kernels[:, lead:lead+1]
        center = irfft(np.einsum("cbof,cf->bof", diff, middle), n=bins)
        envelope = rfft(np.abs(irfft(diff, n=bins)))
        spread = irfft(np.einsum("cbof,cf->bof", envelope, radius), n=bins)
        bound = ((center+spread).max(axis=-1)-(center-spread).min(axis=-1))*1.e6
        np.minimum(limits,(bound+_AFFINE_PADDING_UE)/(1.-scale),out=limits)
    limits[lead] = np.inf
    return limits


def _channel_subset(transfer, limits, cutoff):
    keep = limits >= cutoff
    if not keep.all():
        return np.ascontiguousarray(transfer[:, keep]), keep, float(limits[~keep].max())
    return transfer, None, 0.


class _TranslatedEdits:
    """Score local edits by translating fused single-flip waveforms on the cyclic grid."""

    def __init__(self, oracle, spectrum, *, compact=False, ports=False):
        from cyclelab.opt.streamed import projected_peak_replay

        self.compact = compact
        self.table = str.maketrans("01","AB") if compact else None
        self.model = _AllPortWaves(oracle) if ports else projected_peak_replay(oracle, fast_reduce=False)
        self.ports = ports
        self.spectrum = spectrum
        self.bins = oracle.bins
        trace = oracle.trace
        starts = [round(t/oracle.dt) for t in trace["releases_ms"]]
        self.n = n = len(starts)
        widths = trace["compute_ms"]
        if isinstance(widths,(int,float)):
            widths = [widths]*n
        setup = trace["setup_slot_ms"]
        # Fix both endpoints on the service grid. A task and its outgoing
        # edge move together only if the next release is equally far away.
        self.shapes = []
        for i,(t,d,w) in enumerate(zip(trace["releases_ms"],widths,task_compute_powers(trace,n),strict=True)):
            self.shapes.append((round((t+setup)/oracle.dt)-starts[i],round((t+setup+d)/oracle.dt)-starts[i],
                                (starts[(i+1)%n]-starts[i])%self.bins,w))
        self.starts = starts
        self.templates = OrderedDict()
        self.recent = {place:{} for place in oracle.kernels}
        wave_bytes = self.model.response.size//self.model.response.shape[-1]*self.bins*8
        self.capacity = (48*1024**2)//(2*wave_bytes)
        self.wave_bytes = wave_bytes
        self.units = 0
        self.retain = min(32,(24*1024**2)//(wave_bytes*len(oracle.kernels)))
        self.audit = dict(incremental=0, rebased=0, flips=0, hits=0, built=0, checked=0,
                          guarded=0, max_error_ue=0., max_depth=0, cache_bytes=0)
        self.waves = self.model.transfers
        self.screen = None

    def certify(self, observed, *, adapt=False):
        self.waves, self.screen = {}, {}
        self.channels = {"considered":0, "skipped":0, "fallback":0, "kept":[]}
        self.limits = {} if adapt else None
        if adapt:
            self.channels.update(promotions=0,added=0,partial=0,checked=0,max_error_ue=0.)
        for layout in self.model.transfers:
            cutoff = .98*min(observed[layout].values())
            limits = _projected_envelope(self.model, layout)
            reduced, keep, threshold = _channel_subset(self.model.transfers[layout], limits, cutoff)
            if adapt:
                self.limits[layout] = limits
            self.screen[layout] = keep, threshold
            self.waves[layout] = reduced
            self.channels["kept"].append(24 if keep is None else int(keep.sum()))

    def _promote(self, layout, score):
        # Rebuild this layout only, monotonically adding channels. Neither
        # old pulses nor previous snapshots may cross a mask change.
        old, _ = self.screen[layout]
        reduced, keep, threshold = _channel_subset(
            self.model.transfers[layout], self.limits[layout], max(0.,.98*score-_AFFINE_PADDING_UE))
        added = (24 if keep is None else int(keep.sum()))-int(old.sum())
        if added < 1:
            raise ArithmeticError("An uncertified channel was not restored")
        self.channels["promotions"] += 1
        self.channels["added"] += added
        self.waves[layout] = reduced
        self.screen[layout] = keep, threshold
        self.recent[layout].clear()
        for key in list(self.templates):
            if key[0] == layout:
                _, old_wave = self.templates.pop(key)
                self.units -= old_wave.shape[-1]//self.bins
        return keep

    def _partial_rebase(self, layout, design, incumbent):
        keep, threshold = self.screen[layout]
        log = self.channels
        log["partial"] += 1
        a,b = rfft(self.model._exact._power(design[1:]).T, axis=-1)
        left,right = self.waves[layout]
        wave = irfft(left*a+right*b,n=self.bins,axis=-1)
        wave *= 1.e6
        score = float(np.ptp(wave,axis=-1).max())
        check = log["partial"] <= 8 or log["partial"]%1024 == 0
        fallback = score <= threshold+_AFFINE_PADDING_UE
        if check or fallback or score <= incumbent+_AFFINE_PADDING_UE:
            full, exact = self.model._project(design)
            error = abs(score-(float(np.ptp(full[keep],axis=-1).max()) if fallback else exact))
            if not isfinite(error) or error > _TOLERANCE_UE:
                raise ArithmeticError("A retained channel disagrees with its full transform")
            log["checked"] += int(check)
            log["max_error_ue"] = max(log["max_error_ue"],error)
            if fallback:
                keep = self._promote(layout, score)
            return (full if keep is None else full[keep]), exact
        return wave, score

    def _flip(self, layout, i, before, after):
        key = layout,self.shapes[i],before,after
        entry = self.templates.get(key)
        if entry is None:
            # Toggle 0 -> 1. At each seam either add a migration to the
            # new chip or remove the migration to the old chip.
            n, base, s = self.n, i+1, self.spectrum
            other = 1+(i+1)%n
            change = s[base]-s[base+2*n] if before else s[base]+s[base+n]
            change += -s[other+n] if after else s[other+2*n]
            left,right = self.waves[layout]
            wave = irfft(left*change[:,0]+right*change[:,1],n=self.bins,axis=-1)
            wave *= 1.e6
            if self.compact:
                # A shape used at just one phase needs only a single copy.
                # Allocate the cyclic extension on its first shifted use.
                self._make_room()
                entry = self.starts[i],wave
            elif len(self.templates) == self.capacity:
                self.templates.popitem(last=False)
            if not self.compact:
                entry = self.starts[i],np.concatenate((wave,wave),axis=-1)
            self.templates[key] = entry
            self.audit["built"] += 1
            if not self.compact:
                self.audit["cache_bytes"] = len(self.templates)*entry[1].nbytes
        else:
            self.templates.move_to_end(key)
            self.audit["hits"] += 1
        start, pulse = entry
        offset = (start-self.starts[i])%self.bins
        if self.compact and pulse.shape[-1] == self.bins:
            if not offset:
                return pulse
            self._make_room()
            pulse = np.concatenate((pulse,pulse),axis=-1)
            self.templates[key] = start,pulse
        return pulse[...,offset:offset+self.bins]

    def _make_room(self):
        if self.units == 2*self.capacity:
            _, (_,old) = self.templates.popitem(last=False)
            self.units -= old.shape[-1]//self.bins
        self.units += 1
        self.audit["cache_bytes"] = max(self.audit["cache_bytes"],self.units*self.wave_bytes)

    def __call__(self, layout, mask, design, incumbent):
        history, log = self.recent[layout], self.audit
        keep = None
        if self.screen is not None:
            keep, threshold = self.screen[layout]
        distance, depth = 9, 0
        if history and self.capacity:
            center = min(history,key=lambda x:(x^mask).bit_count())
            old, depth = history[center]
            distance = (center^mask).bit_count()
        if distance > 8 or depth+distance > 32:
            if design is None:
                design = _design(layout,mask,self.n)
            if keep is not None and self.limits is not None:
                wave,score = self._partial_rebase(layout,design,incumbent)
            else:
                wave,score = self.model._project(design)
                if keep is not None:
                    wave = wave[keep]
            depth = 0
            log["rebased"] += 1
        else:
            wave = None if self.compact else old.copy()
            # Mask bit zero is the *last* task. Read neighbors from the
            # updated policy so adjacent edits cancel their common seam.
            n = self.n
            while center != mask:
                remaining = center^mask
                bit = remaining & -remaining
                j = bit.bit_length()-1
                delta = self._flip(layout,n-1-j,(center >> ((j+1)%n))&1,(center >> ((j-1)%n))&1)
                if wave is None:
                    wave = old-delta if center & bit else old+delta
                elif center & bit:
                    wave -= delta
                else:
                    wave += delta
                center ^= bit
            depth += distance
            log["max_depth"] = max(log["max_depth"],depth)
            log["flips"] += distance
            log["incremental"] += 1
            score = self.model.reduce(wave) if self.ports else float(np.ptp(wave,axis=-1).max())
            check = log["incremental"] <= 8 or log["incremental"]%1024 == 0
            guard = score <= incumbent+_AFFINE_PADDING_UE
            fallback = keep is not None and score <= threshold+_AFFINE_PADDING_UE
            if self.screen is not None:
                self.channels["considered"] += 24
                if fallback:
                    self.channels["fallback"] += 1
                elif keep is not None and not (check or guard):
                    self.channels["skipped"] += 24-len(wave)
            if check or guard or fallback:
                if design is None:
                    design = _design(layout,mask,n)
                wave, exact = self.model._project(design)
                error = abs(score-(float(np.ptp(wave[keep],axis=-1).max()) if fallback else exact))
                if fallback and self.limits is not None:
                    keep = self._promote(layout, score)
                if keep is not None:
                    wave = wave[keep]
                if not isfinite(error) or error > _TOLERANCE_UE:
                    raise ArithmeticError("Translated edits disagree with a fresh projected replay")
                log["max_error_ue"] = max(log["max_error_ue"],error)
                log["checked"] += int(check)
                log["guarded"] += int(guard)
                score, depth = exact, 0
        if self.retain:
            if len(history) >= self.retain:
                del history[next(iter(history))]
            history[mask] = wave,depth
        return score


def _full_layout_probe(oracle, spectrum, *, ports=False, time_bound=False):
    """Rotate the first scorer on the same 256 designs. Search takes the original score."""
    from cyclelab.opt.streamed import phase_strain_score

    modes = ("full","incremental-ports") if ports else ("full","full-time-last","full-corner-1","full-corner-2")
    if time_bound:
        modes = ("full","time-bound","time-residual")
    size = len(modes)
    log = {"samples":0,"modes":list(modes),"setup_ns":[],"cpu_ns":[0]*size,
           "workspace_bytes":[],"max_error_ue":[0.]*size}
    scorers = []
    for mode in modes:
        tick = process_time_ns()
        if mode == "incremental-ports":
            score = _TranslatedEdits(oracle,spectrum,compact=True,ports=True)
            score.workspace_bytes = score.model.workspace_bytes
            log["port_work"] = score.audit
        else:
            score = phase_strain_score(oracle,mode)
            if time_bound and mode != "full":
                log.setdefault("time_work", {})[mode] = score.time_work
        log["setup_ns"].append(process_time_ns()-tick)
        log["workspace_bytes"].append(getattr(score,"workspace_bytes",0))
        scorers.append(score)
    def replay(design, mask, incumbent):
        count = log["samples"]
        if count == 256:
            return scorers[0](design)
        values = [0.]*size
        for offset in range(size):
            i = (count+offset)%size
            tick = process_time_ns()
            values[i] = scorers[i](design[0],mask,design,incumbent) if ports and i else scorers[i](design)
            log["cpu_ns"][i] += process_time_ns()-tick
        for i,value in enumerate(values):
            error = abs(value-values[0])
            if not isfinite(error) or error > _TOLERANCE_UE:
                raise ArithmeticError("A corner tile differs from full boundary histories")
            log["max_error_ue"][i] = max(error,log["max_error_ue"][i])
        log["samples"] += 1
        return values[0]
    return replay,log


def solve_cycleopt_v3(oracle, start, seed, budget, seconds, *, without=None, jump=False, stratify=False,
                      anchor_grid=False, span_pairs=False, rank_first=False, fast_rank=False, allocation=None,
                      feedback_arm=None, score_all=False, relay=False, bounded=False, cadence=None, fused=False,
                      compact=False, lazy=False, layout_probe=False, port_probe=False, time_probe=False,
                      certified=False, sweep=False, adapt=False, leading=False):
    """Price simultaneous disjoint runs at the active thermal extrema."""
    from cyclelab.opt.streamed import phase_strain_score

    begin = process_time_ns()
    _validate(oracle, seconds, max_tasks=192)
    ledger = _Ledger(oracle, begin, monotonic_ns(), budget, seconds)
    n, cap = ledger.n, oracle.cap
    full = (1 << n)-1
    ledger.shifts = np.arange(n-1, -1, -1, dtype=np.int64).astype(np.uint64)
    rng = Random(seed)
    clock = process_time_ns()
    ledger.peak_replay = _FastPeakReplay(oracle)
    spectrum = rfft(power_basis(oracle.trace, oracle.dt), axis=1)
    ledger.banks = {name: _WitnessBank(oracle, name, spectrum, port_cache_bytes=8*1024**2)
                    for name in ledger.layouts}
    if certified and without == "projected":
        fast = phase_strain_score(oracle, "time-bound")
    elif layout_probe:
        fast, comparison = _full_layout_probe(oracle,spectrum,ports=port_probe,time_bound=time_probe)
    elif fused:
        fast = _TranslatedEdits(oracle,spectrum,compact=compact)
    else:
        fast = phase_strain_score(oracle, "bounded-projected" if bounded else "projected") if without != "projected" else (
            phase_strain_score(oracle, "full-time-last" if lazy else "full") if jump else None)
    audit_full = (certified or lazy) and without == "projected"
    if audit_full:
        reference_score = phase_strain_score(oracle,"full")
        checks = {"calls":0,"samples":0,"max_error_ue":0.}
    if bounded:
        checks = {"samples":0,"max_error_ue":0.}
        reference_score = phase_strain_score(oracle,"projected")
    local_bands = {name:{} for name in ledger.layouts} if relay else None
    ledger.prepare_cpu_since(clock)
    bands, work, chosen = {}, Counter(), Counter()
    feedback = None
    if feedback_arm is not None:
        if (feedback_arm not in ("refresh","rerank") or allocation != "scatter"
                or not (jump and rank_first and fast_rank) or span_pairs or without):
            raise ValueError("Witness feedback requires the complete scatter search")
        feedback = dict(arm=feedback_arm, actions=0, false_leaders=0, max_gap_ue=0.,
                        new_rows=0, changed=0, raised=0, cpu_ns=0)
    targets = [k for k in (2, 6, 12, 20, 32) if k <= cap]
    probes = sorted(set(targets+[k for k in (48, 64, 96, cap) if 0 < k <= cap and k % 2 == 0]))

    def keep_local(layout, mask, k):
        if 2 <= k <= 12:
            best = local_bands[layout]
            trial = ledger.observed[layout][mask],mask
            if k not in best or trial < best[k]:
                best[k] = trial

    def keep(layout, mask):
        k = _switch_count(mask, n)
        row = ledger.observed[layout][mask], layout, mask
        if relay:
            keep_local(layout,mask,k)
        if k not in bands or row < bands[k]:
            bands[k] = row

    def evaluate(layout, mask, label, lower=None):
        if not ledger.can_replay() or mask in ledger.observed[layout]:
            return
        k = _switch_count(mask, n)
        if k > cap or k % 2:
            raise ValueError("Illegal cyclic jump")
        measured = None
        refresh = False
        if fast is not None and k in bands and label in ("paired", "window", "ring", "disjoint", "scatter", "pair_check"):
            tick = process_time_ns()
            design = None if compact and fused else _design(layout, mask, n)
            measured = (fast(layout,mask,design,bands[k][0]) if fused else
                        fast(design,mask,bands[k][0]) if layout_probe else fast(design))
            if audit_full:
                checks["calls"] += 1
            if (bounded and (work["projected"] < 8 or (work["projected"]+1) % 1024 == 0)
                    or audit_full and (checks["calls"] <= 8 or checks["calls"]%1024 == 0)):
                error = abs(measured-reference_score(design))
                if not isfinite(error) or error > _TOLERANCE_UE:
                    raise ArithmeticError("A reduced projection disagrees with the full projected waveform")
                checks["samples"] += 1
                checks["max_error_ue"] = max(checks["max_error_ue"],error)
            ledger.replay_cpu += process_time_ns()-tick
            if lower is not None and lower > measured+_AFFINE_PADDING_UE:
                raise ArithmeticError("Interval or block witness exceeds the measured full-history objective")
            if without != "projected":
                work["projected"] += 1
            if measured > bands[k][0]+_SCAN_TIE_UE:
                if feedback is not None and lower < bands[k][0]-_AFFINE_PADDING_UE:
                    feedback["false_leaders"] += 1
                    feedback["max_gap_ue"] = max(feedback["max_gap_ue"], measured-lower)
                    refresh = feedback["available"]
                if not refresh:
                    candidate = (layout+":"+f"{mask:0{n}b}".translate(fast.table)
                                 if design is None else candidate_id(design))
                    ledger._record(layout, mask, candidate, measured, label)
                    if relay:
                        keep_local(layout,mask,k)
                    work[label] += 1
                    return
                # One record per design, including when its waveform is
                # requested solely to learn the missing limiting port.
                feedback["available"] = False
                before = ledger.banks[layout].active_rows
                tick = process_time_ns()
        ledger.measure(layout, mask, label, lower)
        if refresh:
            feedback["actions"] += 1
            feedback["new_rows"] += ledger.banks[layout].active_rows-before
            feedback["cpu_ns"] += process_time_ns()-tick
        if measured is not None and abs(measured-ledger.observed[layout][mask]) > _TOLERANCE_UE:
            raise ArithmeticError("New band champion failed independent full-waveform guard")
        keep(layout, mask)
        work[label] += 1

    layout, mask = _initial_node(start, ledger.layouts, n)
    evaluate(layout, mask, "initial")
    for place in ledger.layouts:
        for anchor in (0, full):
            evaluate(place, anchor, "zero")
    anchors = {place: bank.rows.copy() for place, bank in ledger.banks.items()} if anchor_grid else None
    # Price all legal counts together. The gap on each side of a block
    # makes migration edge changes additive even at the period seam.
    widths = sorted(set((1, 2, 3, 4, 6, 8, n//12, n//8, n//4)))
    starts = np.repeat(np.arange(n), len(widths))
    stops = starts+np.tile(widths, n)
    def span(i, length):
        start = n-i-length
        return ((1 << length)-1) << start if start >= 0 else (
            (1 << (length+start))-1 | ((1 << -start)-1) << (n+start))
    spans = [span(int(i), int(j-i)) for i, j in zip(starts, stops, strict=True)]

    def macro(place, origin):
        rows = np.asarray(tuple(ledger.banks[place].rows.values()))
        base, delta, _, _ = _interval_deltas(rows, origin, n, starts, stops, ledger.shifts)
        occupied = np.zeros(n, dtype=int)
        center = origin
        maximum = max(targets) if jump else max(probes)
        for level in range(2, maximum+1, 2):
            prefix = np.r_[0, np.cumsum(np.tile(occupied, 2))]
            allowed = prefix[stops] == prefix[starts]
            # Reserve enough positions for single-task insertions.
            allowed &= (stops-starts+2+occupied.sum()+3*((maximum-level)//2) <= n)
            columns = np.flatnonzero(allowed)
            if not len(columns):
                break
            costs = np.abs(base[:, None]+delta[:, columns]).max(axis=0)
            col = int(columns[int(np.argmin(costs))])
            center ^= spans[col]
            base += delta[:, col]
            occupied[np.arange(starts[col]-1, stops[col]+1) % n] = 1
            if level in probes:
                if _switch_count(center, n) != level:
                    raise ArithmeticError("Disjoint seeds changed their switching stratum")
                yield level, center

    for place in ledger.layouts:
        for anchor in (0, full):
            proposals = list(macro(place, anchor)) if without != ("blocks" if jump else "macro") else []
            initialized = dict(proposals)
            for level in probes:
                candidate = initialized.get(level)
                if candidate is None:
                    boundaries = set(rng.sample(range(n), level))
                    candidate, bit = 0, int(bool(anchor))
                    for i in range(n):
                        bit ^= i in boundaries
                        candidate = (candidate << 1) | bit
                    evaluate(place, candidate, "random")
                else:
                    evaluate(place, candidate, "macro")
    initial_bands = sorted(bands)
    first_pass = len(ledger.history)
    proof = []
    for name, observed in ledger.observed.items():
        best = min(observed[0], observed[full])
        proof.append({"layout": name, "switches": 0, "feasible_schedules": 2, "unique_replays": 2,
                      "lower_ue": best, "upper_ue": best, "closed": True})
    proof.extend(_cycleopt_two_switch_closure(ledger, seconds, sampled_grid=True, max_share=.33, anchors=anchors))
    work["certificate"] = len(ledger.history)-first_pass
    for place, observed in ledger.observed.items():
        for bits in observed:
            keep(place, bits)
    chosen_bands = [k for _, k in sorted((v, k) for k, v in bands.items() if k in probes)[:3]]
    if not chosen_bands:
        raise ValueError("No measured macro-switch band")
    turns = 0
    if jump:
        if certified and fused:
            tick = process_time_ns()
            fast.certify(ledger.observed,adapt=adapt)
            ledger.prepare_cpu_since(tick)
        resolved = _refine_jump_bands(ledger, bands, probes, chosen, evaluate, spans, starts, stops, rng, without,
                                      stratify=stratify and without != "blocks",
                                      span_pairs=span_pairs and without != "blocks", rank_first=rank_first,
                                      fast_rank=fast_rank, allocation=allocation, feedback=feedback, score_all=score_all,
                                      local_bands=local_bands, cadence=cadence, compact_rank=compact, lazy_rank=lazy,
                                      certified=certified, sweep=sweep, adapt=adapt, leading=leading)
        if certified:
            resolved["time_work" if audit_full else "channels"] = fast.time_work if audit_full else fast.channels
        if layout_probe:
            resolved["layout_probe"] = comparison
        if audit_full:
            resolved["full_check"] = checks
        if bounded:
            resolved["bounded"] = checks | {"channels":int(fast.channels),"skipped":int(fast.skipped)}
        if fused:
            resolved["translated"] = fast.audit
        if feedback is not None:
            feedback.pop("available",None)
            resolved["feedback"] = feedback
        turns = resolved["steps"]
    while not jump and ledger.can_replay():
        k = chosen_bands[turns % len(chosen_bands)]
        if turns % 4 == 3:
            k = min(bands, key=bands.get)
        turns += 1
        chosen[k] += 1
        _, place, center = bands[k]
        if turns % 7 == 0:
            place = next(v for v in ledger.layouts if v != place)
        if turns % 5 == 0:
            center ^= full
        tick = process_time_ns()
        if without == "affine":
            count = k
            changes = [_switch_count(center ^ mask, n)-count for mask in spans]
            order = rng.sample(range(len(spans)), len(spans))
        else:
            bank = ledger.banks[place]
            rows = np.asarray(tuple(bank.rows.values())[-16:])
            base, delta, count, changes = _interval_deltas(rows, center, n, starts, stops, ledger.shifts)
            lower = np.abs(base[:, None]+delta).max(axis=0)
            order = np.argsort(np.where(count+changes <= cap, lower, np.inf), kind="stable")
        pool = {}
        for i in order:
            bits = center ^ spans[i]
            if bits not in ledger.observed[place] and count+changes[i] <= cap:
                pool[bits] = "ring"
            if len(pool) == 48:
                break
        if without != "blocks":
            # Sample a full joint neighbourhood. Every seventh update splits
            # its eight bits across two separated seams, avoiding the bias
            # toward overlapping interval pairs in a pooled top-K list.
            pivot = rng.randrange(n)
            if k:
                seams = center ^ ((center >> 1) | ((center & 1) << (n-1)))
                pivot = rng.choice([i for i in range(n) if seams & (1 << i)])
            shift = (pivot-3) % n
            split = turns % 7 == 0
            other = (shift+n//2) % n
            for pattern in range(1, 256):
                part = pattern & 15 if split else pattern
                bits = center ^ (((part << shift) | (part >> (n-shift))) & full)
                if split:
                    part = pattern >> 4
                    bits ^= ((part << other) | (part >> (n-other))) & full
                if _switch_count(bits, n) <= cap and bits not in ledger.observed[place]:
                    pool.setdefault(bits, "paired" if split else "window")
        if pool and without != "affine":
            candidates = np.asarray(list(pool), dtype=object)
            bounds = np.abs(rows @ _policy_vectors(candidates, ledger.shifts)).max(axis=0)
            shortlist = sorted((bounds[j], candidates[j]) for j in np.argsort(bounds, kind="stable")[:16])
        else:
            shortlist = [(0., mask) for mask in rng.sample(list(pool), min(len(pool), 16))]
        ledger.lower_bound_cpu += process_time_ns()-tick
        for _, candidate in shortlist:
            if not ledger.can_replay():
                break
            evaluate(place, candidate, pool[candidate])
        if turns % 9 == 0:
            chosen_bands = [k for _, k in sorted((v, k) for k, v in bands.items() if k >= 2)[:3]]
        if not pool and turns > 3*n:
            break

    costs = _costs(ledger)
    return {**costs, "history": ledger.history, "candidate": _candidate(*ledger.best, n),
            "termination": ("pair-covered" if jump and resolved.get("pair_closure") and not resolved["pair_closure"]["missing"]
                            else "cpu-budget" if not ledger.has_cpu() else "exhausted"),
            "v3_work": {"activation": dict(work), "first_pass_nfe": first_pass, "seeded": initial_bands,
                        "selected": {str(k): v for k, v in chosen.items()}, "targets": targets,
                        "affine_steps": 0 if without == "affine" else turns,
                        **({"coverage": resolved} if jump else {}),
                        "proof": proof, "port_cache_hits": costs["witness_port_cache_hits"]}}
