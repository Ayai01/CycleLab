from collections import OrderedDict, deque
from time import process_time_ns
import numpy as np
from scipy.fft import irfft
_AFFINE_PADDING_UE = 1e-6
_RECENT_WITNESSES = 64
_DIRECT_PHASE_BYTES = 16*1024**2
_DIRECT_PACK_BYTES = 16*1024**2


def _half_features(width):
    shifts = np.arange(width-1, -1, -1)
    bits = ((np.arange(1 << width)[:, None] >> shifts) & 1).astype(float)
    changes = np.zeros_like(bits)
    changes[:, 1:] = bits[:, 1:]-bits[:, :-1]
    return np.column_stack((bits, np.maximum(changes, 0), np.maximum(-changes, 0)))


class _WitnessDirect:
    """Share the original float64/complex128 phases between layouts."""

    def __init__(self, bins, frequencies, mode):
        clock = process_time_ns()
        self.mode = mode
        self.angular = 2j*np.pi*np.arange(frequencies)/bins
        phase_row_bytes = self.angular.nbytes
        if bins*phase_row_bytes <= _DIRECT_PHASE_BYTES:
            self.phase = np.empty((bins, frequencies), dtype=np.complex128)
            self.tags = None
            for sample in range(bins):
                self.phase[sample] = np.exp(sample*self.angular)
        else:
            slots = _DIRECT_PHASE_BYTES//(phase_row_bytes+np.dtype(np.intp).itemsize)
            self.phase = np.empty((slots, frequencies), dtype=np.complex128)
            self.tags = np.full(slots, -1, dtype=np.intp)
        self.work = {
            "mode": mode, "phase_build_cpu_ns": process_time_ns()-clock,
            "phase_bytes": self.phase.nbytes+(0 if self.tags is None else self.tags.nbytes),
            "phase_rows": len(self.phase), "phase_hits": 0, "phase_misses": 0,
            "phase_fill_cpu_ns": 0, "layout_build_cpu_ns": 0, "layout_bytes": 0,
            "scratch_bytes": 0, "packed_layouts": 0, "direct_calls": 0, "packed_calls": 0, "direct_cpu_ns": 0,
        }

    def _phase_row(self, sample):
        slot = sample % len(self.phase)
        if self.tags[slot] == sample:
            self.work["phase_hits"] += 1
        else:
            clock = process_time_ns()
            self.phase[slot] = np.exp(sample*self.angular)
            self.tags[slot] = sample
            self.work["phase_misses"] += 1
            self.work["phase_fill_cpu_ns"] += process_time_ns()-clock
        return self.phase[slot]

    def difference(self, first, last, weight):
        if self.tags is None:
            self.work["phase_hits"] += 2
            return (self.phase[last]-self.phase[first])*weight
        if not len(self.phase):
            self.work["phase_misses"] += 2
            return (np.exp(last*self.angular)-np.exp(first*self.angular))*weight
        later = self._phase_row(last)
        if first != last and first % len(self.phase) == last % len(self.phase):
            # Read the other endpoint without overwriting the borrowed row.
            earlier = np.exp(first*self.angular)
            self.work["phase_misses"] += 1
        else:
            earlier = self._phase_row(first)
        return (later-earlier)*weight

    def pack(self, kernel):
        if (self.mode != "packed" or kernel.dtype != np.complex128
                or not kernel.flags.c_contiguous or kernel.nbytes > _DIRECT_PACK_BYTES):
            return None, None
        clock = process_time_ns()
        # Legacy terms.reshape(5, -1) has a contiguous frequency-chip index
        # per port. Prepare the same order once and keep that GEMM layout.
        packed = np.array(kernel.transpose(1, 2, 0, 3), order="C", copy=True)
        scratch = np.empty(packed.shape[1:], dtype=np.complex128)
        self.work["layout_build_cpu_ns"] += process_time_ns()-clock
        self.work["layout_bytes"] += packed.nbytes
        self.work["scratch_bytes"] += scratch.nbytes
        self.work["packed_layouts"] += 1
        return packed, scratch


class _WitnessRows:
    """Generate sampled peak-pair rows directly from the thermal kernels."""

    def __init__(self, oracle, layout, spectrum, *, port_cache_bytes=0, port_sample_bytes=0, direct=None):
        frequencies = spectrum.shape[1]
        self.kernel = oracle.kernels[layout].reshape(frequencies, -1, 5, 2)
        self.spectrum = spectrum.reshape(len(spectrum), -1)
        self.mappings = np.asarray(oracle.mappings)*1e6
        self.direct = direct
        self.real_witness = None
        self.packed_kernel, self.product = (None, None) if direct is None else direct.pack(self.kernel)
        self.angular = 2j*np.pi*np.arange(frequencies)/oracle.bins if direct is None else direct.angular
        self.weight = np.full(frequencies, 2./oracle.bins)
        self.weight[0] = 1./oracle.bins
        if oracle.bins % 2 == 0:
            self.weight[-1] = 1./oracle.bins
        self.port_cache = OrderedDict()
        # Bound the exact memoized vectors separately from boundary visit history.
        self.port_cache_limit = 0 if port_cache_bytes is None else max(_RECENT_WITNESSES, port_cache_bytes//(5*len(spectrum)*8+256))
        self.port_cache_hits = self.port_cache_misses = self.port_cache_peak = 0
        self.recent = [deque(maxlen=_RECENT_WITNESSES) for _ in self.mappings]
        self.bins = oracle.bins
        self.sample_limit = port_sample_bytes
        self.sample_tables = {}
        self.sample_rejected = set()
        self.sample_bytes = self.sample_pairs = self.sample_fallbacks = self.sample_build_ns = 0
        self.sample_probe_error_ue = 0.

    def _direct_port_difference(self, corner, first, last):
        # Real inverse FFT at two original sample indices, including the
        # singleton DC and Nyquist bins and the conjugate-pair weights.
        direct = self.direct
        if direct is None:
            phase = (np.exp(last*self.angular)-np.exp(first*self.angular))*self.weight
            terms = (self.kernel[:, corner]*phase[:, None, None]).transpose(1, 0, 2)
            flat = terms.reshape(5, -1)
            if self.real_witness is None:
                return (flat @ self.spectrum.T).real.copy()
            # Re(z*w) = [Re z, -Im z] dot [Re w, Im w].  Preserve the
            # frequency/channel order and read the interleaved basis in place.
            work = self.real_witness
            row = np.conjugate(flat).view(np.float64) @ self.spectrum.view(np.float64).T
            work["real_calls"] += 1
            if work["real_calls"]<=2 or work["real_calls"]%128==0:
                check = (flat @ self.spectrum.T).real
                error = float((np.abs(self.mappings) @ np.abs(check-row).sum(axis=1)).max())
                if not np.isfinite(error) or error>1.e-9:
                    raise ArithmeticError("Real witness projection changed a boundary")
                work["real_checked"] += 1
                work["real_error_ue"] = max(work["real_error_ue"], error)
            return row
        clock = process_time_ns()
        phase = direct.difference(first, last, self.weight)
        if self.packed_kernel is None:
            terms = (self.kernel[:, corner]*phase[:, None, None]).transpose(1, 0, 2)
        else:
            terms = self.product
            np.multiply(self.packed_kernel[corner], phase[None, :, None], out=terms)
            direct.work["packed_calls"] += 1
        row = (terms.reshape(5, -1) @ self.spectrum.T).real.copy()
        direct.work["direct_calls"] += 1
        direct.work["direct_cpu_ns"] += process_time_ns()-clock
        return row

    def _sample_port_difference(self, corner, first, last):
        table = self.sample_tables.get(corner)
        if table is None:
            size = self.bins*5*len(self.spectrum)*np.dtype(np.float64).itemsize
            if corner in self.sample_rejected or self.sample_bytes+size > self.sample_limit:
                self.sample_fallbacks += 1
                return self._direct_port_difference(corner, first, last)
            clock = process_time_ns()
            source = self.spectrum.reshape(len(self.spectrum), len(self.angular), 2)
            response = np.einsum("fop,kfp->okf", self.kernel[:, corner], source, optimize=False)
            table = np.ascontiguousarray(irfft(response, n=self.bins, axis=-1).transpose(2, 0, 1))
            original = self._direct_port_difference(corner, first, last)
            trial = table[last]-table[first]
            # For binary affine features, the projected L1 coefficient error
            # bounds the score perturbation of this calibration row.
            error = float((np.abs(self.mappings) @ np.abs(trial-original).sum(axis=1)).max())
            self.sample_build_ns += process_time_ns()-clock
            if not np.isfinite(error) or error > 1e-9:
                self.sample_rejected.add(corner)
                self.sample_fallbacks += 1
                return original
            self.sample_probe_error_ue = max(self.sample_probe_error_ue, error)
            self.sample_tables[corner] = table
            self.sample_bytes += table.nbytes
        self.sample_pairs += 1
        return table[last]-table[first]

    def port_difference(self, key):
        build = self._sample_port_difference if self.sample_limit else self._direct_port_difference
        if self.port_cache_limit == 0:
            self.port_cache_misses += 1
            return build(*key)
        if key not in self.port_cache:
            self.port_cache_misses += 1
            self.port_cache[key] = build(*key)
            if len(self.port_cache) > self.port_cache_limit:
                self.port_cache.popitem(last=False)
            self.port_cache_peak = max(self.port_cache_peak, len(self.port_cache))
        else:
            self.port_cache_hits += 1
        self.port_cache.move_to_end(key)
        return self.port_cache[key]

    def eligible(self, boundary, corner, peak, trough):
        return peak != trough and (corner, min(peak, trough), max(peak, trough)) not in self.recent[boundary]

    def rows(self, scores, peaks_and_troughs, source, *, boundary_order=None, row_builder=None):
        corners, peaks, troughs = peaks_and_troughs
        # Visiting a high-range boundary first can discharge the robust
        # objective before weaker boundaries need to inspect those policies.
        if boundary_order is None:
            boundary_order = np.argsort(-scores[:-1], kind="stable")
        for boundary in boundary_order:
            corner, peak, trough = int(corners[boundary]), int(peaks[boundary]), int(troughs[boundary])
            if not self.eligible(boundary, corner, peak, trough):
                continue
            key = (corner, min(peak, trough), max(peak, trough))
            row = row_builder(boundary, key) if row_builder is not None else None
            if row is None or not np.isfinite(row).all() or abs(abs(row @ source)-scores[boundary]) > _AFFINE_PADDING_UE:
                row = self.mappings[boundary] @ self.port_difference(key)
                if not np.isfinite(row).all() or abs(abs(row @ source)-scores[boundary]) > _AFFINE_PADDING_UE:
                    raise ArithmeticError("A witness row disagrees with its complete source replay")
            self.recent[boundary].append(key)
            yield boundary, row
