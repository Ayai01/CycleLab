import numpy as np
from scipy.fft import irfft
from cyclelab.opt.affine import schedule_vector
from cyclelab.opt.streamed import _design
_MIXTURE_SCALE = 100_000_000


def _pure_features(layout, mask, n):
    return np.r_[1., schedule_vector(_design(layout, mask, n)[1:])].astype(np.int64)


def _mixture_weights(probabilities):
    positive = np.maximum(np.asarray(probabilities), 0.)
    total = float(positive.sum())
    if not np.isfinite(positive).all() or total <= 0.:
        raise ArithmeticError("The restricted LP did not supply a feasible mixture")
    scaled = positive/total*_MIXTURE_SCALE
    integer = np.floor(scaled).astype(np.int64)
    residual = _MIXTURE_SCALE-int(integer.sum())
    if not 0 <= residual <= len(integer):
        raise ArithmeticError("Mixture weights could not be normalized to a rational simplex")
    if residual:
        order = np.argsort(-(scaled-integer), kind="stable")
        integer[order[:residual]] += 1
    return integer


def _mixed_replay(oracle, layout, spectrum, features):
    power = np.einsum("k,kfc->fc", features, spectrum)
    response = np.einsum("foc,fc->fo", oracle.kernels[layout], power)
    samples = irfft(response, n=oracle.bins, axis=0).reshape(oracle.bins, 8, 5)
    history = np.einsum("tpc,bc->bpt", samples, oracle.mappings)
    spread = np.ptp(history, axis=2)
    corners = spread.argmax(axis=1)
    values = spread.max(axis=1)*1e6
    extrema = history[np.arange(len(corners)), corners]
    scores = np.r_[values, values.max()]
    if not np.isfinite(scores).all():
        raise ArithmeticError("A complete mixed waveform contains a nonfinite objective")
    return scores, (corners, extrema.argmax(axis=1), extrema.argmin(axis=1))
