"""A strictly causal version of the profile, for use while a unit is in service.

At each age the derivative, the trend, the noise scale and the noise floor are
estimated from the samples observed up to that age only:

* derivative: a quadratic fitted on the trailing window, differentiated at its
  right edge;
* trend: a quadratic fitted on the window ending one sample earlier and
  extrapolated one step (a one-step-ahead prediction);
* noise scale: robust scale of the trailing residuals;
* noise floor: re-estimated at `checkpoints` points from the residuals available
  there, and held until the next checkpoint.

Several quantities still refer to the completed record: the age axis t/T,
the window widths (fractions of the completed life), full-record
standardisation, the final budget G(1), and the surrogate length n. The causal
age is therefore a retrospective measure of online estimability, and it is
sensitive to record length: short records leave the trailing window with few
samples. In addition, right-edge quadratic differentiation amplifies noise
variance up to 16x relative to a centred window and reverses the leading cubic
bias from +h^2 D'''/10 to -2 h^2 D'''/5 (manuscript Sec. 5.5; Supp. Parts S1.2
and S7.3).

By default (`floor_mode="one_sided"`), the surrogate noise floor passes each
i.i.d. resampled residual series through the exact same trailing
`_causal_density` operator, matching the estimator applied to the data. On
pure Gaussian noise (n=339), matching the floor restores the surviving fraction
below 0.90 (median 0.689, range [0.310, 0.829], vs. 0.902 [0.435, 0.963] under
the mismatched centred floor), while bearing family gaps remain nearly unchanged
(0.561 vs. 0.563 on PRONOSTIA; 0.029 on XJTU-SY).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import _core
from .profile import (DEFAULT_BANDWIDTH, DEFAULT_FLOOR_REPS, MIN_LENGTH,
                      InformationProfile, _as_rng, floor_level)


def _edge_filters(w):
    """Least-squares quadratic on t = -(w-1)..0: value and slope at t = 0.

    Evaluating the derivative at the right edge amplifies noise variance up to
    16x relative to a centred quadratic Savitzky-Golay filter and changes the
    leading cubic bias from +h^2 D'''/10 to -2 h^2 D'''/5 (Supp. Part S1.2).
    """
    t = np.arange(-(w - 1), 1, dtype=float)
    X = np.vstack([np.ones_like(t), t, t ** 2]).T
    P = np.linalg.pinv(X)
    return P[0], P[1]


def _pred_filter(w):
    """Least-squares quadratic on t = -w..-1 evaluated at t = 0."""
    t = np.arange(-w, 0, dtype=float)
    X = np.vstack([np.ones_like(t), t, t ** 2]).T
    return np.linalg.pinv(X)[0]


def _causal_density(x, bandwidth, scale_bandwidth):
    D = _core.standardise(x)
    if D is None:
        return None, None, None
    n = len(D)
    w = _core.window_length(n, bandwidth)
    if w < 7 or n < w + 2:
        return None, None, None
    _, c_der = _edge_filters(w)
    c_pred = _pred_filter(w)
    W = sliding_window_view(D, w)
    dt = np.zeros(n)
    dt[w - 1:] = (W @ c_der) * n
    pred = np.full(n, np.nan)
    pred[w:] = W[:-1] @ c_pred
    res = D - pred
    h = max(5, int(scale_bandwidth * n))
    sl = np.full(n, np.nan)
    r_valid = res[w:]
    if len(r_valid) >= h:
        RW = sliding_window_view(r_valid, h)
        med = np.median(RW, axis=1, keepdims=True)
        s_full = 1.4826 * np.median(np.abs(RW - med), axis=1)
        s_full[s_full <= 0] = np.nan
        sl[w + h - 1:] = s_full
    for i in range(w + 4, min(n, w + h - 1)):
        seg = res[w:i + 1]
        s = _core.robust_scale(seg)
        if np.isfinite(s) and s > 0:
            sl[i] = s
    dens = np.zeros(n)
    ok = np.isfinite(sl) & (np.arange(n) >= w - 1)
    dens[ok] = (dt[ok] / sl[ok]) ** 2
    if dens.sum() <= 0:
        return None, None, None
    return dens, res, sl


def _causal_floor_level(pool, n, rng, reps, bandwidth, scale_bandwidth):
    """Noise floor matched to the trailing one-sided quadratic estimator."""
    vals = []
    for _ in range(reps):
        surr = rng.choice(pool, size=n, replace=True)
        dens, _, _ = _causal_density(surr, bandwidth, scale_bandwidth)
        if dens is not None:
            ok = dens > 0
            if np.any(ok):
                vals.append(float(np.median(dens[ok])))
    return float(np.median(vals)) if vals else 0.0


def causal_profile(x, bandwidth=DEFAULT_BANDWIDTH, scale_bandwidth=None,
                   floor_reps=DEFAULT_FLOOR_REPS, checkpoints=40, min_pool=10,
                   rng=None, min_length=MIN_LENGTH, floor_mode="one_sided"):
    """Causal counterpart of `information_profile`.

    Parameters
    ----------
    floor_mode : {"one_sided", "centred"}, default "one_sided"
        ``"one_sided"`` passes each i.i.d. resampled residual surrogate through
        the exact same trailing ``_causal_density`` operator used on the data.
        ``"centred"`` retains the legacy centred Savitzky-Golay ``floor_level``
        operator solely for reproducing the earlier comparison table.

    Returns an InformationProfile whose `floor` is an array (one level per
    sample; infinite before `min_pool` residuals exist, so no information is
    counted there), or None if the record cannot be estimated.
    """
    if floor_mode not in ("one_sided", "centred"):
        raise ValueError("floor_mode must be 'one_sided' or 'centred'")
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < min_length:
        return None
    scale_bandwidth = bandwidth if scale_bandwidth is None else scale_bandwidth
    out = _causal_density(x, bandwidth, scale_bandwidth)
    if out[0] is None:
        return None
    dens, res, sl = out
    rng = _as_rng(rng)
    n = len(dens)
    fin = np.isfinite(res)
    idx = np.flatnonzero(fin)
    if len(idx) < min_pool:
        return None
    i0 = int(idx[min_pool - 1])
    step = max(1, (n - i0) // checkpoints)
    floor = np.full(n, np.inf)
    for c in range(i0, n, step):
        pool = res[:c + 1][fin[:c + 1]]
        if floor_mode == "one_sided":
            floor[c:c + step] = _causal_floor_level(
                pool, n, rng, floor_reps, bandwidth, scale_bandwidth
            )
        else:
            floor[c:c + step] = floor_level(
                pool, n, rng, floor_reps, bandwidth, scale_bandwidth
            )
    corrected = np.clip(dens - floor, 0.0, None)
    if corrected.sum() <= 0:
        return None
    return InformationProfile(density=dens, floor=floor, corrected=corrected,
                              residual=res, scale=sl)


def causal_information_age(x, q=0.35, **kwargs):
    """Causal information age tau_q^c of one record (NaN if not computable)."""
    p = causal_profile(x, **kwargs)
    return p.age(q) if p is not None else float("nan")
