"""Metrik evaluasi interval prediksi."""
import numpy as np


def rolling_mean(x, window):
    """Rata-rata bergerak trailing; NaN untuk langkah < window."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= window:
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[window - 1:] = (c[window:] - c[:-window]) / window
    return out


def winkler_score(y, lo, hi, alpha):
    """Interval (Winkler) score; inf jika interval tak terbatas."""
    y, lo, hi = map(lambda a: np.asarray(a, dtype=float), (y, lo, hi))
    with np.errstate(invalid="ignore"):
        s = (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    return s


def summarize(covered, width, winkler, cp_rel, alpha, post_window=300):
    """Ringkasan: coverage pra/pasca changepoint, lebar & Winkler (hanya interval finite),
    fraksi interval tak terbatas. cp_rel = indeks changepoint relatif ke awal periode test."""
    finite = np.isfinite(width)
    out = {
        "coverage_all": covered.mean(),
        "inf_frac": 1 - finite.mean(),
        "width_finite": width[finite].mean() if finite.any() else np.nan,
        "winkler_finite": winkler[finite].mean() if finite.any() else np.nan,
    }
    if cp_rel is not None:
        out["coverage_pre"] = covered[:cp_rel].mean()
        out["coverage_post"] = covered[cp_rel:cp_rel + post_window].mean()
    else:
        out["coverage_pre"] = covered.mean()
        out["coverage_post"] = np.nan
    out["target"] = 1 - alpha
    return out


def recovery_info(rolling_cov, cp_rel, target, tol=0.05, sustain=50):
    """Analisis pemulihan setelah changepoint.
    dropped   : apakah rolling coverage pernah < target - tol setelah changepoint
    recovered : jika dropped, apakah kemudian pulih (>= target - tol selama `sustain` langkah)
    steps     : langkah dari titik jatuh pertama sampai pulih (NaN jika tidak relevan)
    """
    r = np.asarray(rolling_cov)
    ok = r >= target - tol
    below = np.where(~ok[cp_rel:])[0]
    if len(below) == 0:
        return {"dropped": False, "recovered": True, "steps": np.nan}
    first = cp_rel + below[0]
    for i in range(first, len(r) - sustain + 1):
        if ok[i:i + sustain].all():
            return {"dropped": True, "recovered": True, "steps": i - first}
    return {"dropped": True, "recovered": False, "steps": np.nan}
