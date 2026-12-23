"""Loop walk-forward (prequential): kuantil di langkah t hanya memakai skor s < t."""
import time
import numpy as np
from src.conformal import safe_quantile, aci_update
from src.metrics import winkler_score


def run_walk_forward(y, yhat, n_train, n_cal, alpha, method, lam=None, window=None, gamma=None):
    """Log per langkah untuk periode test t in [n_train+n_cal, T).

    method:
      'split_fixed' : kalibrasi sekali pada [n_train, n_train+n_cal), lalu dibekukan
      'uniform'     : semua skor masa lalu bobot sama (lambda = 1)
      'window'      : Sliding Window CP, W skor terakhir (parameter `window`)
      'decay'       : bobot peluruhan eksponensial lambda = `lam`
    gamma (opsional): jika diberikan, level kesalahan diadaptasi dengan ACI
      (a_{t+1} = a_t + gamma*(alpha - err_t)) di atas metode dasar di atas.
    Interval kosong (a_t >= 1) dicatat sebagai interval degenerat [yhat, yhat] dengan flag `empty`.
    """
    T = len(y)
    scores = np.abs(y - yhat)
    t0 = n_train + n_cal
    m = T - t0
    lo, hi, neff = np.empty(m), np.empty(m), np.empty(m)
    empty = np.zeros(m, dtype=bool)
    step_us = np.empty(m)
    base = lam ** np.arange(T - n_train, dtype=float) if method == "decay" else None
    pool_fixed = scores[n_train:t0] if method == "split_fixed" else None
    a_t = alpha

    for i, t in enumerate(range(t0, T)):
        s0 = time.perf_counter()
        w = None
        if method == "split_fixed":
            pool, ne = pool_fixed, n_cal
        elif method == "uniform":
            pool = scores[n_train:t]; ne = len(pool)
        elif method == "window":
            pool = scores[max(n_train, t - window):t]; ne = len(pool)
        elif method == "decay":
            pool = scores[n_train:t]
            w = base[:len(pool)][::-1]
            ne = w.sum() ** 2 / np.dot(w, w)
        else:
            raise ValueError(method)
        q = safe_quantile(pool, w, 1.0, a_t if gamma is not None else alpha)
        step_us[i] = (time.perf_counter() - s0) * 1e6
        neff[i] = ne
        if q == -np.inf:                       # interval kosong -> titik degenerat
            lo[i] = hi[i] = yhat[t]; empty[i] = True
        else:
            lo[i], hi[i] = yhat[t] - q, yhat[t] + q
        if gamma is not None:
            err = 0.0 if (lo[i] <= y[t] <= hi[i]) and not empty[i] else 1.0
            a_t = aci_update(a_t, err, alpha, gamma)

    y_test = y[t0:]
    covered = (y_test >= lo) & (y_test <= hi) & ~empty
    width = hi - lo
    return {"t": np.arange(t0, T), "y": y_test, "lo": lo, "hi": hi, "covered": covered,
            "width": width, "winkler": winkler_score(y_test, lo, hi, alpha),
            "neff": neff, "empty": empty, "step_us": step_us}"""Loop walk-forward (prequential): kuantil di langkah t hanya memakai skor s < t."""
import time
import numpy as np
from src.conformal import safe_quantile, aci_update
from src.metrics import winkler_score


def run_walk_forward(y, yhat, n_train, n_cal, alpha, method, lam=None, window=None, gamma=None):
    """Log per langkah untuk periode test t in [n_train+n_cal, T).

    method:
      'split_fixed' : kalibrasi sekali pada [n_train, n_train+n_cal), lalu dibekukan
      'uniform'     : semua skor masa lalu bobot sama (lambda = 1)
      'window'      : Sliding Window CP, W skor terakhir (parameter `window`)
      'decay'       : bobot peluruhan eksponensial lambda = `lam`
    gamma (opsional): jika diberikan, level kesalahan diadaptasi dengan ACI
      (a_{t+1} = a_t + gamma*(alpha - err_t)) di atas metode dasar di atas.
    Interval kosong (a_t >= 1) dicatat sebagai interval degenerat [yhat, yhat] dengan flag `empty`.
    """
    T = len(y)
    scores = np.abs(y - yhat)
    t0 = n_train + n_cal
    m = T - t0
    lo, hi, neff = np.empty(m), np.empty(m), np.empty(m)
    empty = np.zeros(m, dtype=bool)
    step_us = np.empty(m)
    base = lam ** np.arange(T - n_train, dtype=float) if method == "decay" else None
    pool_fixed = scores[n_train:t0] if method == "split_fixed" else None
    a_t = alpha

    for i, t in enumerate(range(t0, T)):
        s0 = time.perf_counter()
        w = None
        if method == "split_fixed":
            pool, ne = pool_fixed, n_cal
        elif method == "uniform":
            pool = scores[n_train:t]; ne = len(pool)
        elif method == "window":
            pool = scores[max(n_train, t - window):t]; ne = len(pool)
        elif method == "decay":
            pool = scores[n_train:t]
            w = base[:len(pool)][::-1]
            ne = w.sum() ** 2 / np.dot(w, w)
        else:
            raise ValueError(method)
        q = safe_quantile(pool, w, 1.0, a_t if gamma is not None else alpha)
        step_us[i] = (time.perf_counter() - s0) * 1e6
        neff[i] = ne
        if q == -np.inf:                       # interval kosong -> titik degenerat
            lo[i] = hi[i] = yhat[t]; empty[i] = True
        else:
            lo[i], hi[i] = yhat[t] - q, yhat[t] + q
        if gamma is not None:
            err = 0.0 if (lo[i] <= y[t] <= hi[i]) and not empty[i] else 1.0
            a_t = aci_update(a_t, err, alpha, gamma)

    y_test = y[t0:]
    covered = (y_test >= lo) & (y_test <= hi) & ~empty
    width = hi - lo
    return {"t": np.arange(t0, T), "y": y_test, "lo": lo, "hi": hi, "covered": covered,
            "width": width, "winkler": winkler_score(y_test, lo, hi, alpha),
            "neff": neff, "empty": empty, "step_us": step_us}