"""Generator data sintetis dengan distribution shift (Minggu 2).

Model: y_t = x_t . beta + bias_t + sigma_t * eps_t,  eps_t ~ N(0, 1)
Forecaster dilatih hanya pada segmen awal (rezim stasioner), jadi shift pada
bias / sigma langsung terlihat sebagai pergeseran distribusi skor residual.
"""
from dataclasses import dataclass
import numpy as np

SCENARIOS = ("stationary", "abrupt_mean", "abrupt_scale", "gradual_mean", "variance_spike")


@dataclass
class Series:
    name: str
    X: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    bias: np.ndarray
    cp: int | None          # indeks changepoint (None jika stasioner)


def make_series(scenario, T=2500, cp=1400, seed=0, d=3,
                shift=2.0, scale_after=3.0, ramp=600, spike_len=50, spike_scale=4.0):
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario harus salah satu dari {SCENARIOS}")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, d))
    beta = rng.normal(size=d)
    t = np.arange(T)
    sigma = np.ones(T)
    bias = np.zeros(T)

    if scenario == "abrupt_mean":            # lompatan intercept
        bias[t >= cp] = shift
    elif scenario == "abrupt_scale":         # lompatan skala noise
        sigma[t >= cp] = scale_after
    elif scenario == "gradual_mean":         # intercept naik linear selama `ramp` langkah
        bias = shift * np.clip((t - cp) / ramp, 0.0, 1.0)
    elif scenario == "variance_spike":       # lonjakan varians singkat
        sigma[(t >= cp) & (t < cp + spike_len)] = spike_scale

    y = X @ beta + bias + sigma * rng.normal(size=T)
    return Series(scenario, X, y, sigma, bias, None if scenario == "stationary" else cp)
