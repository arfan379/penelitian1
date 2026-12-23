"""Minggu 2: simulasi drift + kegagalan baseline. Jalankan dari root proyek: python run_week2.py"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.synthetic import make_series, SCENARIOS
from src.forecasters import fit_predict_ridge
from src.runner import run_walk_forward
from src.metrics import rolling_mean, summarize, recovery_info

ALPHA, T, N_TRAIN, N_CAL, CP = 0.1, 2500, 500, 300, 1400
ROLL = 100
SEEDS = range(5)
METHODS = {                                   # label -> (method, lam)
    "Split CP (kalibrasi beku)": ("split_fixed", None),
    "Uniform, lambda=1":         ("uniform", None),
    "Decay lambda=0.95 (preview)": ("decay", 0.95),
    "Decay lambda=0.99 (preview)": ("decay", 0.99),
}
T0 = N_TRAIN + N_CAL
CP_REL = CP - T0


def run_all():
    rows, logs = [], []
    for sc in SCENARIOS:
        for seed in SEEDS:
            s = make_series(sc, T=T, cp=CP, seed=seed)
            yhat = fit_predict_ridge(s.X, s.y, N_TRAIN)
            for label, (m, lam) in METHODS.items():
                r = run_walk_forward(s.y, yhat, N_TRAIN, N_CAL, ALPHA, m, lam)
                rc = rolling_mean(r["covered"], ROLL)
                cp_rel = None if s.cp is None else CP_REL
                d = summarize(r["covered"], r["width"], r["winkler"], cp_rel, ALPHA)
                if cp_rel is not None:
                    ri = recovery_info(rc, cp_rel, 1 - ALPHA)
                    d["dropped"], d["recovered"], d["recovery_steps"] = ri["dropped"], ri["recovered"], ri["steps"]
                else:
                    d["dropped"], d["recovered"], d["recovery_steps"] = False, True, np.nan
                d.update(scenario=sc, method=label, seed=seed)
                rows.append(d)
                logs.append(pd.DataFrame({
                    "scenario": sc, "method": label, "seed": seed, "t": r["t"],
                    "y": r["y"], "lo": r["lo"], "hi": r["hi"], "covered": r["covered"],
                    "neff": r["neff"], "rolling_cov": rc}))
    return pd.DataFrame(rows), pd.concat(logs, ignore_index=True)


if __name__ == "__main__":
    # cek determinisme (kriteria sukses 1): dua run identik harus sama persis
    s = make_series("abrupt_scale", T=T, cp=CP, seed=0)
    yh = fit_predict_ridge(s.X, s.y, N_TRAIN)
    a = run_walk_forward(s.y, yh, N_TRAIN, N_CAL, ALPHA, "uniform")
    b = run_walk_forward(s.y, yh, N_TRAIN, N_CAL, ALPHA, "uniform")
    assert np.array_equal(a["lo"], b["lo"]) and np.array_equal(a["covered"], b["covered"])
    print("OK  determinisme")

    summary, logs = run_all()
    logs.to_parquet("results/week2_logs.parquet", index=False)
    summary.to_csv("results/week2_summary.csv", index=False)

    summary["never_recovered"] = summary.dropped & ~summary.recovered
    agg = (summary.groupby(["scenario", "method"])
           .agg(cov_pre=("coverage_pre", "mean"), cov_post=("coverage_post", "mean"),
                width=("width_finite", "mean"), inf_frac=("inf_frac", "mean"),
                dropped=("dropped", "mean"), never_recov=("never_recovered", "mean"),
                recov_steps=("recovery_steps", "median")).round(3))
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(agg.to_string())
    agg.to_csv("results/week2_table.csv")

    # ---- gambar: rolling coverage rata-rata antar seed ----
    fig, axes = plt.subplots(len(SCENARIOS), 1, figsize=(10, 12), sharex=True)
    for ax, sc in zip(axes, SCENARIOS):
        for label in METHODS:
            g = logs[(logs.scenario == sc) & (logs.method == label)]
            m = g.groupby("t").rolling_cov.mean()
            ax.plot(m.index, m.values, label=label, lw=1.4)
        ax.axhline(1 - ALPHA, color="k", ls="--", lw=1)
        if sc != "stationary":
            ax.axvline(CP, color="red", ls=":", lw=1)
        ax.set_ylim(0.3, 1.02); ax.set_ylabel("rolling cov"); ax.set_title(sc, loc="left", fontsize=10)
    axes[0].legend(fontsize=7, ncol=2, loc="lower left")
    axes[-1].set_xlabel("t")
    fig.suptitle(f"Rolling coverage (window={ROLL}, rata-rata {len(SEEDS)} seed), target {1-ALPHA:.2f}")
    fig.tight_layout()
    fig.savefig("results/week2_rolling_coverage.png", dpi=140)
    print("OK  gambar & log tersimpan di results/")
