"""Figures mirroring the report (timing check, Hedges' g maps, pooled effects, gaze)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

ADHD_C, NT_C = "#d6409f", "#3b6fd4"


def timing_check(res, path):
    """Central beta around correct presses for each candidate clock offset (report Fig. 2)."""
    c = res["curves"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for s, y in c["curves"].items():
        chosen = abs(s - res["offset"]) < 1e-9
        if chosen or s in (-1.0, -0.5, 0.5, 1.0):
            ax.plot(c["taus"], y, lw=2.4 if chosen else 1, color=ADHD_C if chosen else "0.7",
                    label=f"clock shifted by {s:+.1f} s" + (" (chosen)" if chosen else ""))
    ax.axvline(0, ls=":", c="k")
    ax.set(xlim=(-1.5, 2), xlabel="time relative to tagged press (s)", ylabel="central 13-30 Hz (dB re session mean)",
           title="Timing check: beta desynchronisation on correct hits")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def hedges_heatmap(table, contrast, path):
    """Group difference (ADHD - NT) in Hedges' g by region x measure, one panel per window (report Fig. 6)."""
    t = table[table["contrast"] == contrast]
    regions = list(dict.fromkeys(t["region"]))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, win in zip(axes, C.WINDOWS):
        sub = t[t["window"] == win]
        g = sub.pivot(index="region", columns="measure", values="hedges_g").loc[regions, C.MEASURES]
        p = sub.pivot(index="region", columns="measure", values="group_p").loc[regions, C.MEASURES]
        im = ax.imshow(g.to_numpy(), cmap="coolwarm", vmin=-1.2, vmax=1.2, aspect="auto")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                if p.iloc[i, j] < 0.05:
                    ax.text(j, i, "*", ha="center", va="center")
        ax.set_xticks(range(len(C.MEASURES)), C.MEASURES, rotation=45, ha="right")
        ax.set_yticks(range(len(regions)), regions)
        ax.set_title(f"{win} ({C.WINDOWS[win][0]:+.0f} to {C.WINDOWS[win][1]:+.0f} s)", fontsize=9)
    fig.colorbar(im, ax=axes, label="Hedges g (ADHD - NT)", shrink=0.8)
    fig.suptitle(f"{contrast}: asterisk = uncorrected p < 0.05", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def pooled_bars(table, path, top=10):
    """Largest pooled error-minus-hit effects outside the ocular (frontopolar) region (report Fig. 3)."""
    t = table[~table["region"].isin(C.OCULAR_REGIONS)].nsmallest(top, "pooled_p").iloc[::-1]
    labels = [f"{r.region} {r.measure} [{r.window}] {r.contrast}" for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(labels, t["pooled_mean_db"], color=[ADHD_C if v < 0 else "#7a4fc9" for v in t["pooled_mean_db"]])
    for i, r in enumerate(t.itertuples()):
        ax.text(r.pooled_mean_db, i, f"  p={r.pooled_p:.3f}, q={r.pooled_q:.2f}", va="center", fontsize=7)
    ax.axvline(0, c="k", lw=0.8)
    ax.set(xlabel="error - hit (dB), both groups pooled", title="Shared effects (non-ocular regions)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def gaze_vs_errors(features, path):
    """Gaze entropy by group and against commission errors (report Fig. 8)."""
    f = features.dropna(subset=["entropy_bits", "robots_commissions"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.3))
    for g, col in (("NT", NT_C), ("ADHD", ADHD_C)):
        s = f[f["group"] == g]
        a.scatter(np.full(len(s), 0 if g == "NT" else 1) + np.random.default_rng(0).uniform(-.12, .12, len(s)),
                  s["entropy_bits"], c=col, s=14)
        b.scatter(s["entropy_bits"], s["robots_commissions"], c=col, s=14, label=g)
    a.set(xticks=[0, 1], xticklabels=["NT", "ADHD"], ylabel="gaze entropy (bits)")
    b.set(xlabel="gaze entropy (bits)", ylabel="commission errors")
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
