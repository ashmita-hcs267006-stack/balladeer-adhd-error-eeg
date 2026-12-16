"""Command-line entry points: ``adhd-errors demo`` and ``adhd-errors run --data-root PATH``."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import pipeline, plots, stats


def execute(participants, outdir: Path, n_perm=C.N_PERM, verbose=True):
    """Run the full analysis on a list of Participant objects and write tables + figures."""
    outdir.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Processing {len(participants)} participants...")
    runs = pipeline.process_participants(participants, verbose)
    res = pipeline.analyse_slackline(participants, runs, verbose=verbose)

    res["tables"].to_csv(outdir / "slackline_contrasts.csv", index=False)
    res["behaviour"].to_csv(outdir / "slackline_behaviour.csv", index=False)
    pd.DataFrame({"offset_s": list(res["curves"]["scores"]), "centred_beta_depth_db": list(res["curves"]["scores"].values())}
                 ).to_csv(outdir / "clock_offset_scan.csv", index=False)
    plots.timing_check(res, outdir / "fig_timing_check.png")
    plots.hedges_heatmap(res["tables"], "commission-hit", outdir / "fig_group_hedges_g.png")
    plots.pooled_bars(res["tables"], outdir / "fig_pooled_effects.png")

    # ERP cluster test (commission - hit at Fz, Cz, Pz), group test then pooled sign-flip test
    erp_rows = []
    for region in C.ERP_REGIONS:
        waves, times = pipeline.erp_difference(runs, res["offset"], region)
        for label, groups in (("group", res["group"].astype(bool)), ("pooled", None)):
            for cl in stats.cluster_permutation_test(waves, groups, n_perm=n_perm):
                erp_rows.append(dict(region=region, test=label, t_start=times[cl["start"]], t_end=times[cl["end"] - 1],
                                     mass=cl["mass"], p=cl["p"]))
    pd.DataFrame(erp_rows, columns=["region", "test", "t_start", "t_end", "mass", "p"]).to_csv(
        outdir / "erp_clusters.csv", index=False)

    rob = pipeline.analyse_robots(participants)
    rob["features"].to_csv(outdir / "robots_features.csv", index=False)
    for k in ("group_tests", "spearman"):
        if k in rob:
            rob[k].to_csv(outdir / f"robots_{k}.csv", index=False)
    if {"entropy_bits", "robots_commissions"} <= set(rob["features"]):
        plots.gaze_vs_errors(rob["features"], outdir / "fig_gaze_vs_errors.png")

    t = res["tables"]
    summary = {
        "participants": len(participants),
        "clock_offset_s": res["offset"],
        "tests_per_family": int(len(t) // 3),
        "group_p<0.05": int((t["group_p"] < 0.05).sum()),
        "group_q<0.05": int((t["group_q"] < 0.05).sum()),
        "pooled_q<0.05": int((t["pooled_q"] < 0.05).sum()),
    }
    if verbose:
        print("\nSummary:", summary)
    return res, rob, summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="adhd-errors", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run on a synthetic cohort with known ground truth")
    d.add_argument("--n-per-group", type=int, default=8)
    d.add_argument("--true-offset", type=float, default=0.0)
    d.add_argument("--out", type=Path, default=Path("results/demo"))
    d.add_argument("--n-perm", type=int, default=200)
    r = sub.add_parser("run", help="run on the real BALLADEER dataset")
    r.add_argument("--data-root", type=Path, required=True)
    r.add_argument("--max-per-group", type=int, default=None)
    r.add_argument("--out", type=Path, default=Path("results/balladeer"))
    r.add_argument("--n-perm", type=int, default=C.N_PERM)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        from .synthetic import make_cohort
        parts = make_cohort(a.n_per_group, true_offset=a.true_offset)
    else:
        from .io import build_participants
        parts = build_participants(a.data_root, max_per_group=a.max_per_group)
        if not parts:
            raise SystemExit("No participants with Slackline EEG + TAGS found under --data-root")
    execute(parts, a.out, n_perm=a.n_perm)


if __name__ == "__main__":
    main()
