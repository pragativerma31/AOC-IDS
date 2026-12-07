#!/usr/bin/env python3
"""Summarise every run under a tg_aoc.py output folder.

    python tools/summarize_runs.py [out_dir (default: tgaoc_runs)]

Writes to <out_dir>:
  table_detection.csv   accuracy, precision, recall, F1, FPR, ECE, per-family recall (mean +/- sd over seeds)
  table_safety.csv      pool precision/coverage, per-class admitted error vs eps, drift, Review enrichment, overhead
  table_paired.csv      only if baseline runs exist too: TG-AOC vs baseline, paired t-test over common seeds
  traces_<ds>_<p>.png   per-chunk traces (mean over seeds)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tg_aoc import build_config, run_tag  # noqa: E402

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "tgaoc_runs")
DET_KEYS = ["acc", "pre", "rec", "f1", "macro_f1", "fpr", "ece", "auroc", "auprc", "auroc_normal_score", "auprc_normal_score"]


def load_runs() -> dict:
    runs = {}
    for rp in sorted(OUT.glob("*/results.json")):
        res = json.loads(rp.read_text())
        if res:
            runs[rp.parent.name] = res
    return runs


def chunks(tag: str) -> pd.DataFrame:
    files = sorted((OUT / tag).glob("chunks_seed*.csv"))
    return pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame()


def metric_key(tag: str) -> str:
    return "test" if "_p1_" in tag else "test_prequential"


def detection(runs: dict) -> pd.DataFrame:
    rows = []
    for tag, res in runs.items():
        key = metric_key(tag)
        rk = [r[key] for r in res if key in r]
        row = dict(tag=tag, seeds=len(rk))
        for m in DET_KEYS + sorted({k for r in rk for k in r if k.startswith("recall_")}):
            v = [r[m] for r in rk if m in r]
            if v:
                row[m] = f"{np.mean(v):.4f} ± {np.std(v):.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def safety(runs: dict) -> pd.DataFrame:
    rows = []
    for tag, res in runs.items():
        ch = chunks(tag)

        def f(k):
            v = [r[k] for r in res if k in r]
            return float(np.nanmean(v)) if v else np.nan

        row = dict(tag=tag, seeds=len(res), final_pool_precision=f("final_accepted_precision"),
                   final_pool_coverage=f("final_pool_coverage"), final_wrong_labels=f("final_wrong_labels_in_pool"))
        for c in (0, 1):
            col = f"admitted_error_class{c}"
            if col in ch:
                row[f"adm_err{c}_mean"], row[f"adm_err{c}_max"] = ch[col].mean(), ch[col].max()
        if "drift_auc_chunk" in ch:
            row["drift_auc_mean"] = ch["drift_auc_chunk"].mean()
        tri = [r["eval_triage"] for r in res if "eval_triage" in r]
        if tri:
            row["review_share"] = np.mean([t["review"] for t in tri])
            row["attack_rate_review"] = np.nanmean([t["attack_rate_in_review"] for t in tri])
            row["attack_rate_overall"] = np.mean([t["attack_rate_overall"] for t in tri])
        row["ig_gap_median"] = f("ig_completeness_gap_median")
        row["trust_overhead_x"], row["train_s"], row["trust_s"] = f("trust_overhead"), f("time_train_s"), f("time_trust_s")
        k = [r["k_prototypes"] for r in res if "k_prototypes" in r]
        if k:
            row["K_en/K_de"] = "/".join(str(int(np.median([x[b] for x in k]))) for b in ("en", "de"))
        rows.append(row)
    return pd.DataFrame(rows)


def paired(runs: dict) -> pd.DataFrame:
    rows = []
    for ds in ("nsl", "unsw"):
        for proto in ("p1", "p2"):
            pb = run_tag(build_config(["--dataset", ds, "--protocol", proto, "--preset", "baseline"]))
            pt = run_tag(build_config(["--dataset", ds, "--protocol", proto, "--preset", "tgaoc"]))
            # pair runs that share the same suffix (e.g. both trained with the same --epoch0 override)
            pairs = [(pb + t[len(pt):], t) for t in runs if t.startswith(pt) and pb + t[len(pt):] in runs]
            if not pairs:
                continue
            tb, tt = pairs[0]
            key = metric_key(tb)
            b = {r["seed"]: r[key] for r in runs[tb] if key in r}
            t = {r["seed"]: r[key] for r in runs[tt] if key in r}
            seeds = sorted(set(b) & set(t))
            if not seeds:
                continue
            for m in ("acc", "f1", "pre", "rec", "fpr", "ece"):
                xb, xt = np.array([b[s][m] for s in seeds]), np.array([t[s][m] for s in seeds])
                rows.append(dict(dataset=ds, protocol=proto, metric=m, n_seeds=len(seeds), baseline=xb.mean(),
                                 tgaoc=xt.mean(), diff=(xt - xb).mean(),
                                 paired_t_p=stats.ttest_rel(xt, xb).pvalue if len(seeds) > 1 else np.nan))
    return pd.DataFrame(rows)


def traces(runs: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("chunk_acc", "prequential chunk accuracy"), ("accepted_precision", "accepted-label precision"),
            ("pool_coverage", "pool coverage"), ("admitted_error_class0", "admitted error, normal"),
            ("admitted_error_class1", "admitted error, attack"), ("drift_auc_chunk", "drift D_t (C2ST AUC)")]
    for ds in ("nsl", "unsw"):
        for proto in ("p1", "p2"):
            tags = [t for t in runs if t.startswith(f"{ds}_{proto}_")]
            if not tags:
                continue
            fig, axes = plt.subplots(2, 3, figsize=(16, 7))
            for tag in tags:
                ch = chunks(tag)
                if ch.empty:
                    continue
                ch = ch.groupby("chunk").mean(numeric_only=True)
                for ax, (c, _) in zip(axes.flat, cols):
                    if c in ch:
                        ax.plot(ch.index, ch[c], label=tag.split("_", 2)[2], lw=1.3)
            for ax, (c, title) in zip(axes.flat, cols):
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("chunk")
                ax.grid(alpha=.3)
                if c.startswith("admitted_error"):
                    ax.axhline(0.05, color="k", ls="--", lw=1)
            axes.flat[0].legend(fontsize=6)
            fig.suptitle(f"{ds.upper()} {proto.upper()}")
            fig.tight_layout()
            fig.savefig(OUT / f"traces_{ds}_{proto}.png", dpi=120)
            plt.close(fig)


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit(f"no results.json found under {OUT}")
    for name, fn, rnd in (("detection", detection, None), ("safety", safety, 4), ("paired", paired, 4)):
        df = fn(runs)
        if df.empty:
            if name != "paired":  # the paired table only exists if baseline runs were made too
                print(f"\n[{name}] nothing to show yet")
            continue
        df.to_csv(OUT / f"table_{name}.csv", index=False)
        print(f"\n[{name}]  -> {OUT / f'table_{name}.csv'}")
        print((df.round(rnd) if rnd else df).to_string(index=False))
    traces(runs)
    print(f"\ntrace plots written to {OUT}/traces_*.png")


if __name__ == "__main__":
    main()
