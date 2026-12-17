"""Analyse the offline loss basin and make the thesis figures.

Reads the output of scr/loss_basin.py (a folder, or the .zip Google Drive gives you):
    loss_basin_<config>.json
    <config>_al<alpha>_per_sample.npy      # (N_off, K) losses, same samples and noise for every alpha

and writes, into --out-dir:
    loss_basin_table.csv      one row per (config, alpha): L, SEs, line, gap, paired test vs alpha = 1
    loss_basin_summary.json   B (Eq. 8), B / L(1), deepest gap, interference alphas, per config
    fig_loss_curve.{pdf,png}  L(alpha) with 95% CI and the straight line between L(0) and L(1)
    fig_gap_curve.{pdf,png}   normalised gap (L(alpha) - line) / (L(0) - L(1)), both models
    fig_paired_vs_ft.{pdf,png} relative change vs alpha = 1 for the alphas closest to the VLA

SEs are clustered by demo episode (frames of one demo are correlated); columns ending in "_iid" are not.

Run from the repo root:
    python scr/analyze_basin.py ~/Downloads/grandpa_loss_basin-*.zip --out-dir results/loss_basin
"""

import argparse
import csv
import io
import json
import math
import pathlib
import re
import zipfile

import numpy as np

LIBERO_REPO = "physical-intelligence/libero"
A_OFF = [round(0.1 * i, 2) for i in range(11)]      # alpha grid used for the barrier B
PAIRED_ALPHAS = (0.7, 0.8, 0.9, 0.95)               # compared against alpha = 1 (the fine-tuned VLA)
FIG_PAIRED_ALPHAS = (0.8, 0.9, 0.95)
Z95 = 1.959964
LABELS = {"pi05_libero": "π0.5", "pi0_libero": "π0"}
COLORS = {"pi05_libero": "#2a78d6", "pi0_libero": "#eb6834"}   # categorical slots 1-2, validated (CVD ΔE 24.7)
INK, INK_2, GRID = "#1f1f1e", "#5c5b55", "#e4e3de"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
class Source:
    """A results folder or a .zip of it; files are matched by basename."""

    def __init__(self, path: pathlib.Path):
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None
        files = self.zip.namelist() if self.zip else [str(p) for p in path.rglob("*") if p.is_file()]
        self.files = {pathlib.PurePath(f).name: f for f in files}

    def read(self, name: str) -> bytes:
        f = self.files[name]
        return self.zip.read(f) if self.zip else pathlib.Path(f).read_bytes()


def load_config(src: Source, config: str) -> dict:
    saved = json.loads(src.read(f"loss_basin_{config}.json"))
    tables = {}
    for name in src.files:
        m = re.fullmatch(rf"{re.escape(config)}_al(\d+\.\d+)_per_sample\.npy", name)
        if m:
            tables[float(m.group(1))] = np.load(io.BytesIO(src.read(name)))
    for key, r in saved["results"].items():   # the tables must reproduce what loss_basin.py logged
        t = tables[float(key)]
        assert math.isclose(t.mean(), r["L"], rel_tol=1e-9), f"{config} alpha={key}: npy mean != JSON L"
        assert np.isfinite(t).all(), f"{config} alpha={key}: non-finite losses"
    shapes = {t.shape for t in tables.values()}
    assert len(shapes) == 1, f"{config}: tables have different shapes {shapes}"
    return {"settings": saved["settings"], "tables": dict(sorted(tables.items()))}


def episode_of_samples(settings: dict, meta_path: pathlib.Path | None) -> np.ndarray:
    """Episode index of each of the N_off frames, rebuilt exactly as loss_basin.build_eval_set drew them."""
    if meta_path is None:
        from huggingface_hub import hf_hub_download
        meta_path = pathlib.Path(hf_hub_download(LIBERO_REPO, "meta/episodes.jsonl", repo_type="dataset"))
    episodes = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
    episodes.sort(key=lambda e: e["episode_index"])
    ends = np.cumsum([e["length"] for e in episodes])         # frames are stored episode after episode
    rng = np.random.default_rng(settings["seed"])
    indices = np.sort(rng.choice(int(ends[-1]), size=settings["n_off"], replace=False))
    return np.searchsorted(ends, indices, side="right")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def cluster_se(x: np.ndarray, groups: np.ndarray) -> float:
    """Cluster-robust SE of mean(x) (CR1 small-sample correction)."""
    n = len(x)
    resid = x - x.mean()
    sums = np.bincount(np.unique(groups, return_inverse=True)[1], weights=resid)
    g = len(sums)
    return math.sqrt(g / (g - 1) * np.sum(sums ** 2)) / n


def iid_se(x: np.ndarray) -> float:
    return float(x.std(ddof=1) / math.sqrt(len(x)))


def analyse(cfg: dict, groups: np.ndarray, config: str) -> tuple[list[dict], dict]:
    per_sample = {a: t.mean(axis=1) for a, t in cfg["tables"].items()}   # average the K (noise, time) pairs
    l0, l1 = per_sample[0.0], per_sample[1.0]
    L0, L1 = float(l0.mean()), float(l1.mean())

    rows = []
    for a, x in per_sample.items():
        gap_i = x - ((1 - a) * l0 + a * l1)        # paired, so the SE of the gap is per sample too
        diff_i = x - l1
        row = {
            "config": config, "alpha": a,
            "L": float(x.mean()), "se": cluster_se(x, groups), "se_iid": iid_se(x),
            "line": (1 - a) * L0 + a * L1,
            "gap": float(gap_i.mean()), "gap_se": cluster_se(gap_i, groups),
            "gap_norm": float(gap_i.mean()) / (L0 - L1),
            "gap_norm_se": cluster_se(gap_i, groups) / (L0 - L1),
            "diff_vs_ft": float(diff_i.mean()),
            "diff_vs_ft_rel_pct": 100 * float(diff_i.mean()) / L1,
        }
        if a != 1.0:
            se = cluster_se(diff_i, groups)
            row.update({
                "diff_vs_ft_se": se, "t_vs_ft": float(diff_i.mean()) / se,
                "t_vs_ft_iid": float(diff_i.mean()) / iid_se(diff_i),
                "diff_vs_ft_rel_ci_lo_pct": 100 * (float(diff_i.mean()) - Z95 * se) / L1,
                "diff_vs_ft_rel_ci_hi_pct": 100 * (float(diff_i.mean()) + Z95 * se) / L1,
                "frac_samples_below_ft": float(np.mean(diff_i < 0)),
            })
        rows.append(row)

    gaps = {r["alpha"]: r for r in rows if r["alpha"] in A_OFF}
    a_b = max(gaps, key=lambda a: gaps[a]["gap"])
    a_min = min(gaps, key=lambda a: gaps[a]["gap"])
    summary = {
        "settings": cfg["settings"],
        "n_episodes_in_sample": int(len(np.unique(groups))),
        "L0": L0, "L1": L1,
        "B": gaps[a_b]["gap"], "alpha_at_B": a_b, "B_over_L1": gaps[a_b]["gap"] / L1,
        "B_interior": max(gaps[a]["gap"] for a in gaps if 0 < a < 1),   # Eq. 8 without the endpoints (always 0)
        "deepest_gap": gaps[a_min]["gap"], "alpha_at_deepest_gap": a_min,
        "deepest_gap_norm": gaps[a_min]["gap_norm"],
        "interference_alphas": [r["alpha"] for r in rows if r["L"] > max(L0, L1)],
        "paired_vs_ft": {
            f"{r['alpha']:.2f}": {k: r[k] for k in ("diff_vs_ft_rel_pct", "diff_vs_ft_rel_ci_lo_pct",
                                                     "diff_vs_ft_rel_ci_hi_pct", "t_vs_ft", "t_vs_ft_iid")}
            for r in rows if r["alpha"] in PAIRED_ALPHAS
        },
    }
    return rows, summary


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
XLABEL = "language mixing coefficient α  (0 = PaliGemma, 1 = fine-tuned VLA)"


def style(ax, ylabel: str, xlabel: str | None = XLABEL) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)


def save(fig, out_dir: pathlib.Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def make_figures(rows: list[dict], out_dir: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "text.color": INK, "pdf.fonttype": 42})
    configs = [c for c in LABELS if any(r["config"] == c for r in rows)]
    by = {c: [r for r in rows if r["config"] == c] for c in configs}

    # 1. L(alpha) per model (small multiples: the two models have different loss scales)
    fig, axes = plt.subplots(1, len(configs), figsize=(4.6 * len(configs), 3.6), squeeze=False)
    for ax, c in zip(axes[0], configs):
        a = np.array([r["alpha"] for r in by[c]])
        L = np.array([r["L"] for r in by[c]])
        se = np.array([r["se"] for r in by[c]])
        ax.fill_between(a, L - Z95 * se, L + Z95 * se, color=COLORS[c], alpha=0.18, linewidth=0)
        ax.plot(a, L, color=COLORS[c], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2, label="L(α), 95% CI")
        ax.plot([0, 1], [L[0], L[-1]], color=INK_2, linewidth=1.2, linestyle="--",
                label="linear path (1−α)L(0) + αL(1)")
        ax.set_title(LABELS[c], loc="left", color=INK)
        ax.set_ylim(bottom=0)
        style(ax, "flow-matching loss on LIBERO (masked)", xlabel=None)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK_2)
    fig.supxlabel(XLABEL, color=INK_2, fontsize=10)
    fig.tight_layout()
    save(fig, out_dir, "fig_loss_curve")
    plt.close(fig)

    # 2. normalised gap, both models on one (unitless) axis
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.axhline(0, color=INK_2, linewidth=1)
    for c in configs:
        a = np.array([r["alpha"] for r in by[c]])
        g = np.array([r["gap_norm"] for r in by[c]])
        se = np.array([r["gap_norm_se"] for r in by[c]])
        ax.fill_between(a, g - Z95 * se, g + Z95 * se, color=COLORS[c], alpha=0.18, linewidth=0)
        ax.plot(a, g, color=COLORS[c], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2, label=LABELS[c])
    ax.text(0.5, -0.03, "below 0 = lower loss than the linear path (no barrier)",
            ha="center", va="top", fontsize=8.5, color=INK_2)
    style(ax, "gap / (L(0) − L(1))")
    ax.set_ylim(top=0.05)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK_2)
    fig.tight_layout()
    save(fig, out_dir, "fig_gap_curve")
    plt.close(fig)

    # 3. paired change vs the fine-tuned VLA, near alpha = 1
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.axhline(0, color=INK_2, linewidth=1)
    offsets = np.linspace(-0.008, 0.008, len(configs))
    for off, c in zip(offsets, configs):
        sel = [r for r in by[c] if r["alpha"] in FIG_PAIRED_ALPHAS]
        a = np.array([r["alpha"] for r in sel]) + off
        d = np.array([r["diff_vs_ft_rel_pct"] for r in sel])
        lo = d - np.array([r["diff_vs_ft_rel_ci_lo_pct"] for r in sel])
        hi = np.array([r["diff_vs_ft_rel_ci_hi_pct"] for r in sel]) - d
        ax.errorbar(a, d, yerr=[lo, hi], fmt="o", color=COLORS[c], markersize=6, elinewidth=1.5,
                    capsize=0, markeredgecolor="white", markeredgewidth=1.2, label=LABELS[c])
        for x, y in zip(a, d):
            ax.annotate(f"{y:+.1f}%", (x, y), xytext=(8 if off > 0 else -8, 0), textcoords="offset points",
                        ha="left" if off > 0 else "right", va="center", fontsize=8, color=INK)
    ax.set_xticks(FIG_PAIRED_ALPHAS)
    ax.set_xlim(0.75, 1.0)
    style(ax, "loss change vs α = 1  (%, 95% CI)")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK_2)
    fig.tight_layout()
    save(fig, out_dir, "fig_paired_vs_ft")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=pathlib.Path, help="loss-basin folder or its .zip")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/loss_basin"))
    parser.add_argument("--configs", nargs="+", default=list(LABELS))
    parser.add_argument("--episodes-jsonl", type=pathlib.Path,
                        help="local copy of LeRobot meta/episodes.jsonl (downloaded from the Hub if omitted)")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    src = Source(args.results.expanduser())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = [], {}
    for config in args.configs:
        cfg = load_config(src, config)
        groups = episode_of_samples(cfg["settings"], args.episodes_jsonl)
        rows, summaries[config] = analyse(cfg, groups, config)
        all_rows += rows

    fields = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(args.out_dir / "loss_basin_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    (args.out_dir / "loss_basin_summary.json").write_text(json.dumps(summaries, indent=2))
    if not args.no_figures:
        make_figures(all_rows, args.out_dir)

    for config, s in summaries.items():
        print(f"\n== {LABELS.get(config, config)}  ({s['n_episodes_in_sample']} demos in the sample)")
        print(f"  B = {s['B']:.4g} at α={s['alpha_at_B']}  |  interior max gap = {s['B_interior']:.4g}  |  "
              f"deepest gap = {s['deepest_gap']:.4g} at α={s['alpha_at_deepest_gap']} "
              f"({s['deepest_gap_norm']:.2f} of L(0)−L(1))  |  interference: {s['interference_alphas'] or 'none'}")
        for a, p in s["paired_vs_ft"].items():
            print(f"  α={a} vs α=1: {p['diff_vs_ft_rel_pct']:+6.2f}%  "
                  f"[{p['diff_vs_ft_rel_ci_lo_pct']:+6.2f}, {p['diff_vs_ft_rel_ci_hi_pct']:+6.2f}]  "
                  f"t={p['t_vs_ft']:+6.2f} (iid t={p['t_vs_ft_iid']:+6.2f})")
    print(f"\nwrote {args.out_dir}/")


if __name__ == "__main__":
    main()
