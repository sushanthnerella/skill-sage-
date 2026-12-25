"""Figures for the TRIPWIRE benchmark.

Static PNG output, so there is no hover layer and a single (light) mode, per
the project's visualisation conventions. Every series carries a direct label at
its end rather than relying on a legend alone, which is also what satisfies the
contrast relief rule for the lighter palette slots.

Figures produced
----------------
    fig1_rollout_error      error and correlation vs rollout step, by regime
    fig2_trigger_traces     trigger scores on one failing trajectory, onset marked
    fig3_lead_times         lead-time distribution per trigger
    fig4_auroc_horizon      AUROC vs prediction horizon
    fig5_cost_vs_lead       measured cost against useful lead time
    fig6_fields             ground truth vs prediction vorticity fields

Usage
-----
    PYTHONPATH=src python3 experiments/make_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.datagen import REGIMES, load_split  # noqa: E402
from tripwire.rollout import rollout_with_triggers  # noqa: E402
from tripwire.train import load_model, make_pairs  # noqa: E402
from tripwire.triggers import TrainingStatistics, build_triggers  # noqa: E402

# --------------------------------------------------------------------------
# Validated categorical palette (light surface). Slot order is the CVD-safety
# mechanism; do not reorder.
# --------------------------------------------------------------------------
SERIES = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
CRITICAL = "#dc3c3d"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "font.family": "sans-serif",
        "figure.dpi": 140,
    }
)


def _style(ax, xlabel="", ylabel="", title=""):
    ax.grid(True, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=10)
    return ax


# --------------------------------------------------------------------------


def fig1_rollout_error(results: dict, out: Path) -> None:
    """Error and correlation against rollout step, one line per regime."""
    summary = results["rollout_summary"]
    regimes = [s for s in ["test_R1", "test_R2", "test_R3"] if s in summary]
    labels = {"test_R1": "R1 in-distribution", "test_R2": "R2 viscosity shift",
              "test_R3": "R3 forcing shift"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for i, split in enumerate(regimes):
        err = np.asarray(summary[split]["mean_error_curve"])
        corr = np.asarray(summary[split]["mean_correlation_curve"])
        steps = np.arange(1, len(err) + 1)
        color = SERIES[i]
        axes[0].plot(steps, err, color=color, zorder=3)
        axes[1].plot(steps, corr, color=color, zorder=3)
        # Direct labels at the line ends satisfy the relief rule.
        axes[0].annotate(labels[split], xy=(steps[-1], err[-1]),
                         xytext=(-4, 4), textcoords="offset points",
                         color=color, fontsize=8, ha="right", weight="bold")
        axes[1].annotate(labels[split], xy=(steps[-1], corr[-1]),
                         xytext=(-4, -10), textcoords="offset points",
                         color=color, fontsize=8, ha="right", weight="bold")

    tol = results["config"]["l2_tolerance"]
    corr_thr = results["config"]["corr_threshold"]
    axes[0].axhline(tol, color=CRITICAL, linestyle="--", linewidth=1.2, zorder=2)
    axes[0].annotate(f"failure tolerance {tol}", xy=(2, tol), xytext=(0, 5),
                     textcoords="offset points", color=CRITICAL, fontsize=8)
    axes[1].axhline(corr_thr, color=CRITICAL, linestyle="--", linewidth=1.2, zorder=2)
    axes[1].annotate(f"correlation threshold {corr_thr}", xy=(2, corr_thr),
                     xytext=(0, -12), textcoords="offset points",
                     color=CRITICAL, fontsize=8)

    _style(axes[0], "rollout step", "relative L2 error",
           "Surrogate error grows with rollout length")
    _style(axes[1], "rollout step", "vorticity correlation",
           "Correlation decays only under distribution shift")
    axes[1].set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(out / "fig1_rollout_error.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig1_rollout_error.png")


def fig2_trigger_traces(traces: dict, onset: int, out: Path) -> None:
    """Every trigger's score on one failing trajectory, with onset marked.

    Scores are standardised to their own in-run range so that seven quantities
    with different units can share one axis. This is a shape comparison -- does
    the signal rise before onset? -- not a magnitude comparison.
    """
    fig, ax = plt.subplots(figsize=(10, 4.8))
    names = list(traces.keys())
    endpoints: list[tuple[float, str, str]] = []

    for i, name in enumerate(names):
        series = np.asarray(traces[name], dtype=float)
        finite = series[np.isfinite(series)]
        if finite.size == 0:
            continue
        lo, hi = np.percentile(finite, 1), np.percentile(finite, 99)
        norm = (series - lo) / max(hi - lo, 1e-12)
        norm = np.clip(norm, -0.05, 1.3)
        steps = np.arange(1, len(norm) + 1)
        color = SERIES[i % len(SERIES)]
        ax.plot(steps, norm, color=color, zorder=3, alpha=0.95)
        endpoints.append((float(norm[-1]), name, color))

    # Nudge end labels apart so they never overlap: walk them in order and
    # push each at least `gap` above the previous one.
    gap = 0.085
    endpoints.sort(key=lambda t: t[0])
    placed: list[float] = []
    for value, _, _ in endpoints:
        y = value if not placed else max(value, placed[-1] + gap)
        placed.append(y)
    for (value, name, color), y in zip(endpoints, placed):
        ax.annotate(name, xy=(len(steps), y), xytext=(8, 0),
                    textcoords="offset points", color=color, fontsize=8,
                    va="center", weight="bold", annotation_clip=False)

    top = max(placed) + 0.12 if placed else 1.3
    if onset >= 0:
        ax.axvline(onset, color=CRITICAL, linestyle="--", linewidth=1.5, zorder=4)
        ax.annotate("failure onset", xy=(onset, top - 0.04), xytext=(-6, 0),
                    textcoords="offset points", color=CRITICAL,
                    fontsize=9, weight="bold", ha="right")

    _style(ax, "rollout step", "trigger score (normalised to own range)",
           "Do the triggers rise before failure, or after?")
    ax.set_xlim(0, len(steps) * 1.26)
    ax.set_ylim(-0.12, top)
    fig.tight_layout()
    fig.savefig(out / "fig2_trigger_traces.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig2_trigger_traces.png")


def fig3_lead_times(rows: list[dict], out: Path, title_suffix: str = "") -> None:
    """Median useful lead time per trigger, sorted. Horizontal bars.

    Bars are the right form here: one magnitude per category, and the
    comparison is between categories rather than over a continuum.
    """
    rows = [r for r in rows if r["median_useful_lead_steps"] == r["median_useful_lead_steps"]]
    rows = sorted(rows, key=lambda r: r["median_useful_lead_steps"])
    if not rows:
        print("  (no finite lead times; skipping fig3)")
        return

    names = [r["trigger"] for r in rows]
    leads = [r["median_useful_lead_steps"] for r in rows]
    rates = [r["useful_detection_rate"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 2.2))
    y = np.arange(len(rows))
    for i, (lead, rate) in enumerate(zip(leads, rates)):
        # Opacity carries detection rate; the number is also printed, so
        # the encoding is never alone.
        ax.barh(i, lead, color=SERIES[0], alpha=0.35 + 0.65 * rate,
                height=0.62, zorder=3)
        ax.annotate(f"{lead:.0f} steps   ({rate:.0%} of failures warned)",
                    xy=(lead, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, color=INK)
    _style(ax, "median lead time (rollout steps before onset)", "",
           f"How much warning does each trigger actually give?{title_suffix}")
    ax.set_xlim(0, max(leads) * 1.55)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_lead_times.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig3_lead_times.png")


def fig4_auroc_horizon(results: dict, key: str, out: Path) -> None:
    """AUROC against prediction horizon, one line per trigger."""
    rows = results["evaluations"].get(key)
    if not rows:
        print("  (no evaluation rows; skipping fig4)")
        return

    horizons = results["config"]["horizons"]
    # summary_row only keeps h=10; re-read the full dicts if present.
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, r in enumerate(rows):
        ys = [r.get(f"auroc_h{h}", r["auroc_h10"]) for h in horizons]
        color = SERIES[i % len(SERIES)]
        ax.plot(horizons, ys, color=color, marker="o", markersize=5, zorder=3)
        ax.annotate(r["trigger"], xy=(horizons[-1], ys[-1]), xytext=(5, 0),
                    textcoords="offset points", color=color, fontsize=8,
                    va="center", weight="bold")

    ax.axhline(0.5, color=AXIS, linestyle=":", linewidth=1.2, zorder=2)
    ax.annotate("chance", xy=(horizons[0], 0.5), xytext=(0, 4),
                textcoords="offset points", color=INK_2, fontsize=8)
    _style(ax, "prediction horizon h (steps)",
           "AUROC for 'fails within h steps'",
           "Discrimination against normal operation")
    ax.set_xlim(horizons[0] - 1, horizons[-1] * 1.3)
    fig.tight_layout()
    fig.savefig(out / "fig4_auroc_horizon.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig4_auroc_horizon.png")


def fig5_cost_vs_lead(rows: list[dict], surrogate_ms: float, out: Path) -> None:
    """Measured cost against useful lead time.

    Single series with direct labels rather than seven hues: a scatter uses the
    all-pairs colour gate, which caps a categorical palette at three slots.
    Labels carry identity instead, which is clearer here anyway.
    """
    rows = [r for r in rows if r["median_useful_lead_steps"] == r["median_useful_lead_steps"]]
    if not rows:
        print("  (no finite lead times; skipping fig5)")
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    # Marker area carries the useful-detection rate, and the rate is also
    # printed next to each label. A long lead time measured on a quarter of
    # trajectories is not comparable to the same lead on nearly all of them,
    # and plotting lead alone would put an almost-useless detector in the
    # most flattering corner of the chart.
    rows = sorted(rows, key=lambda r: r["median_useful_lead_steps"])
    placed: list[tuple[float, float]] = []
    for r in rows:
        x = max(r["ms_per_step"], 1e-3)
        y = r["median_useful_lead_steps"]
        rate = r["useful_detection_rate"]
        ax.scatter(x, y, s=60 + 320 * rate, color=SERIES[0],
                   alpha=0.30 + 0.60 * rate, edgecolors=SURFACE,
                   linewidths=2, zorder=3)

        # Push the label down if it would land on one already placed.
        dy = 4
        for px, py in placed:
            if abs(np.log10(x) - np.log10(px)) < 0.25 and abs(y - py) < 9:
                dy = -14
        placed.append((x, y))
        ax.annotate(f"{r['trigger']}  ({rate:.0%} warned)", xy=(x, y),
                    xytext=(13, dy), textcoords="offset points",
                    fontsize=8.5, color=INK)

    ax.axvline(surrogate_ms, color=CRITICAL, linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate(f"surrogate step {surrogate_ms:.1f} ms",
                xy=(surrogate_ms, ax.get_ylim()[0]), xytext=(6, 14),
                textcoords="offset points", color=CRITICAL, fontsize=8,
                weight="bold", rotation=90)

    ax.set_xscale("log")
    ax.set_xlim(right=ax.get_xlim()[1] * 3.2)
    _style(ax, "measured detector cost (ms per step, log scale)",
           "median useful lead time (steps)",
           "What does the warning cost? Marker size = share of failures warned")
    fig.tight_layout()
    fig.savefig(out / "fig5_cost_vs_lead.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig5_cost_vs_lead.png")


def fig7_reversal(boot: dict, out: Path) -> None:
    """Detection rates with bootstrap intervals, and the reversal statistic.

    A dot-and-interval (forest) plot is the right form: the quantity is an
    estimate with uncertainty, and the comparison is between categories. Bars
    would imply a magnitude from a zero baseline that a rate difference does
    not have.

    Two regimes means two categorical slots, which clears the colour gate
    comfortably; both are direct-labelled in the header rather than via a
    legend.
    """
    per = boot.get("per_trigger", {})
    r1, r2 = "test_R2", "test_R3"
    if r1 not in per or r2 not in per:
        print("  (bootstrap lacks both regimes; skipping fig7)")
        return

    triggers = [t for t in per[r1] if t in per[r2]]
    # Order by how strongly the trigger separates the two regimes, so the
    # reversal is visible as the longest connector in the plot.
    def spread(t):
        a = per[r1][t]["useful_detection_rate"]["point"] or 0.0
        b = per[r2][t]["useful_detection_rate"]["point"] or 0.0
        return -(abs(a - b))
    triggers = sorted(triggers, key=spread)

    rev = boot.get("reversal") or {}
    has_rev = "reversal" in rev
    fig, axes = plt.subplots(
        1, 2 if has_rev else 1,
        figsize=(13 if has_rev else 8.5, 0.52 * len(triggers) + 2.6),
        gridspec_kw={"width_ratios": [2.1, 1]} if has_rev else None,
    )
    ax = axes[0] if has_rev else axes

    y = np.arange(len(triggers))
    offset = 0.17
    for j, (split, color, label) in enumerate(
        [(r1, SERIES[0], "R2 viscosity shift"), (r2, SERIES[1], "R3 forcing shift")]
    ):
        yy = y + (offset if j == 0 else -offset)
        pts, los, his = [], [], []
        for t in triggers:
            d = per[split][t]["useful_detection_rate"]
            pts.append(d["point"] if d["point"] is not None else np.nan)
            los.append(d["ci_lo"] if d["ci_lo"] is not None else np.nan)
            his.append(d["ci_hi"] if d["ci_hi"] is not None else np.nan)
        pts, los, his = np.array(pts), np.array(los), np.array(his)
        ax.hlines(yy, los, his, color=color, linewidth=2.2, zorder=3,
                  label=label)
        ax.scatter(pts, yy, s=52, color=color, zorder=4,
                   edgecolors=SURFACE, linewidths=1.5)

    ax.set_yticks(y)
    ax.set_yticklabels(triggers, fontsize=9, color=INK)
    ax.set_xlim(-0.03, 1.03)
    _style(ax, "useful detection rate (95% bootstrap CI)", "",
           "Share of failures warned before onset")
    ax.grid(axis="y", visible=False)
    # Two series, so a legend is required for identity; placed in the empty
    # upper-right rather than over the title.
    ax.legend(loc="upper right", fontsize=8.5, labelcolor="linecolor")

    if has_rev:
        ax2 = axes[1]
        items = [("d1  (R2)", rev["diff_regime_1"], INK_2),
                 ("d2  (R3)", rev["diff_regime_2"], INK_2),
                 ("reversal\nd1 - d2", rev["reversal"], CRITICAL)]
        yy = np.arange(len(items))[::-1]
        for (name, d, color), ypos in zip(items, yy):
            lo = d["ci_lo"] if d["ci_lo"] is not None else np.nan
            hi = d["ci_hi"] if d["ci_hi"] is not None else np.nan
            pt = d["point"] if d["point"] is not None else np.nan
            ax2.hlines(ypos, lo, hi, color=color, linewidth=2.6, zorder=3)
            ax2.scatter([pt], [ypos], s=70, color=color, zorder=4,
                        edgecolors=SURFACE, linewidths=1.5)
            ax2.annotate(f"{pt:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                         xy=(pt, ypos), xytext=(0, 11),
                         textcoords="offset points", ha="center",
                         fontsize=8, color=color)

        ax2.axvline(0, color=AXIS, linestyle=":", linewidth=1.4, zorder=2)
        ax2.set_yticks(yy)
        ax2.set_yticklabels([n for n, _, _ in items], fontsize=9, color=INK)
        ax2.set_ylim(-0.6, len(items) - 0.4)
        p = rev["reversal"].get("bootstrap_p_value")
        a, b = rev.get("trigger_a", "A"), rev.get("trigger_b", "B")
        _style(ax2, f"D({a}) - D({b})", "",
               f"Reversal test   (bootstrap p = {p})")
        ax2.grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(out / "fig7_reversal.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig7_reversal.png")


def fig6_fields(truth: np.ndarray, pred: np.ndarray, steps: list[int],
                out: Path) -> None:
    """Vorticity fields: truth, prediction, and error, at several steps.

    A diverging ramp is correct for vorticity -- it has a meaningful zero
    (no rotation) and a sign (direction of spin) -- so the midpoint is neutral
    grey and the two arms are the warm/cool poles.
    """
    n_cols = len(steps)
    fig, axes = plt.subplots(3, n_cols, figsize=(2.3 * n_cols, 6.9))
    if n_cols == 1:
        axes = axes.reshape(3, 1)

    vmax = float(np.abs(truth[steps]).max())
    for j, step in enumerate(steps):
        err = pred[step] - truth[step]
        emax = max(float(np.abs(err).max()), 1e-9)
        for i, (field, scale, label) in enumerate(
            [(truth[step], vmax, "ground truth"),
             (pred[step], vmax, "surrogate"),
             (err, emax, "error")]
        ):
            ax = axes[i, j]
            ax.imshow(field, cmap="RdBu_r", vmin=-scale, vmax=scale,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_ylabel(label, fontsize=9, color=INK)
        axes[0, j].set_title(f"step {step}", fontsize=9, color=INK_2,
                             loc="center", pad=6)

    fig.suptitle("Vorticity: ground truth, surrogate prediction, and error",
                 fontsize=11, color=INK, weight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "fig6_fields.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig6_fields.png")


# --------------------------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description="Make TRIPWIRE figures")
    p.add_argument("--results", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--regime", default="test_R2")
    p.add_argument("--far", type=float, default=None,
                   help="False-alarm budget to feature. Defaults to the first "
                        "one the benchmark ran.")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.results.read_text())
    print("[figures] writing to", args.out)

    fig1_rollout_error(results, args.out)

    # Pick the headline evaluation key: correlation onset, chosen regime,
    # tightest false-alarm budget.
    far = args.far if args.far is not None else results["config"]["target_fars"][0]
    key = f"corr/{args.regime}/far{far}"
    if key not in results["evaluations"]:
        candidates = [k for k in results["evaluations"] if args.regime in k]
        key = candidates[0] if candidates else next(iter(results["evaluations"]), "")
    rows = results["evaluations"].get(key, [])
    print(f"[figures] headline key: {key}")

    fig3_lead_times(rows, args.out, f"  ({args.regime}, FAR {far})")
    fig4_auroc_horizon(results, key, args.out)
    fig5_cost_vs_lead(
        rows, results["surrogate"]["seconds_per_step"] * 1000, args.out
    )

    boot_path = args.results.with_name("bootstrap.json")
    if boot_path.exists():
        fig7_reversal(json.loads(boot_path.read_text()), args.out)
    else:
        print(f"  (no {boot_path.name}; run bootstrap_analysis.py for fig7)")

    # --- qualitative figures need a fresh rollout with states kept ---
    print("[figures] re-running one rollout for qualitative figures...")
    model, normalizer, _ = load_model(args.checkpoints / "surrogate.pt")
    ensemble = []
    for path in sorted(args.checkpoints.glob("ensemble_*.pt")):
        member, _, _ = load_model(path)
        ensemble.append(member)
    if ensemble:
        ensemble = [model] + ensemble

    train_traj, times = load_split("train", args.data)
    dt = float(times[1] - times[0])
    x_train, _ = make_pairs(train_traj)
    idx = np.linspace(0, len(x_train) - 1, min(800, len(x_train))).astype(int)
    stats = TrainingStatistics(x_train[idx].astype(np.float64))
    regime = REGIMES["R1"]
    triggers = build_triggers(
        stats, model, normalizer,
        ensemble_models=ensemble or None,
        viscosity=regime.viscosity,
        forcing=regime.forcing(train_traj.shape[-1]),
        dt=dt,
    )

    traj, _ = load_split(args.regime, args.data)
    res = rollout_with_triggers(
        model, normalizer, traj[0], triggers=triggers,
        n_steps=results["config"]["n_steps"], collect_states=True
    )
    onset = res.onset_corr(results["config"]["corr_threshold"])
    print(f"[figures] example trajectory onset (correlation): {onset}")

    fig2_trigger_traces(res.trigger_scores, onset, args.out)

    pred = res.meta["states"]
    truth = traj[0][1 : pred.shape[0] + 1].astype(np.float64)
    n = pred.shape[0]
    steps = [0, n // 4, n // 2, min(n - 1, int(n * 0.75)), n - 1]
    fig6_fields(truth, pred, steps, args.out)

    print("[figures] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
