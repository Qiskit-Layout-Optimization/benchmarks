"""Build the report figures from the saved benchmark and hardware results.

Usage: python figures/make_figures.py [RESULTS_DIR]
RESULTS_DIR defaults to ../results-bundle relative to this script. PDFs are written next to
this script.
"""

import csv
import glob
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results-bundle"
OUT = Path(__file__).resolve().parent

# Reference categorical palette, slots 1-3 in fixed order (validated all-pairs for scatter).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
COLUMN = 3.5  # IEEE single-column width, inches

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if os.getenv("FIGURE_PREVIEW_DIR"):
        fig.savefig(Path(os.environ["FIGURE_PREVIEW_DIR"]) / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---------------------------------------------------------------- Fig. 1: NLL change by width
def fig_nll_by_width():
    rows = read(RESULTS / "final-aggregate-nighthawk" / "circuits.csv")
    bands = [(0, 20), (21, 40), (41, 60), (61, 80), (81, 100)]
    clip = 60
    panels = [("post", "Post-layout"), ("initial", "Initial layout")]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN * 2, 2.1), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (mode, title) in zip(axes, panels):
        for offset, (cand, label, color, marker) in zip(
            (-1.6, 1.6), (("glasgow", "Glasgow", BLUE, "o"), ("vf3", "VF3L", ORANGE, "s"))
        ):
            sel = [r for r in rows if r["mode"] == mode and r["candidate"] == cand
                   and r["mean_relative_nll_change"] not in ("", None)]
            x = np.array([int(r["size"]) for r in sel], dtype=float)
            y = np.array([100 * float(r["mean_relative_nll_change"]) for r in sel])
            shown = np.clip(y, -clip, clip)
            ax.scatter(x + offset + rng.uniform(-0.8, 0.8, len(x)), shown, s=9, marker=marker,
                       color=color, alpha=0.6, linewidths=0, label=label)
            for xi, yi in zip(x[y > clip], y[y > clip]):
                ax.annotate(f"+{yi:.0f}%", (xi + offset, clip), xytext=(3, -1), textcoords="offset points",
                            fontsize=5.5, color=INK2, va="top")
            centers, means = [], []
            for lo, hi in bands:
                m = (x >= lo) & (x <= hi)
                if m.any():
                    centers.append((lo + hi) / 2 + offset)
                    means.append(y[m].mean())
            ax.plot(centers, means, color=color, lw=1.2, marker=marker, ms=4, mec="white", mew=0.8)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylim(-clip * 0.92, clip * 1.05)
        ax.set_xlim(0, 108)
        ax.set_xticks([10, 20, 30, 40, 60, 80, 100])
        ax.set_xlabel("Circuit width (qubits)")
        ax.set_title(title, loc="left", color=INK)
    axes[0].set_ylabel("Mean NLL change vs VF2 (%)")
    axes[0].legend(loc="upper left", handletextpad=0.3)
    save(fig, "fig_nll_by_width")


# ---------------------------------------------------------------- Fig. 2: compile-time ratio
def fig_compile_time():
    rows = read(RESULTS / "final-aggregate-nighthawk" / "pairs.csv")
    bands = [("≤30", lambda n: n <= 30), ("31–60", lambda n: 30 < n <= 60), (">60", lambda n: n > 60)]
    series = [("post", "glasgow", "Glasgow post", BLUE), ("initial", "glasgow", "Glasgow initial", AQUA),
              ("post", "vf3", "VF3L post", ORANGE)]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    width = 0.24
    timeouts = {}
    for j, (mode, cand, label, color) in enumerate(series):
        for i, (band, test) in enumerate(bands):
            sel = [r for r in rows if r["mode"] == mode and r["candidate"] == cand and test(int(r["size"]))]
            done = [float(r["candidate_compile_seconds"]) / float(r["vf2_compile_seconds"])
                    for r in sel if r["candidate_status"] == "completed" and r["vf2_status"] == "completed"
                    and r["candidate_compile_seconds"] and r["vf2_compile_seconds"]]
            timeouts[(label, band)] = sum(r["candidate_status"] == "timeout" for r in sel)
            pos = i + (j - 1) * width
            bp = ax.boxplot([done], positions=[pos], widths=width * 0.85, whis=(5, 95),
                            showfliers=True, patch_artist=True, manage_ticks=False,
                            flierprops=dict(marker=".", ms=2, mfc=color, mec="none", alpha=0.6),
                            medianprops=dict(color=INK, lw=1),
                            whiskerprops=dict(color=color, lw=0.8), capprops=dict(color=color, lw=0.8),
                            boxprops=dict(facecolor=color, edgecolor="white", lw=0.8, alpha=0.85))
            n_to = timeouts[(label, band)]
            if n_to:
                ax.text(pos, 0.42, f"{n_to}\nt/o", ha="center", va="bottom", fontsize=5.5, color=INK2)
        ax.plot([], [], color=color, lw=5, label=label)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.4, 120)
    ax.set_xticks(range(len(bands)), [b for b, _ in bands])
    ax.set_xlabel("Circuit width (qubits)")
    ax.set_ylabel("Compile time / VF2")
    ax.legend(loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2)
    save(fig, "fig_compile_time")
    return timeouts


# ---------------------------------------------------------------- hardware helpers
HW_RUNS = [("A", "hw-mirror-20261204", None), ("B", "hw-mirror-202612041800", None),
           ("C", "hw-mirror-dd-202612041901", "dd_off")]


def hw_rows(run_dir, arm):
    rows = read(RESULTS / run_dir / "results.csv")
    if arm is not None:
        rows = [r for r in rows if r.get("arm") == arm]
    return rows


# ---------------------------------------------------------------- Fig. 3: predicted vs measured
def fig_predicted_vs_measured():
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN * 2, 2.5), sharey=True)
    floor = 1e-3
    for ax, key, title in zip(axes, ("predicted_fidelity", "predicted_fidelity_with_idle"),
                              ("Gate errors only", "Gate errors + idle decoherence")):
        allx, ally = [], []
        for (name, run_dir, arm), color, marker in zip(HW_RUNS, (BLUE, ORANGE, AQUA), ("o", "s", "^")):
            pts = [(float(r[key]), float(r["measured_success"])) for r in hw_rows(run_dir, arm)
                   if r[key] not in ("", None) and float(r[key]) > 0]
            x = np.array([p[0] for p in pts])
            y = np.maximum(np.array([p[1] for p in pts]), floor)
            allx += list(x)
            ally += [p[1] for p in pts]
            label = f"Run {name}" + (" (DD off)" if arm else "")
            ax.scatter(x, y, s=12, marker=marker, color=color, alpha=0.8, edgecolors="white",
                       linewidths=0.4, label=label)
        from scipy.stats import spearmanr
        rho = spearmanr(allx, ally).statistic
        lim = (floor, 1.05)
        ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(5e-3, 1.05)
        ax.set_ylim(*lim)
        ax.set_xlabel("Estimated fidelity")
        ax.set_title(f"{title}  (Spearman ρ = {rho:.2f})", loc="left", color=INK)
        ax.text(0.012, 0.016, "y = x", color=INK2, fontsize=6.5)
    axes[0].set_ylabel("Measured success P(0…0)")
    axes[0].legend(loc="upper left", handletextpad=0.2)
    save(fig, "fig_predicted_vs_measured")


# ---------------------------------------------------------------- Fig. 4: Glasgow vs VF2 on hardware
SCALING_RUN = "hw-mirror-scaling-202612092252"


def _glasgow_pairs(run_dir, arm):
    by = {}
    for r in hw_rows(run_dir, arm):
        by.setdefault(r["circuit"], {})[r["config"]] = r
    return [(float(v["vf2_vf2"]["measured_success"]), float(v["vf2_glasgow"]["measured_success"]))
            for v in by.values() if "vf2_vf2" in v and "vf2_glasgow" in v]


def _diag_axes(ax, floor):
    ax.plot((floor, 1), (floor, 1), color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(floor * 0.8, 1)
    ax.set_ylim(floor * 0.8, 1)
    ax.set_aspect("equal")
    ax.text(0.03, 0.97, "Glasgow better", transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color=INK2)
    ax.text(0.97, 0.01, "VF2++ better", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color=INK2)


def fig_hw_glasgow_vs_vf2():
    floor = 1e-3
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.95), sharey=True)
    panels = [
        ("Runs A–C, 20–60 qubits", [("hw-mirror-20261204", None, "Run A"), ("hw-mirror-202612041800", None, "Run B"),
                                     ("hw-mirror-dd-202612041901", "dd_on", "Run C (DD on)")]),
        ("Run D, 10–40 qubits", [(SCALING_RUN, "dd_off", "DD off"), (SCALING_RUN, "dd_on", "DD on")]),
    ]
    for ax, (title, runs) in zip(axes, panels):
        for (run_dir, arm, label), color, marker in zip(runs, (BLUE, ORANGE, AQUA), ("o", "s", "^")):
            pairs = _glasgow_pairs(run_dir, arm)
            ax.scatter(np.maximum([p[0] for p in pairs], floor), np.maximum([p[1] for p in pairs], floor),
                       s=14, marker=marker, color=color, alpha=0.85, edgecolors="white", linewidths=0.4,
                       label=label)
        _diag_axes(ax, floor)
        ax.set_xlabel("VF2++ success")
        ax.set_title(title, loc="left", color=INK, fontsize=6.5)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
        ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.1), handletextpad=0.05, fontsize=5.5,
                  borderaxespad=0.1, labelspacing=0.2)
    axes[0].set_ylabel("Glasgow success")
    save(fig, "fig_hw_glasgow_vs_vf2")


# ---------------------------------------------------------------- Fig. 5: DD gain vs idle NLL
def _dd_points(run_dir, config):
    by = {}
    for r in read(RESULTS / run_dir / "results.csv"):
        by.setdefault((r["circuit"], r["config"]), {})[r["arm"]] = r
    pts = []
    for (c, k), v in by.items():
        if k != config or "dd_on" not in v or "dd_off" not in v:
            continue
        pts.append((float(v["dd_off"]["idle_nll"]),
                    100 * (float(v["dd_on"]["measured_success"]) - float(v["dd_off"]["measured_success"]))))
    return pts


def fig_dd_gain():
    configs = [("blind_vf2", "Calibration-blind", ORANGE, "s"), ("vf2_vf2", "VF2++", BLUE, "o"),
               ("vf2_glasgow", "Glasgow", AQUA, "^")]
    panels = [("Run C (rule chosen)", "hw-mirror-dd-202612041901"),
              ("Run D (rule fixed)", SCALING_RUN)]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.0), sharey=True)
    for ax, (title, run_dir) in zip(axes, panels):
        for cfg, label, color, marker in configs:
            pts = _dd_points(run_dir, cfg)
            if not pts:
                continue
            ax.scatter([max(p[0], 1e-3) for p in pts], [p[1] for p in pts], s=9, marker=marker, color=color,
                       alpha=0.85, edgecolors="white", linewidths=0.4, label=label)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0.08, color=INK2, lw=0.8, ls=":")
        ax.text(0.088, 23, "0.08", fontsize=5.5, color=INK2, va="top")
        ax.set_xscale("log")
        ax.set_xlim(1.5e-3, 3)
        ax.set_ylim(-24, 24)
        ax.set_xticks([1e-2, 1e-1, 1])
        ax.set_xlabel("Estimated idle NLL")
        ax.set_title(title, loc="left", color=INK, fontsize=6.5)
    axes[0].set_ylabel("DD on − off (points)")
    axes[0].legend(loc="upper left", handletextpad=0.05, fontsize=5.5, borderaxespad=0.1, labelspacing=0.2)
    save(fig, "fig_dd_gain")


# ---------------------------------------------------------------- Fig. 6: width scaling, model / Aer / hardware
FAMILIES = [("pauli_two_design_one_layer", "Pauli Two Design (1 layer)"), ("planted_tree", "Planted tree"),
            ("ring", "Ring"), ("graph_state_path", "Path graph state")]


def fig_width_scaling():
    rows = read(RESULTS / SCALING_RUN / "results.csv")
    sim = {(r["circuit"], r["config"]): float(r["simulated_success"])
           for r in read(RESULTS / SCALING_RUN / "simulation.csv")}
    fig, axes = plt.subplots(1, 4, figsize=(COLUMN * 2, 2.0), sharey=True)
    for ax, (family, title) in zip(axes, FAMILIES):
        sel = sorted((r for r in rows if r["family"] == family and r["config"] == "vf2_vf2"),
                     key=lambda r: int(r["size"]))
        off = [r for r in sel if r["arm"] == "dd_off"]
        on = {r["circuit"]: r for r in sel if r["arm"] == "dd_on"}
        x = [int(r["size"]) for r in off]
        ax.plot(x, [float(r["predicted_fidelity_with_idle"]) for r in off], color=INK2, lw=1, ls="--",
                label="Model (gate + idle)")
        xs = [int(r["size"]) for r in off if (r["circuit"], "vf2_vf2") in sim]
        ax.plot(xs, [sim[(r["circuit"], "vf2_vf2")] for r in off if (r["circuit"], "vf2_vf2") in sim],
                color=BLUE, lw=1.2, marker="o", ms=3.5, mec="white", mew=0.5, label="Aer simulation")
        ax.plot(x, [float(r["measured_success"]) for r in off], color=ORANGE, lw=1.2, marker="s", ms=3.5,
                mec="white", mew=0.5, label="Hardware, DD off")
        ax.plot(x, [float(on[r["circuit"]]["measured_success"]) for r in off], color=AQUA, lw=1.2, marker="^",
                ms=3.5, mec="white", mew=0.5, label="Hardware, DD on")
        ax.set_xticks([10, 20, 30, 40])
        ax.set_ylim(0, 1)
        ax.set_xlabel("Width (qubits)")
        ax.set_title(title, loc="left", color=INK, fontsize=7)
    axes[0].set_ylabel("Success P(0…0)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig_width_scaling")


# ---------------------------------------------------------------- Fig. 7: shot scaling
def fig_shot_scaling():
    from statistics import median
    rows = [r for r in read(RESULTS / SCALING_RUN / "shot_scaling.csv") if r["arm"] in ("dd_off", "dd_on")]
    total = 4000
    shots = sorted({int(r["shots"]) for r in rows if int(r["shots"]) < total})
    emp = [100 * median(float(r["estimate_std"]) for r in rows if int(r["shots"]) == n) for n in shots]
    binom = [100 * median(float(r["binomial_std"]) for r in rows if int(r["shots"]) == n) for n in shots]
    fpc = [b * math.sqrt((total - n) / (total - 1)) for b, n in zip(binom, shots)]
    for n, e, b, f in zip(shots, emp, binom, fpc):
        print(f"shots {n}: resampled {e:.2f}  binomial {b:.2f}  corrected {f:.2f}")
    fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
    ax.plot(shots, binom, color=INK2, lw=1, ls="--", label="Binomial $\\sqrt{p(1-p)/n}$")
    ax.plot(shots, fpc, color=INK2, lw=1, ls=":", label="Binomial, without replacement")
    ax.plot(shots, emp, color=BLUE, lw=1.2, marker="o", ms=4, mec="white", mew=0.6,
            label="Resampled hardware counts")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(shots, [str(n) for n in shots])
    ax.minorticks_off()
    ax.set_xlabel("Shots per estimate")
    ax.set_ylabel("Median std. of success (points)")
    ax.legend(loc="lower left", handletextpad=0.4)
    save(fig, "fig_shot_scaling")


# ---------------------------------------------------------------- Fig. 8: classical resource scaling
def fig_resource_scaling():
    import json
    from statistics import median
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.9))
    # (a) compile CPU time on the dedicated node, ibm_rensselaer, seed 42 with the time limit
    rows = read(RESULTS / "tl-seed42-nighthawk" / "summary.csv")
    bands = [(10, 20), (21, 40), (41, 60), (61, 80), (81, 100)]
    series = [("vf2", "initial", "VF2", INK2, "D"), ("glasgow", "post", "Glasgow post", BLUE, "o"),
              ("glasgow", "initial", "Glasgow initial", AQUA, "^"), ("vf3", "post", "VF3L post", ORANGE, "s")]
    ax = axes[0]
    for alg, mode, label, color, marker in series:
        xs, ys = [], []
        for lo, hi in bands:
            t = [float(r["compile_wall_seconds"]) for r in rows if r["algorithm"] == alg and r["mode"] == mode
                 and r["status"] == "completed" and lo <= int(r["size"]) <= hi]
            if t:
                xs.append((lo + hi) / 2)
                ys.append(median(t))
        ax.plot(xs, ys, color=color, lw=1.2, marker=marker, ms=3, mec="white", mew=0.5, label=label)
    ax.set_ylim(0, None)
    ax.set_xticks([20, 50, 90])
    ax.set_xlabel("Width (qubits)")
    ax.set_ylabel("Median time (s)")
    ax.set_title("(a) Transpilation", loc="left", color=INK, fontsize=6.5)
    ax.legend(loc="upper left", handletextpad=0.2, fontsize=5.5, borderaxespad=0.1, labelspacing=0.2,
              handlelength=1.5)
    # (b) Aer statevector simulation, 64 cores
    sim = json.loads((RESULTS / SCALING_RUN / "simulated.json").read_text())["circuits"]
    by = {}
    for c in sim.values():
        by.setdefault(c["active_qubits"], []).append(c)
    q = sorted(by)
    ax = axes[1]
    ax.plot(q, [median(c["cpu_seconds"] for c in by[n]) for n in q], color=BLUE, lw=1.2, marker="o", ms=3,
            mec="white", mew=0.5, label="CPU time")
    ax.plot(q, [median(c["wall_seconds"] for c in by[n]) for n in q], color=ORANGE, lw=1.2, marker="s", ms=3,
            mec="white", mew=0.5, label="Wall time")
    ax.set_yscale("log")
    ax.set_xticks([10, 14, 18])
    ax.set_xlabel("Simulated qubits")
    ax.set_title("(b) Aer simulation", loc="left", color=INK, fontsize=6.5)
    ax.legend(loc="upper left", handletextpad=0.2, fontsize=5.5, borderaxespad=0.1, labelspacing=0.2,
              handlelength=1.5)
    save(fig, "fig_resource_scaling")


if __name__ == "__main__":
    fig_nll_by_width()
    print("timeouts", fig_compile_time())
    fig_predicted_vs_measured()
    fig_hw_glasgow_vs_vf2()
    fig_dd_gain()
    fig_width_scaling()
    fig_shot_scaling()
    fig_resource_scaling()
