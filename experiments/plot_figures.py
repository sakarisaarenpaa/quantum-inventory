"""Draw the figures in figures/ from the CSVs the experiment scripts write.

    python experiments/plot_figures.py            # every figure whose data exists
    python experiments/plot_figures.py 02 09      # just these
    python experiments/plot_figures.py --pdf      # also write vector PDFs

Figure NN reads results/NN_*.csv from script NN_*.py; figures with missing
CSVs are skipped with a message. Plotting only: no quantum simulation here.

Colors follow the entity across all figures: blue = quantum (QAE, the XY
annealer, the tail-heavy family), green = classical Monte Carlo (and the
penalty annealer, the gaussian-like family), magenta and yellow = third and
fourth series, always labeled directly. Exact values are near-black, dashed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import RESULTS, read_csv

FIGURES = Path(__file__).resolve().parents[1] / "figures"
FORMATS = ["png"]

BLUE, GREEN, MAGENTA, YELLOW = "#2a78d6", "#008300", "#e87ba4", "#eda100"
BLUE_RAMP = ["#86b6ef", "#2a78d6", "#0d366b"]          # ordinal light->dark
INK, SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": SECONDARY,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": SECONDARY,
        "ytick.labelcolor": SECONDARY,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "figure.constrained_layout.use": True,
    }
)


read = read_csv


def save(fig, stem: str) -> None:
    for ext in FORMATS:
        fig.savefig(FIGURES / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{stem}.{'/.'.join(FORMATS)}")


def sci(x: float) -> str:
    """3e-06 -> '3\\times10^{-6}' (mathtext); exact powers of ten drop the 1x."""
    mant, exp = f"{x:.0e}".split("e")
    exp = int(exp)
    return f"10^{{{exp}}}" if mant == "1" else f"{mant}\\times10^{{{exp}}}"


def slope(xs, ys) -> float:
    """Least-squares slope of log(ys) against log(xs)."""
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def panel_tag(ax, tag: str) -> None:
    ax.text(-0.13, 1.06, tag, transform=ax.transAxes, fontsize=10,
            fontweight="bold", color=INK, va="bottom")


# ---------------------------------------------------------------- fig 1: econ
def fig01_pooling_economics() -> None:
    rows = read("01_pooling_vs_correlation.csv")
    fam_color = {"tail-heavy": BLUE, "gaussian-like": GREEN}
    cost_style = {
        "lumpy recourse (Kd=1.0, ce=0.6)": ("-", 1.0),
        "moderate recourse (Kd=0.6, ce=0.4)": ("--", 0.55),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for fam, color in fam_color.items():
        for cost, (ls, alpha) in cost_style.items():
            pts = [r for r in rows if r["family"] == fam and r["costs"] == cost]
            corr = [float(r["correlation"]) for r in pts]
            axes[0].plot(corr, [float(r["pooling_premium"]) for r in pts],
                         ls, color=color, alpha=alpha, marker="o", ms=3)
            axes[1].step(corr, [int(r["y0_star"]) for r in pts], where="mid",
                         color=color, alpha=alpha, ls=ls)
    # direct labels instead of a 4-row legend
    axes[0].text(0.345, 0.25, "tail-heavy", color=BLUE, fontsize=8, va="bottom")
    axes[0].text(0.47, 0.22, "gaussian-like", color=GREEN, fontsize=8, ha="right", va="top")
    axes[0].text(0.18, 1.52, "moderate recourse (dashed)", color=SECONDARY, fontsize=7)
    axes[0].text(0.005, 0.36, "lumpy recourse (solid)", color=SECONDARY, fontsize=7)
    axes[0].set_ylim(0.1, 1.7)
    axes[0].set_xlabel("achieved pairwise demand correlation")
    axes[0].set_ylabel("pooling premium  $o_{y_0=0} - o^*$")
    axes[0].set_title("Value of the DC reserve falls with correlation")
    panel_tag(axes[0], "a")

    axes[1].set_xlabel("achieved pairwise demand correlation")
    axes[1].set_ylabel("optimal DC reserve $y_0^*$")
    axes[1].set_yticks([2, 3])
    axes[1].set_ylim(1.7, 3.3)
    axes[1].set_title("Only tail dependence changes $y_0^*$")
    axes[1].annotate("tail-heavy, lumpy", xy=(0.32, 2.0), xytext=(0.1, 2.3),
                     color=BLUE, fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    panel_tag(axes[1], "b")
    save(fig, "fig01_pooling_economics")


# ---------------------------------------------- fig 2: QAE vs MC convergence
def baseline_cost_span_and_amplitude() -> tuple[float, float]:
    """(qu - ql, a) of the exact-cost oracle at the baseline optimizer x*."""
    from quantum_inventory.classical.exact import expected_value_function, q_bounds, solve
    from quantum_inventory.config import load_instance
    from quantum_inventory.cost_tables import all_store_tables

    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    tables = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    ql, qu = q_bounds(inst.model, tables, x.y0)
    phi = expected_value_function(inst.model, tables, x.y0)
    return qu - ql, (phi - ql) / (qu - ql)


def fig02_estimator_convergence() -> None:
    rows = read("02_qae_vs_mc.csv")
    iqae = [(float(r["oracle_calls"]), float(r["rmse_phi"])) for r in rows
            if r["series"] == "iqae"]
    mc = [(float(r["oracle_calls"]), float(r["rmse_phi"])) for r in rows
          if r["series"] == "mc"]
    fig, ax = plt.subplots(figsize=(4.1, 3.2))
    mx, my = zip(*mc, strict=True)
    qx, qy = zip(*sorted(set(iqae)), strict=True)   # drop the eps-duplicate point
    # ancilla-sampling limit: measuring the ORACLE ENCODING M times is a
    # Bernoulli(a) experiment — noisier than classical MC on raw q values,
    # whose per-sample std is ~3x smaller (information lost in the 0/1 bit)
    span, a_exact = baseline_cost_span_and_amplitude()
    span_std = span * np.sqrt(a_exact * (1 - a_exact))
    grid = np.array([min(mx), max(mx)])
    ax.loglog(grid, span_std / np.sqrt(grid), "--", color=MUTED, lw=1.0)
    ax.text(1.4e3, 0.42, "ancilla sampling\n(Bernoulli encoding)", color=MUTED,
            fontsize=7)
    ax.loglog(mx, my, "o-", color=GREEN,
              label=f"classical MC (slope ${slope(mx, my):.2f}$)")
    ax.loglog(qx, qy, "s-", color=BLUE,
              label=f"IQAE (slope ${slope(qx[1:], qy[1:]):.2f}$ after $k=0$)")
    ax.loglog(grid, my[0] * (grid / mx[0]) ** -0.5, ":", color=MUTED, lw=1.0)
    amp = np.array([qx[1], max(mx)])
    ax.loglog(amp, qy[1] * (amp / qx[1]) ** -1.0, ":", color=MUTED, lw=1.0)
    ax.text(5e3, 0.068, r"$\propto M^{-1/2}$", color=MUTED, fontsize=8, va="center")
    ax.text(4.5e3, 0.013, r"$\propto M^{-1}$", color=MUTED, fontsize=8, va="center")
    ax.annotate("$k=0$ round only\n(no amplification yet)", xy=(qx[0], qy[0]),
                xytext=(105, 0.016), color=SECONDARY, fontsize=7,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.set_xlabel("oracle calls $M$ (applications of $A$ / samples)")
    ax.set_ylabel(r"RMSE of $\hat\phi(x^*)$")
    ax.set_title("QAE converges quadratically faster\nthan Monte Carlo")
    ax.legend(loc="lower left")
    save(fig, "fig02_estimator_convergence")


# ---------------------------------------------------- fig 3: QAE histograms
def fig03_qae_histograms() -> None:
    rows = read("03_qae_histograms.csv")
    ms = sorted({int(r["m"]) for r in rows})
    phi_exact = float(rows[0]["phi_exact"])
    fig, axes = plt.subplots(1, len(ms), figsize=(7.0, 2.1), sharey=True)
    for ax, m in zip(axes, ms, strict=True):
        grp = [r for r in rows if int(r["m"]) == m]
        width = float(grp[0]["bar_width"])
        for est, color, alpha in (("mc", GREEN, 0.65), ("qae", BLUE, 0.75)):
            pts = [r for r in grp if r["estimator"] == est]
            ax.bar([float(r["phi"]) for r in pts], [float(r["prob"]) for r in pts],
                   width=width, color=color, alpha=alpha, linewidth=0)
        ax.axvline(phi_exact, color=INK, lw=0.9, ls="--")
        ax.set_xlim(phi_exact - 0.75, phi_exact + 0.75)
        ax.set_title(f"$m={m}$  ({grp[0]['oracle_calls']} calls)", fontsize=8.5)
        ax.set_xlabel(r"$\hat\phi$", fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("probability")
    axes[0].text(0.05, 0.9, "QAE", color=BLUE, transform=axes[0].transAxes,
                 fontsize=8, fontweight="bold")
    axes[0].text(0.05, 0.78, "MC", color=GREEN, transform=axes[0].transAxes,
                 fontsize=8, fontweight="bold")
    axes[-1].text(phi_exact + 0.05, 0.85, "exact $\\phi$", color=INK,
                  fontsize=7.5)
    fig.suptitle("Distribution of the estimate at equal oracle-call budgets",
                 fontsize=9.5, color=INK)
    save(fig, "fig03_qae_histograms")


# ------------------------------------------------------ fig 4: DQA physics
def fig04_dqa_convergence() -> None:
    rows = read("04_dqa_convergence.csv")
    variant_color = {"xy": BLUE, "penalty": GREEN}
    variant_label = {"xy": "constraint-preserving (XY)", "penalty": "penalty"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for variant, color in variant_color.items():
        pts = [r for r in rows if r["experiment"] == "T_sweep"
               and r["variant"] == variant]
        axes[0].loglog([int(r["T"]) for r in pts], [float(r["delta"]) for r in pts],
                       "o-", color=color, label=variant_label[variant])
        kd = [r for r in rows if r["experiment"] == "Kd_sweep"
              and r["variant"] == variant]
        axes[1].plot([float(r["Kd"]) for r in kd], [float(r["delta"]) for r in kd],
                     "s-", color=color)
        sc = [r for r in rows if r["experiment"] == "scenario_overlap"
              and r["variant"] == variant]
        axes[2].scatter([int(r["total_demand_bins"]) + (0.15 if variant == "xy" else 0)
                         for r in sc],
                        [float(r["overlap"]) for r in sc],
                        s=[1400 * float(r["probability"]) for r in sc],
                        color=color, alpha=0.55, linewidth=0)
    tgrid = np.array([16, 512])
    axes[0].loglog(tgrid, 4.0 * (tgrid / 16) ** -1.6, ":", color=MUTED, lw=1.0)
    axes[0].text(140, 1.3, r"$\sim T^{-1.6}$", color=MUTED, fontsize=7.5)
    axes[0].set_xlabel("annealing layers $T$")
    axes[0].set_ylabel(r"residual temperature $\delta$")
    axes[0].set_title("Anneal convergence")
    axes[0].legend(loc="lower left", fontsize=6.8)
    panel_tag(axes[0], "a")

    axes[1].set_xlabel("dispatch charge $K_d$")
    axes[1].set_ylabel(r"$\delta$ at $T=64$")
    axes[1].set_title("Hardness vs lumpiness")
    panel_tag(axes[1], "b")

    axes[2].set_xlabel("scenario total demand (bins)")
    axes[2].set_ylabel(r"$P(z\ \mathrm{optimal} \mid \omega)$")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Low-demand scenarios lag")
    panel_tag(axes[2], "c")
    save(fig, "fig04_dqa_convergence")


# -------------------------------------------------- fig 5: end-to-end
def fig05_end_to_end() -> None:
    rows = read("05_end_to_end.csv")
    slice_pts = [r for r in rows if r["part"] == "A_baseline_slice"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    y0s = [int(r["y0"]) for r in slice_pts]
    o_exact = [float(r["o_exact"]) for r in slice_pts]
    o_anneal = [float(r["o_exact"]) + float(r["delta_anneal"]) for r in slice_pts]
    o_hat = [float(r["o_hat"]) for r in slice_pts]
    axes[0].plot(y0s, o_exact, "--o", color=INK, lw=1.2, label="exact $o(x)$")
    axes[0].plot(y0s, o_anneal, "-^", color=GREEN,
                 label=r"$f + \langle H_Q\rangle$ (anneal only)")
    axes[0].plot(y0s, o_hat, "-s", color=BLUE,
                 label=r"$\hat o(x)$: DQA + $F_{\sin}$")
    best = int(np.argmin(o_hat))
    axes[0].scatter([y0s[best]], [o_hat[best]], marker="*", s=140, color=BLUE,
                    zorder=5)
    margin = sorted(o_hat)[1] - o_hat[best]
    axes[0].annotate(f"argmin survives,\nmargin {margin:.2f}",
                     xy=(y0s[best], o_hat[best]), xytext=(1.75, 4.22),
                     color=SECONDARY, fontsize=7.5,
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    axes[0].set_xlabel("DC reserve $y_0$ (balanced push)")
    axes[0].set_ylabel("objective")
    axes[0].set_title("$x$-dependent residual flattens the surface")
    axes[0].legend(loc="lower left", fontsize=6.8)
    panel_tag(axes[0], "a")

    rhos, kds = [0.0, 0.4, 0.8], [0.0, 0.6, 1.2]
    regret = np.zeros((3, 3))
    match = np.zeros((3, 3), dtype=bool)
    for i, rho in enumerate(rhos):
        for j, kd in enumerate(kds):
            grp = [r for r in rows if r["part"] == "B_debug_grid"
                   and float(r["rho"]) == rho and float(r["Kd"]) == kd]
            bh = min(grp, key=lambda r: float(r["o_hat"]))
            be = min(grp, key=lambda r: float(r["o_exact"]))
            match[i, j] = (bh["y0"], bh["y"]) == (be["y0"], be["y"])
            regret[i, j] = float(bh["o_exact"]) - float(be["o_exact"])
    im = axes[1].imshow(regret, cmap=matplotlib.colors.LinearSegmentedColormap
                        .from_list("blues", ["#fcfcfb", "#cde2fb", "#2a78d6"]),
                        vmin=0, vmax=0.12, origin="lower", aspect="auto")
    for i in range(3):
        for j in range(3):
            txt = "match" if match[i, j] else f"runner-up\n+{regret[i, j]:.3f}"
            axes[1].text(j, i, txt, ha="center", va="center", fontsize=7,
                         color=INK)
    axes[1].set_xticks(range(3), [f"$K_d$={k}" for k in kds])
    axes[1].set_yticks(range(3), [f"$\\rho$={r}" for r in rhos])
    axes[1].grid(visible=False)
    axes[1].set_title("Full sampling chain: misses only\nwhere candidates are degenerate")
    fig.colorbar(im, ax=axes[1], label="regret", shrink=0.85)
    panel_tag(axes[1], "b")
    save(fig, "fig05_end_to_end")


# ------------------------------------------------------- fig 6: resources
def fig06_resources() -> None:
    vxi = [r for r in read("06_gate_counts.csv") if r["component"] == "V_xi"]
    res = read("06_resource_extrapolation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for n_states, color in zip((2, 4, 8), BLUE_RAMP, strict=True):
        pts = [r for r in vxi if int(r["n_states"]) == n_states]
        ns = [int(r["n_stores"]) for r in pts]
        cx = [int(r["cx"]) for r in pts]
        axes[0].plot(ns, cx, "o-", color=color)
        axes[0].text(ns[-1] + 0.45, cx[-1], f"$K={n_states}$", color=color,
                     fontsize=7.5, va="bottom" if n_states == 4 else "center")
    axes[0].set_xlabel("stores $N$")
    axes[0].set_ylabel("CX gates in $V_\\xi$")
    axes[0].set_xlim(1.5, 9.9)
    axes[0].set_title("Loading demand: linear in $N$")
    panel_tag(axes[0], "a")

    ns = [int(r["n_stores"]) for r in res]
    axes[1].loglog(ns, [int(r["qubits"]) for r in res], "o-", color=BLUE)
    axes[1].axhline(7500, color=MUTED, ls=":", lw=1.0)
    axes[1].text(1e3, 9000, "finance-app reference (7.5k)", color=MUTED, fontsize=7,
                 ha="right")
    axes[1].set_xlabel("stores $N$")
    axes[1].set_ylabel("logical qubits")
    axes[1].set_title("Qubits: manageable")
    panel_tag(axes[1], "b")

    series = [
        ("cx_total_poly_full", BLUE, "poly anneal, full mixer"),
        ("cx_total_poly_ring", GREEN, "poly anneal, ring mixer"),
        ("cx_total_worst_full", MAGENTA, "worst-case anneal"),
    ]
    for key, color, _label in series:
        # cap the display range: the worst-case regime reaches ~1e260 by
        # N=500 — off any readable axis, which is itself the message
        vals = [(n, float(r[key])) for n, r in zip(ns, res, strict=True)
                if np.isfinite(float(r[key])) and float(r[key]) < 1e40]
        axes[2].loglog(*zip(*vals, strict=True), "s-", color=color, clip_on=True)
    y_top = 1e20
    axes[2].set_ylim(1e7, y_top)
    axes[2].text(22, 2e19, "worst case", color=MAGENTA, fontsize=7, va="center")
    axes[2].text(50, 3e16, "full mixer", color=BLUE, fontsize=7.5, rotation=15)
    axes[2].text(80, 1.2e11, "ring mixer", color=GREEN, fontsize=7.5, rotation=12)
    axes[2].axhline(4.6e7, color=MUTED, ls=":", lw=1.0)
    axes[2].text(1e3, 7e7, "finance-app T-depth", color=MUTED, fontsize=7, ha="right")
    axes[2].set_xlabel("stores $N$")
    axes[2].set_ylabel("CX per $\\hat\\phi(x)$ evaluation")
    axes[2].set_title("Depth: the bottleneck")
    panel_tag(axes[2], "c")
    save(fig, "fig06_resources")


# ------------------------------------- fig 7: Richardson-extrapolated surface
def fig07_extrapolated_surface() -> None:
    rows = read("07_richardson.csv")
    y0s = [int(r["y0"]) for r in rows]
    f_of = {int(r["y0"]): float(r["o_exact"]) - float(r["phi_exact"]) for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8),
                             gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].plot(y0s, [float(r["o_exact"]) for r in rows], "--o", color=INK,
                 lw=1.2, label="exact $o(x)$")
    for t, color in zip((64, 128, 256), ["#9ec5f4", "#6da7ec", "#3987e5"],
                        strict=True):
        vals = [f_of[int(r["y0"])] + float(r[f"phi_T{t}"]) for r in rows]
        axes[0].plot(y0s, vals, "-", color=color, lw=1.1)
        axes[0].text(y0s[-1] + 0.08, vals[-1], f"$T={t}$", color=color,
                     fontsize=7, va="center")
    o_ex = [float(r["o_extrapolated"]) for r in rows]
    axes[0].plot(y0s, o_ex, "-s", color="#0d366b", lw=1.8,
                 label=r"$T\to\infty$ extrapolated")
    best = int(np.argmin(o_ex))
    axes[0].scatter([y0s[best]], [o_ex[best]], marker="*", s=150,
                    color="#0d366b", zorder=5)
    axes[0].set_xlabel("DC reserve $y_0$ (balanced push)")
    axes[0].set_ylabel("objective")
    axes[0].set_title("Extrapolating in $T$ restores the cost curve")
    axes[0].legend(loc="upper center", fontsize=7)
    panel_tag(axes[0], "a")

    width = 0.38
    raw_err = [float(r["phi_T256"]) - float(r["phi_exact"]) for r in rows]
    ext_err = [float(r["phi_extrapolated"]) - float(r["phi_exact"]) for r in rows]
    axes[1].bar([y - width / 2 for y in y0s], raw_err, width, color="#9ec5f4",
                label="raw $T=256$")
    axes[1].bar([y + width / 2 for y in y0s], ext_err, width, color="#0d366b",
                label="extrapolated")
    axes[1].axhline(0, color=BASELINE, lw=0.8)
    axes[1].set_xlabel("DC reserve $y_0$")
    axes[1].set_ylabel(r"$\hat\phi - \phi$")
    axes[1].set_title("Error before and after")
    axes[1].legend(fontsize=7)
    panel_tag(axes[1], "b")
    save(fig, "fig07_extrapolated_surface")


# -------------------------------------- fig 8: variance-reduced baselines
def fig08_variance_reduction() -> None:
    rows = read("08_variance_reduction.csv")

    def series(name: str) -> tuple[list[float], list[float]]:
        pts = sorted((float(r["oracle_calls"]), float(r["rmse_phi"])) for r in rows
                     if r["series"] == name)
        return [p[0] for p in pts], [p[1] for p in pts]

    # classical MC and its variants stay in the GREEN family (linestyle/tint
    # for variants, as in fig1); CV and RQMC are new entities -> slots 3/4,
    # direct-labeled per the sub-3:1 relief rule.  IQAE keeps BLUE.
    styles = {
        "mc": (GREEN, "-", "o", 1.0, "classical MC"),
        "antithetic": (GREEN, "--", "v", 0.5, "antithetic"),
        "cv": (MAGENTA, "-", "^", 1.0, "control variate"),
        "rqmc": (YELLOW, "-", "d", 1.0, "randomized QMC"),
        "rqmc_cv": ("#a06d00", "-", "*", 1.0, "RQMC + CV"),
        "iqae": (BLUE, "-", "s", 1.0, "IQAE"),
    }
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ends = []
    for name, (color, ls, marker, alpha, label) in styles.items():
        xs, ys = series(name)
        if name == "iqae":
            xs, ys = zip(*sorted(set(zip(xs, ys, strict=True))), strict=True)
        ax.loglog(xs, ys, ls, marker=marker, color=color, alpha=alpha, ms=3.5)
        ends.append([xs[-1], ys[-1], color, label])
    mx, my = series("mc")
    grid = np.array([min(mx), max(mx)])
    ax.loglog(grid, my[0] * (grid / mx[0]) ** -0.5, ":", color=MUTED, lw=1.0)
    qx, qy = series("iqae")
    qx, qy = zip(*sorted(set(zip(qx, qy, strict=True))), strict=True)
    amp = np.array([qx[1], max(mx)])
    ax.loglog(amp, qy[1] * (amp / qx[1]) ** -1.0, ":", color=MUTED, lw=1.0)
    ax.text(2.4e3, my[0] * (2.4e3 / mx[0]) ** -0.5 * 1.45, r"$\propto M^{-1/2}$",
            color=MUTED, fontsize=8)
    ax.text(1.3e3, 0.048, r"$\propto M^{-1}$",
            color=MUTED, fontsize=8)
    # end-of-line direct labels, nudged apart in log space where curves land close
    ends.sort(key=lambda e: e[1])
    for prev, cur in zip(ends, ends[1:], strict=False):
        if cur[1] / prev[1] < 1.5:
            cur[1] = prev[1] * 1.5
    for x_end, y_end, color, label in ends:
        ax.text(x_end * 1.25, y_end, label, color=color, fontsize=7.5, va="center")
    ax.set_xlim(right=max(mx) * 12)
    ax.set_xlabel("oracle calls $M$ (applications of $A$ / samples)")
    ax.set_ylabel(r"RMSE of $\hat\phi(x^*)$")
    ax.set_title("Better classical estimators\ncatch up with QAE")
    save(fig, "fig08_variance_reduction")


# ----------------------------------------------- fig 9: tail-risk estimand
def fig09_tail_risk() -> None:
    rows = read("09_tail_risk.csv")

    def series(name: str, n_stores: int) -> tuple[list[float], list[float]]:
        pts = sorted(
            (float(r["oracle_calls"]), float(r["rmse_p"]))
            for r in rows
            if r["series"] == name and int(r["n_stores"]) == n_stores
        )
        return [p[0] for p in pts], [p[1] for p in pts]

    qx, qy = zip(*sorted(set(zip(*series("iqae", 3), strict=True))), strict=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, n_stores, tag in ((axes[0], 3, "a"), (axes[1], 10, "b")):
        mx, my = series("mc", n_stores)
        rx, ry = series("rqmc", n_stores)
        ax.loglog(mx, my, "o-", color=GREEN)
        ax.loglog(rx, ry, "d-", color=YELLOW)
        measured = n_stores == 3
        ax.loglog(qx, qy, "s-" if measured else "s--", color=BLUE,
                  alpha=1.0 if measured else 0.6, ms=3.5)
        # direct labels (sub-3:1 relief rule for YELLOW; consistent with fig8)
        ax.text(mx[-1] * 1.3, my[-1], f"MC ({slope(mx, my):.2f})", color=GREEN,
                fontsize=7, va="center")
        ax.text(rx[-1] * 1.3, ry[-1] * 0.55, f"RQMC ({slope(rx, ry):.2f})",
                color=YELLOW, fontsize=7, va="center")
        iqae_label = (f"IQAE ({slope(qx, qy):.2f})" if measured
                      else "IQAE expected\n($N$-independent)")
        ax.text(qx[-1] * 1.3, qy[-1], iqae_label, color=BLUE, fontsize=7, va="center")
        ax.set_xlim(right=max(mx) * 40)
        ax.set_xlabel("oracle calls $M$")
        ax.set_title(
            "$N=3$ at $x^*$ (IQAE measured)" if measured
            else f"$N={n_stores}$, $\\rho=0$, tight reserve"
        )
        panel_tag(ax, tag)
    axes[0].set_ylabel(r"RMSE of $\hat P(Q \geq t)$")
    fig.suptitle("Tail risk $P(Q \\geq t)$: quasi-Monte Carlo loses its edge, QAE keeps it",
                 fontsize=9.5, color=INK)
    save(fig, "fig09_tail_risk")


# ------------------------------------------- fig 10: noise-limited frontier
def fig10_noise_frontier() -> None:
    rows = read("10_noise.csv")
    p6 = read("09_tail_risk.csv")

    def rget(part: str, instance: str | None = None) -> list[dict]:
        return [
            r for r in rows
            if r["part"] == part and (instance is None or r["instance"] == instance)
        ]

    # exact tail amplitude of the baseline case, recomputed classically
    from quantum_inventory.classical.exact import select_tail_threshold, solve
    from quantum_inventory.config import load_instance
    from quantum_inventory.cost_tables import all_store_tables

    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    tables = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    _, a_exact = select_tail_threshold(inst.model, tables, x.y0, target_p=0.02)
    theta = np.arcsin(np.sqrt(a_exact))

    def damped(m: np.ndarray, lam: float, floor: float) -> np.ndarray:
        return floor + (np.sin(m * theta) ** 2 - floor) * np.exp(-lam * m)

    def blues(n: int, lo: float = 0.4) -> list:
        return [matplotlib.colormaps["Blues"](v) for v in np.linspace(lo, 0.95, n)]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))

    # (a) damping validation on the baseline chain
    ax = axes[0][0]
    lam_rows = {(r["instance"], float(r["p2"])): r for r in rget("lambda")}
    base_p2 = sorted({float(r["p2"]) for r in rget("damping", "baseline")})
    mm = np.linspace(1, 51, 400)
    ax.plot(mm, np.sin(mm * theta) ** 2, "--", color=INK, lw=1.0, label="noiseless")
    for color, p2 in zip(blues(len(base_p2)), base_p2, strict=True):
        pts = sorted(
            (2 * int(r["k"]) + 1, float(r["p1"]), float(r["stderr"]))
            for r in rget("damping", "baseline")
            if float(r["p2"]) == p2
        )
        lr = lam_rows[("baseline", p2)]
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts],
                    yerr=[p[2] for p in pts], fmt="o", color=color, ms=3.5,
                    lw=0, elinewidth=1.0, capsize=2)
        ax.plot(mm, damped(mm, float(lr["lam"]), float(lr["floor"])), "-",
                color=color, lw=1.2, label=f"$p_2={sci(p2)}$")
    ax.set_ylim(-0.03, 1.32)
    ax.legend(fontsize=6.5, loc="upper right", ncol=2, handlelength=1.6)
    ax.set_xlabel("Grover depth $2k+1$ (applications of $A$)")
    ax.set_ylabel(r"$P(\mathrm{ancilla}=1)$")
    ax.set_title("Damped oscillation, 15-qubit chain\n(trajectories + fitted law)")
    panel_tag(ax, "a")

    # (b) lam linear in p2 at both scales
    ax = axes[0][1]
    for instance, color, marker in (("debug_small", GREEN, "o"), ("baseline", BLUE, "s")):
        rs = sorted(rget("lambda", instance), key=lambda r: float(r["p2"]))
        p2s = np.array([float(r["p2"]) for r in rs])
        lams = np.array([float(r["lam"]) for r in rs])
        alphas = np.array([float(r["alpha"]) for r in rs])
        unit = lams[0] / (alphas[0] * p2s[0])
        alpha_bar = float(np.mean(alphas))
        xx = np.geomspace(p2s.min() / 1.5, p2s.max() * 1.5, 50)
        ax.loglog(xx, alpha_bar * xx * unit, "-", color=color, lw=1.0, alpha=0.6)
        ax.loglog(p2s, lams, marker, color=color, lw=0)
        # baseline: below-right of its points; debug_small: below-right of its line
        xy = (1.4e-5, 0.07) if instance == "baseline" else (2.2e-4, 6e-3)
        ax.text(*xy, f"{instance}\n$\\alpha$={alpha_bar:.2f}, {unit:,.0f} CX/$A$",
                color=color, fontsize=6.5, va="top")
    ax.set_xlabel("2-qubit depolarizing rate $p_2$")
    ax.set_ylabel(r"damping $\lambda$ per application of $A$")
    ax.set_title(r"$\lambda = \alpha\, p_2\, \mathrm{CX}_A$ at both scales")
    panel_tag(ax, "b")

    # (c) RMSE vs queries: depth-capped MLAE under noise vs measured classical
    ax = axes[1][0]
    for name, color, lbl in (("mc", GREEN, "MC"), ("rqmc", YELLOW, "RQMC")):
        pts = sorted(
            (float(r["oracle_calls"]), float(r["rmse_p"]))
            for r in p6 if r["series"] == name and int(r["n_stores"]) == 3
        )
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], "-", color=color,
                  lw=1.2, alpha=0.9)
        ax.text(pts[-1][0] * 1.25, pts[-1][1], lbl, color=color, fontsize=6.5,
                va="center")
    nl = sorted((float(r["queries"]), float(r["rmse_a"]))
                for r in rget("rmse", "noiseless"))
    ax.loglog([p[0] for p in nl], [p[1] for p in nl], "--", color=INK, lw=1.2)
    ax.text(nl[-1][0] * 1.25, nl[-1][1], "noiseless\nMLAE", color=INK,
            fontsize=6.5, va="center")
    sweep_p2 = sorted({float(r["p2"]) for r in rget("rmse", "baseline")})
    for color, p2 in zip(blues(len(sweep_p2), lo=0.35), sweep_p2, strict=True):
        pts = sorted(
            (float(r["queries"]), float(r["rmse_a"]))
            for r in rget("rmse", "baseline") if float(r["p2"]) == p2
        )
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], "-", color=color, lw=1.1)
        if p2 in (sweep_p2[len(sweep_p2) // 2], sweep_p2[-1]):
            ax.text(pts[-1][0] * 1.25, pts[-1][1], f"$p_2={sci(p2)}$", color=color,
                    fontsize=6.5, va="center")
    for r in rget("endorse", "baseline"):
        ax.loglog(float(r["queries"]), float(r["rmse_a"]), "*", color=MAGENTA,
                  ms=10, zorder=5)
        ax.annotate("full noisy\nsimulation", xy=(float(r["queries"]), float(r["rmse_a"])),
                    xytext=(110, 2.2e-4), color=MAGENTA, fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", color=MAGENTA, lw=0.7))
    ax.set_xlim(right=max(p[0] for p in nl) * 30)
    ax.set_xlabel("oracle calls $M$ (applications of $A$)")
    ax.set_ylabel(r"RMSE of $\hat P(Q \geq t)$")
    ax.set_title("Depth-capped MLAE: noise bends\nthe $1/M$ rate back to $1/\\sqrt{M}$")
    panel_tag(ax, "c")

    # (d) the frontier: achievable RMSE at the Phase-6 budget vs p2
    ax = axes[1][1]
    fr = sorted((float(r["p2"]), float(r["rmse_a"]))
                for r in rget("frontier", "baseline"))
    ax.loglog([p[0] for p in fr], [p[1] for p in fr], "s-", color=BLUE)
    star = rget("frontier", "p2_star")[0]
    anchor3, p2_star = float(star["rmse_a"]), float(star["p2"])
    anchor10 = float(rget("frontier", "n10-anchor")[0]["rmse_a"])
    ax.axhline(anchor3, color=YELLOW, lw=1.2)
    ax.text(2e-6, anchor3 * 0.72, "RQMC, $N=3$", color=YELLOW, fontsize=6.5, va="top")
    ax.axhline(anchor10, color=MUTED, ls=":", lw=1.0)
    ax.text(1.5e-7, anchor10 * 1.15, "RQMC, $N=10$", color=MUTED, fontsize=6.5)
    ax.axvline(p2_star, color=INK, ls="--", lw=1.0)
    mant, exp = f"{p2_star:.1e}".split("e")
    ax.text(p2_star * 1.3, 2.6e-3, f"$p_2^* = {mant}\\times10^{{{int(exp)}}}$",
            color=INK, fontsize=7)
    ax.axvline(1e-3, color=MAGENTA, ls=":", lw=1.2)
    ax.text(1e-3 * 0.7, ax.get_ylim()[1] * 0.5, "today's\nhardware",
            color=MAGENTA, fontsize=6.5, ha="right")
    ax.set_xlim(right=2.5e-3)
    ax.set_xlabel("2-qubit depolarizing rate $p_2$")
    ax.set_ylabel("RMSE at $M = 32{,}768$")
    ax.set_title("The fidelity frontier for the\ntail-risk advantage")
    panel_tag(ax, "d")

    fig.suptitle("How much gate noise the tail-risk advantage survives",
                 fontsize=9.5, color=INK)
    save(fig, "fig10_noise_frontier")


FIGURE_INPUTS = {
    "01": (fig01_pooling_economics, ["01_pooling_vs_correlation.csv"]),
    "02": (fig02_estimator_convergence, ["02_qae_vs_mc.csv"]),
    "03": (fig03_qae_histograms, ["03_qae_histograms.csv"]),
    "04": (fig04_dqa_convergence, ["04_dqa_convergence.csv"]),
    "05": (fig05_end_to_end, ["05_end_to_end.csv"]),
    "06": (fig06_resources, ["06_gate_counts.csv", "06_resource_extrapolation.csv"]),
    "07": (fig07_extrapolated_surface, ["07_richardson.csv"]),
    "08": (fig08_variance_reduction, ["08_variance_reduction.csv"]),
    "09": (fig09_tail_risk, ["09_tail_risk.csv"]),
    "10": (fig10_noise_frontier, ["10_noise.csv", "09_tail_risk.csv"]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figures", nargs="*", metavar="NN",
                        help="figure numbers to draw (default: all)")
    parser.add_argument("--pdf", action="store_true", help="also write vector PDFs")
    args = parser.parse_args()
    if args.pdf:
        FORMATS.append("pdf")
    wanted = [f.zfill(2) for f in args.figures] or list(FIGURE_INPUTS)
    unknown = sorted(set(wanted) - set(FIGURE_INPUTS))
    if unknown:
        parser.error(f"unknown figure(s) {unknown}; choose from {list(FIGURE_INPUTS)}")

    FIGURES.mkdir(exist_ok=True)
    for num in wanted:
        draw, inputs = FIGURE_INPUTS[num]
        missing = [name for name in inputs if not (RESULTS / name).exists()]
        if missing:
            print(f"skipped fig{num}: results/{missing[0]} missing")
            continue
        draw()


if __name__ == "__main__":
    main()
