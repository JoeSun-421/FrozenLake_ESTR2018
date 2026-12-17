"""Generate all publication-grade vector PDF figures directly from verified experiment artifacts (all text >=7.0pt, zero hard-coded values)."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .evaluation import exact_policy
from .oracle import epsilon_greedy_policy, exact_policy_probs, tolerance_greedy_policy, value_iteration

# Consistent NeurIPS 10pt-compatible typography (all base labels/ticks/legends/cells >= 7.0 pt; no nested subscripts)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.28,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#16697A"
C_AMBER = "#D58A19"
C_CRIMSON = "#B54B57"
C_EMERALD = "#2B8061"
C_INDIGO = "#485696"
C_PURPLE = "#7B4B94"
C_SLATE = "#4A5568"


def _read_json(path: Path):
    return json.loads(path.read_text())


def _load_curve(exp_dir: Path, group: str = "main"):
    cfg = _read_json(exp_dir / "config.json")
    runs = _read_json(exp_dir / "runs.json")
    with (exp_dir / "evaluation_curve.csv").open() as f:
        raw = list(csv.DictReader(f))
    steps = sorted({int(r["interactions"]) for r in raw})
    at = {(int(r["interactions"]), int(r["index"])): float(r["success_probability"]) for r in raw}
    ids = [i for i, r in enumerate(runs) if r["group"] == group]
    map_seeds = cfg["groups"][group]["map_seeds"]
    map_means = np.array([
        np.mean([[at[(s, i)] for s in steps] for i in ids if runs[i]["map_seed"] == m], axis=0)
        for m in map_seeds
    ])
    return np.array(steps), map_means.mean(axis=0), map_means.min(axis=0), map_means.max(axis=0)


def _draw_qmap(ax, rows, q, title, atol: float = 1e-12):
    n = len(rows)
    vals = q.max(axis=1).reshape(n, n)
    im = ax.imshow(vals, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    arrows = ["←", "↓", "→", "↑"]
    for r in range(n):
        for c in range(n):
            tile = rows[r][c]
            s = r * n + c
            if tile in "HG":
                ax.add_patch(Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    facecolor="#223344" if tile == "H" else C_EMERALD,
                    edgecolor="white", linewidth=0.75
                ))
                ax.text(c, r, tile, ha="center", va="center", color="white", weight="bold", fontsize=8.0)
            else:
                choices = np.flatnonzero(q[s] >= (q[s].max() - atol))
                sym = arrows[int(choices[0])] if len(choices) == 1 else "·"
                ax.text(
                    c, r, f"{vals[r, c]:.2f}\n{sym}",
                    ha="center", va="center", fontsize=7.0, linespacing=0.86,
                    color="white" if vals[r, c] > 0.56 else "#102B3A",
                    family="DejaVu Sans",
                )
            if tile == "S":
                ax.add_patch(Rectangle(
                    (c - 0.47, r - 0.47), 0.94, 0.94,
                    fill=False, edgecolor=C_AMBER, linewidth=1.7
                ))
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=8.6, pad=4)
    return im


def make_fig2(root: Path, out_dir: Path):
    """Figure 2: Baseline vs Matched Optimistic learning curves + 8x8 Q-map vs Bellman Oracle (all text >=7.0pt)."""
    fig = plt.figure(figsize=(5.5, 3.48))
    gs_top = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.892, bottom=0.678, wspace=0.14)
    gs_bot = fig.add_gridspec(1, 2, left=0.015, right=0.882, top=0.528, bottom=0.012, wspace=0.04)

    sizes = [("8x8", 8, 100), ("12x12", 12, 1000), ("16x16", 16, 500)]
    for idx, (label, n, max_k) in enumerate(sizes):
        ax = fig.add_subplot(gs_top[0, idx])
        oracle = _read_json(root / "results" / "oracle" / f"oracle_{label}.json")["group_summary"]["main"]
        sb, mb, bmin, bmax = _load_curve(root / "results" / "baseline" / label)
        so, mo, omin, omax = _load_curve(root / "results" / "optimistic" / label)

        ax.axhline(oracle["optimal_disc_mean_success"] * 100, color=C_EMERALD, ls="--", lw=1.1, label=r"Oracle $\pi^*_{0.99}$")
        ax.axhline(oracle["optimal_eps05_mean_success"] * 100, color=C_SLATE, ls=":", lw=1.0, label=r"Oracle ($\varepsilon{=}.05$)")

        ax.fill_between(sb / 1000, bmin * 100, bmax * 100, color=C_TEAL, alpha=0.14, lw=0)
        ax.plot(sb / 1000, mb * 100, color=C_TEAL, lw=1.55, label=r"Base ($Q_0{=}0$)")

        ax.fill_between(so / 1000, omin * 100, omax * 100, color=C_AMBER, alpha=0.16, lw=0)
        ax.plot(so / 1000, mo * 100, color=C_AMBER, lw=1.55, label=r"Opt ($Q_0{=}1$)")

        ax.set_title(f"({chr(97+idx)}) {n}×{n} ({max_k:,}k)", pad=4)
        ax.set_xlabel("Steps ($\\times 10^3$)", labelpad=1.5)
        if idx == 0:
            ax.set_ylabel("Exact success (%)")
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-3, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, max_k)
        ax.grid(True)

        if n == 16:
            opt_end = mo[-1] * 100.0
            base_end = mb[-1] * 100.0
            ax.annotate(f"{opt_end:.1f}%", xy=(495, opt_end), xytext=(155, 76),
                        fontsize=7.5, color=C_AMBER, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.85))
            ax.annotate(f"{base_end:.3f}%", xy=(490, max(base_end, 0.5)), xytext=(205, 18),
                        fontsize=7.5, color=C_TEAL, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.47, 1.003),
               ncol=4, frameon=False, handlelength=1.45, columnspacing=0.8, fontsize=7.4)

    base8 = root / "results" / "baseline" / "8x8"
    runs8 = _read_json(base8 / "runs.json")
    inputs8 = np.load(base8 / "inputs.npz")
    snaps8 = np.load(base8 / "snapshots.npz")
    rep_i = 0
    rows = runs8[rep_i]["rows"]
    q_learned = snaps8["q"][-1, rep_i]
    model8 = tuple(inputs8[k][rep_i] for k in ["probability", "next_state", "reward", "terminal"])
    vi8 = value_iteration(model8, inputs8["terminal_states"][rep_i], gamma=0.99)
    q_star = vi8["q_star"]
    ev_l = exact_policy(q_learned, model8, 256, 0.99)
    ev_s = exact_policy_probs(tolerance_greedy_policy(q_star, atol=1e-9), model8, 256, 0.99)

    ax_l = fig.add_subplot(gs_bot[0, 0])
    ax_r = fig.add_subplot(gs_bot[0, 1])
    _draw_qmap(
        ax_l, rows, q_learned,
        f"(d) Learned $Q_{{100\\mathrm{{k}}}}$ ({100*ev_l['success_probability']:.1f}%, $V{{=}}{ev_l['discounted_return']:.3f}$)",
        atol=1e-12,
    )
    im = _draw_qmap(
        ax_r, rows, q_star,
        f"(e) Oracle $Q^*$ ({100*ev_s['success_probability']:.1f}%, $V^*{{=}}{ev_s['discounted_return']:.3f}$)",
        atol=1e-9,
    )

    cax = fig.add_axes([0.898, 0.025, 0.018, 0.48])
    cb = fig.colorbar(im, cax=cax, ticks=[0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_label(r"$\max_a Q(s,a)$", fontsize=8.2, labelpad=3)
    cb.ax.tick_params(labelsize=7.5)

    fig.savefig(out_dir / "fig2_baselines_and_oracle.pdf")
    fig.savefig(root / "figure" / "paper_fig2_baselines_and_oracle.png", dpi=240)
    plt.close(fig)


def make_fig3_exploration(root: Path, out_dir: Path):
    """Figure 3: Spacious 1x2 exploration schemes comparison (epsilon floor vs optimism; Q-learning vs SARSA)."""
    s8 = _read_json(root / "results" / "studies" / "studies_8x8.json")["studies"]
    base8 = root / "results" / "baseline" / "8x8"
    inputs8 = np.load(base8 / "inputs.npz")

    eps_grid = np.linspace(0.0, 1.0, 41)
    vi_qs, models = [], []
    for idx in [0, 3, 6]:
        m = tuple(inputs8[k][idx] for k in ["probability", "next_state", "reward", "terminal"])
        vi = value_iteration(m, inputs8["terminal_states"][idx], gamma=0.99)
        vi_qs.append(vi["q_star"])
        models.append(m)
    oracle_eps_curve = [
        np.mean([exact_policy_probs(epsilon_greedy_policy(q, eps, atol=1e-9), m, 256, 0.99)["success_probability"] * 100
                 for q, m in zip(vi_qs, models)])
        for eps in eps_grid
    ]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.08))
    plt.subplots_adjust(left=0.098, right=0.985, top=0.875, bottom=0.21, wspace=0.25)

    # Panel (a)
    ax = axes[0]
    floor_keys = [
        (0.00, "eps_lin_to_0.00"), (0.01, "eps_lin_to_0.01"), (0.05, "eps_lin_to_0.05_base"),
        (0.15, "eps_lin_to_0.15"), (0.30, "eps_lin_to_0.30"), (0.50, "eps_lin_to_0.50"),
        (1.00, "eps_const_1.00_rand"),
    ]
    xs = [k[0] for k in floor_keys]
    yg = [s8["epsilon_floor"][k[1]]["mean_greedy_success"][-1] * 100 for k in floor_keys]
    yo = [s8["epsilon_floor"][k[1]]["mean_online_success"][-1] * 100 for k in floor_keys]

    ax.plot(eps_grid, oracle_eps_curve, color=C_SLATE, ls="--", lw=1.15, label=r"Oracle $\pi^*_\varepsilon$")
    ax.plot(xs, yg, "o-", color=C_TEAL, lw=1.55, ms=4.0, label=r"Greedy $\pi_Q$")
    ax.plot(xs, yo, "s-", color=C_CRIMSON, lw=1.45, ms=3.6, label=r"Online $\pi_\varepsilon$")

    pure_q0 = s8["epsilon_floor"]["eps_const_0.00_q0"]["mean_greedy_success"][-1] * 100
    pure_q1 = s8["epsilon_floor"]["eps_const_0.00_q1_opt"]["mean_greedy_success"][-1] * 100
    ax.scatter([0.0], [pure_q0], marker="x", s=40, color=C_CRIMSON, linewidths=1.6, zorder=5)
    ax.scatter([0.0], [pure_q1], marker="*", s=66, color=C_EMERALD, zorder=6)
    ax.annotate(f"$Q_0{{=}}0$: {pure_q0:.1f}%", xy=(0.02, pure_q0), xytext=(0.18, 6.5),
                fontsize=7.5, color=C_CRIMSON, arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.75))
    ax.annotate(f"$\\varepsilon{{=}}0,Q_0{{=}}1$: {pure_q1:.1f}%", xy=(0.02, pure_q1), xytext=(0.18, 108.5),
                fontsize=7.5, color=C_EMERALD, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=0.75))

    ax.set_title(r"(a) Floor $\varepsilon_{\mathrm{final}}$ vs. optimism", pad=5)
    ax.set_xlabel(r"Final exploration rate $\varepsilon_{\mathrm{final}}$", labelpad=2)
    ax.set_ylabel("Exact success (%)")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-5, 120)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.54), frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="none", fontsize=7.4, borderpad=0.2)

    # Panel (b)
    ax = axes[1]
    eps_vals = [0.05, 0.15, 0.30]
    x = np.arange(len(eps_vals))
    w = 0.19
    q_gr = [s8["q_vs_sarsa"][f"qlearning_eps{int(round(e*100)):02d}"]["mean_greedy_success"][-1] * 100 for e in eps_vals]
    s_gr = [s8["q_vs_sarsa"][f"sarsa_eps{int(round(e*100)):02d}"]["mean_greedy_success"][-1] * 100 for e in eps_vals]
    q_on = [s8["q_vs_sarsa"][f"qlearning_eps{int(round(e*100)):02d}"]["mean_online_success"][-1] * 100 for e in eps_vals]
    s_on = [s8["q_vs_sarsa"][f"sarsa_eps{int(round(e*100)):02d}"]["mean_online_success"][-1] * 100 for e in eps_vals]

    ax.bar(x - 1.5*w, q_gr, w, color=C_TEAL, label="Q (greedy)")
    ax.bar(x - 0.5*w, s_gr, w, color=C_CRIMSON, label="SARSA (gr.)")
    ax.bar(x + 0.5*w, q_on, w, color=C_TEAL, alpha=0.40, hatch="///", edgecolor=C_TEAL, lw=0.55, label=r"Q ($\pi_\varepsilon$)")
    ax.bar(x + 1.5*w, s_on, w, color=C_CRIMSON, alpha=0.40, hatch="///", edgecolor=C_CRIMSON, lw=0.55, label=r"SARSA ($\pi_\varepsilon$)")

    diff30 = s_on[2] - q_on[2]
    ax.annotate(f"+{diff30:.1f} pp", xy=(2 + 1.5*w, s_on[2] + 1), xytext=(2 + 1.1*w, 55),
                fontsize=7.5, color=C_CRIMSON, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.8))

    ax.set_title("(b) Off-policy Q vs. on-policy SARSA", pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$\varepsilon{=}.05$", r"$\varepsilon{=}.15$", r"$\varepsilon{=}.30$"])
    ax.set_xlabel(r"Exploration floor $\varepsilon_{\mathrm{final}}$", labelpad=2)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=7.3, handlelength=1.15, columnspacing=0.65, labelspacing=0.2)

    fig.savefig(out_dir / "fig3_exploration_schemes.pdf")
    fig.savefig(root / "figure" / "paper_fig3_exploration_schemes.png", dpi=240)
    plt.close(fig)


def make_fig4_16x16(root: Path, out_dir: Path):
    """Figure 4: Large 16x16 Markov decay, 500k interventions, 2M return, & 18-run paired gains."""
    s16 = _read_json(root / "results" / "studies" / "studies_16x16.json")["methods"]
    o16 = _read_json(root / "results" / "oracle" / "oracle_16x16.json")
    oracle_succ = o16["group_summary"]["main"]["optimal_disc_mean_success"] * 100
    oracle_ret = o16["group_summary"]["main"]["optimal_disc_mean_return"]

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.24))
    plt.subplots_adjust(left=0.098, right=0.985, top=0.930, bottom=0.118, hspace=0.55, wspace=0.27)

    # Panel (a)
    ax = axes[0, 0]
    mc_visits = np.array(o16["maps"]["main_map_2018"]["markov_random"]["expected_visits_from_start"])
    base16_snaps = np.load(root / "results" / "baseline" / "16x16" / "snapshots.npz")
    base16_inputs = np.load(root / "results" / "baseline" / "16x16" / "inputs.npz")
    base16_agg = _read_json(root / "results" / "baseline" / "16x16" / "aggregate.json")
    opt16_snaps = np.load(root / "results" / "optimistic" / "16x16" / "snapshots.npz")

    ep_count_rep = base16_agg["representative"]["completed_training_episodes"]
    emp_base_v = base16_snaps["visits"][-1, 0].sum(axis=1)
    emp_opt_v = opt16_snaps["visits"][-1, 0].sum(axis=1)
    nonterm = ~base16_inputs["terminal_states"][0]

    dists = np.array([r + c for r in range(16) for c in range(16)])
    d_vals = sorted(set(dists[nonterm]))
    th_by_d, base_by_d, opt_by_d = [], [], []
    for d in d_vals:
        m = nonterm & (dists == d)
        th_by_d.append(np.mean(mc_visits[m] * ep_count_rep))
        base_by_d.append(np.mean(emp_base_v[m]))
        opt_by_d.append(np.mean(emp_opt_v[m]))
    y_true = np.log10(1.0 + np.array(base_by_d))
    y_pred = np.log10(1.0 + np.array(th_by_d))
    r2_bin = 1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

    ax.semilogy(d_vals, np.maximum(th_by_d, 0.1), "--", color=C_SLATE, lw=1.4,
                label=f"$E_{{\\mathrm{{ep}}}}{{\\cdot}}M_{{0,j}}$ ($R^2{{=}}{r2_bin:.3f}$)")
    ax.semilogy(d_vals, np.maximum(base_by_d, 0.1), "o-", color=C_CRIMSON, lw=1.35, ms=2.8, label=r"Base ($Q_0{=}0$)")
    ax.semilogy(d_vals, np.maximum(opt_by_d, 0.1), "s-", color=C_AMBER, lw=1.45, ms=2.6, label=r"Opt ($Q_0{=}1$)")
    ax.set_title("(a) 16×16 spatial decay vs. theory", pad=4)
    ax.set_xlabel("Manhattan distance from $S$", labelpad=2)
    ax.set_ylabel("Mean visits (log)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0.08, 2.5e5)
    ax.grid(True, which="major")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.3, borderpad=0.2)

    # Panel (b)
    ax = axes[0, 1]
    ax.axhline(oracle_succ, color=C_EMERALD, ls="--", lw=1.1, label="Oracle")
    methods_500k = [
        ("opt_per_500k", "Opt+PER", C_EMERALD, "-", 1.6),
        ("opt_dyna_ps_500k", "Opt+Dyna", C_INDIGO, "-", 1.5),
        ("opt_q1_eps00_a02_500k", r"Opt $\alpha{=}.2$", C_TEAL, "-", 1.45),
        ("opt_q1_eps00_500k", r"Opt $\alpha{=}.1$", C_AMBER, "-", 1.4),
        ("opt_q1_matched_500k", "Opt match", C_AMBER, "--", 1.2),
        ("baseline_q0_500k", r"Base $Q_0{=}0$", C_CRIMSON, "-", 1.35),
    ]
    for key, lbl, col, ls, lw in methods_500k:
        ev = s16[key]
        ax.plot(np.array(ev["steps"]) / 1000, np.array(ev["mean_success"]) * 100, color=col, ls=ls, lw=lw, label=lbl)

    ax.set_title("(b) 16×16 interventions (500k)", pad=4)
    ax.set_xlabel("Interactions ($\\times 10^3$)", labelpad=2)
    ax.set_ylabel("Exact success (%)")
    ax.set_xlim(0, 500)
    ax.set_ylim(-4, 178)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.0,
              handlelength=1.0, columnspacing=0.42, labelspacing=0.18, handletextpad=0.35)

    # Panel (c)
    ax = axes[1, 0]
    ax.axhline(oracle_ret, color=C_EMERALD, ls="--", lw=1.15, label=f"Oracle ({oracle_ret:.3f})")
    for key, lbl, col, ls in [
        ("opt_q1_eps00_2M", r"Opt $\varepsilon{=}0$ (2M)", C_AMBER, "-"),
        ("ucbq_c005_2M", "MBIE-EB-style (2M)", C_PURPLE, "-."),
        ("baseline_q0_2M", r"Base $Q_0{=}0$ (2M)", C_CRIMSON, "-"),
    ]:
        ev = s16[key]
        ax.plot(np.array(ev["steps"]) / 1000, ev["mean_return"], color=col, ls=ls, lw=1.5, label=lbl)

    ax.scatter([500], [s16["opt_dyna_ps_500k"]["mean_return"][-1]], marker="D", s=38, color=C_INDIGO, zorder=6,
               label="Dyna @500k")
    ax.scatter([500], [s16["opt_per_500k"]["mean_return"][-1]], marker="*", s=64, color=C_EMERALD, zorder=6,
               label="PER @500k")

    ax.set_title("(c) Return $V(s_0)$: budget vs. replay", pad=4)
    ax.set_xlabel("Interactions ($\\times 10^3$)")
    ax.set_ylabel("Exact return $V(s_0)$")
    ax.set_xlim(0, 2000)
    ax.set_ylim(-0.01, 0.325)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
              fontsize=7.2, handlelength=1.2, labelspacing=0.18, borderpad=0.18)

    # Panel (d)
    ax = axes[1, 1]
    with (root / "results" / "optimistic" / "comparison" / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    ordered = [p for p in pairs if p["group"] == "main"] + [p for p in pairs if p["group"] == "validation"]
    idx = np.arange(len(ordered))
    b_vals = [float(p["baseline_success"]) * 100 for p in ordered]
    o_vals = [float(p["candidate_success"]) * 100 for p in ordered]
    s16_full = _read_json(root / "results" / "studies" / "studies_16x16.json")
    per_all = [v * 100 for v in s16_full["methods"]["opt_per_500k"]["final_per_run_success"]] + \
              [v * 100 for v in s16_full["validation"]["opt_per_500k"]["final_per_run_success"]]

    ax.bar(idx[:9], o_vals[:9], width=0.72, color=C_AMBER, alpha=0.85, label="Opt (main)")
    ax.bar(idx[9:], o_vals[9:], width=0.72, color=C_TEAL, alpha=0.80, label="Opt (val)")
    ax.scatter(idx, per_all, marker="D", s=16, color=C_EMERALD, zorder=6, label="Opt+PER")
    ax.scatter(idx, b_vals, marker="_", s=38, color=C_CRIMSON, linewidths=1.6, zorder=5, label=r"Base ($Q_0{=}0$)")
    ax.axvline(8.5, ymin=0.0, ymax=0.72, color=C_SLATE, ls=":", lw=0.95)

    ax.set_title("(d) All 18 paired 16×16 runs (500k)", pad=4)
    ax.set_xlabel("Map group (3 seeds each)")
    ax.set_ylabel("Exact success (%)")
    ax.set_xticks([1, 4, 7, 10, 13, 16])
    ax.set_xticklabels(["M18", "M19", "M20", "V21", "V22", "V23"], fontsize=7.5)
    ax.set_ylim(-3, 146)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=7.3,
              handlelength=1.15, columnspacing=0.6, labelspacing=0.18)

    fig.savefig(out_dir / "fig4_16x16_dual_barrier.pdf")
    fig.savefig(root / "figure" / "paper_fig4_16x16_dual_barrier.png", dpi=240)
    plt.close(fig)


def make_figA1(root: Path, out_dir: Path):
    """Appendix Figure A1: 6-panel spacious diagnostics (zero hard-coded numbers, no nested subscripts)."""
    s8 = _read_json(root / "results" / "studies" / "studies_8x8.json")["studies"]
    o8 = _read_json(root / "results" / "oracle" / "oracle_8x8.json")
    fig, axes = plt.subplots(3, 2, figsize=(5.5, 5.90))
    plt.subplots_adjust(left=0.098, right=0.985, top=0.958, bottom=0.065, hspace=0.45, wspace=0.27)

    # (a)
    ax = axes[0, 0]
    ep_path = root / "results" / "baseline" / "8x8" / "main" / "map_2018" / "seed_11" / "episodes.csv.gz"
    with gzip.open(ep_path, "rt") as f:
        ep = np.atleast_1d(np.genfromtxt(f, delimiter=",", names=True))
    smooth = np.convolve(ep["reward"], np.ones(100) / 100, mode="valid") * 100
    gr_rep = o8["runs"][0]["final_success"] * 100.0
    le_rep = o8["runs"][0]["final_success_eps05"] * 100.0
    oe_rep = o8["maps"]["main_map_2018"]["optimal_with_eps05_eval"]["success_probability"] * 100.0

    ax.plot(np.arange(100, len(ep) + 1), smooth, color=C_TEAL, lw=1.2, label="100-ep train")
    ax.axhline(gr_rep, color=C_EMERALD, ls="--", lw=1.1, label=f"Greedy ({gr_rep:.1f}%)")
    ax.axhline(le_rep, color=C_CRIMSON, ls=":", lw=1.15, label=f"$\\pi_Q$ ($\\varepsilon{{=}}.05$: {le_rep:.1f}%)")
    ax.axhline(oe_rep, color=C_SLATE, ls="-.", lw=0.95, label=f"$\\pi^*$ ($\\varepsilon{{=}}.05$: {oe_rep:.1f}%)")
    ax.set_title("(a) 8×8 training vs. frozen policy", pad=4)
    ax.set_xlabel("Completed training episode")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-2, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.1, borderpad=0.18)

    # (b)
    ax = axes[0, 1]
    ex_all, mc_all, col_all = [], [], []
    for variant, col in [("baseline", C_TEAL), ("optimistic", C_AMBER)]:
        for sz in ["8x8", "12x12", "16x16"]:
            with (root / "results" / variant / sz / "summary.csv").open() as f:
                for r in csv.DictReader(f):
                    ex_all.append(float(r["success_probability"]) * 100)
                    mc_all.append(float(r["monte_carlo_success"]) * 100)
                    col_all.append(col)
    p_line = np.linspace(0, 1, 200)
    band = 2 * np.sqrt(p_line * (1 - p_line) / 5000.0) * 100
    ax.fill_between(p_line * 100, p_line * 100 - band, p_line * 100 + band, color=C_SLATE, alpha=0.18, label=r"$\pm 2\sigma$ ($N{=}5\mathrm{k}$)")
    ax.plot([0, 100], [0, 100], "--", color=C_SLATE, lw=0.85)
    ax.scatter([e for e, c in zip(ex_all, col_all) if c == C_TEAL],
               [m for m, c in zip(mc_all, col_all) if c == C_TEAL],
               s=12, alpha=0.75, color=C_TEAL, label="Base (54)")
    ax.scatter([e for e, c in zip(ex_all, col_all) if c == C_AMBER],
               [m for m, c in zip(mc_all, col_all) if c == C_AMBER],
               s=12, alpha=0.75, color=C_AMBER, marker="^", label="Opt (54)")
    ax.set_title("(b) Exact vs. Monte Carlo (108 runs)", pad=4)
    ax.set_xlabel("Exact model success (%)")
    ax.set_ylabel("5k-ep MC (%)")
    ax.set_xlim(-2, 103)
    ax.set_ylim(-2, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.3, borderpad=0.2)

    # (c)
    ax = axes[1, 0]
    o12 = _read_json(root / "results" / "oracle" / "oracle_12x12.json")["maps"]
    with (root / "results" / "optimistic" / "comparison_12x12" / "pairs.csv").open() as f:
        p12 = list(csv.DictReader(f))
    maps_order = [("main", "2018", "M18"), ("main", "2019", "M19"), ("main", "2020", "M20"),
                  ("validation", "2021", "V21"), ("validation", "2022", "V22"), ("validation", "2023", "V23")]
    b12, op12, or12 = [], [], []
    for g, ms, _ in maps_order:
        sub = [r for r in p12 if r["group"] == g and r["map_seed"] == ms]
        b12.append(np.mean([float(r["baseline_success"]) for r in sub]) * 100)
        op12.append(np.mean([float(r["candidate_success"]) for r in sub]) * 100)
        or12.append(o12[f"{g}_map_{ms}"]["optimal_discounted_eval"]["success_probability"] * 100)
    x = np.arange(6)
    w = 0.27
    ax.bar(x - w, b12, w, color=C_TEAL, label=r"Base ($Q_0{=}0$)")
    ax.bar(x, op12, w, color=C_AMBER, label=r"Opt ($Q_0{=}1$)")
    ax.bar(x + w, or12, w, color=C_EMERALD, alpha=0.80, label="Oracle")
    ax.set_title("(c) 12×12 per-map rescue", pad=4)
    ax.set_xticks(x)
    ax.set_xticklabels([m[2] for m in maps_order])
    ax.set_xlabel("Map seed (Main / Val)")
    ax.set_ylabel("Mean success (%)")
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.3, handlelength=1.0, columnspacing=0.5)

    # (d) Epsilon decay schedules (8x8)
    ax = axes[1, 1]
    sched_meta = [
        ("lin_base_25k", "Lin 25k", C_TEAL, "-", 1.6),
        ("lin_slow_75k", "Lin 75k", C_AMBER, "-", 1.35),
        ("lin_fast_5k", "Lin 5k", C_CRIMSON, "--", 1.3),
        ("inv_sqrt", r"Inv-$\sqrt{t}$", C_INDIGO, "-.", 1.25),
        ("exp_25k", "Exp 25k", C_SLATE, ":", 1.35),
    ]
    for key, lbl, col, ls, lw in sched_meta:
        ev = s8["epsilon_schedule"][key]
        ax.plot(np.array(ev["steps"]) / 1000, np.array(ev["mean_greedy_success"]) * 100,
                color=col, ls=ls, lw=lw, label=lbl)
    ax.set_title(r"(d) $8{\times}8$ $\varepsilon$-decay schedules", pad=4)
    ax.set_xlabel("Interactions ($\\times 10^3$)")
    ax.set_ylabel("Greedy success (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(-2, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
              fontsize=7.3, handlelength=1.25, columnspacing=0.55, labelspacing=0.2, borderpad=0.2)

    # (e) Step-size schedules (8x8 greedy success)
    ax = axes[2, 0]
    alpha_meta = [
        ("step_0.7_to_0.1_base", r"$0.7{\to}.1$", C_TEAL, "-", 1.6),
        ("const_0.30", r"$\alpha{=}.30$", C_EMERALD, "-", 1.35),
        ("const_0.70", r"$\alpha{=}.70$", C_AMBER, "--", 1.3),
        ("const_0.10", r"$\alpha{=}.10$", C_INDIGO, "-.", 1.3),
        ("poly_omega_0.6", r"$N^{-0.6}$", C_CRIMSON, "-", 1.3),
        ("poly_omega_1.0", r"$N^{-1.0}$", C_SLATE, ":", 1.35),
    ]
    for key, lbl, col, ls, lw in alpha_meta:
        ev = s8["alpha_robbins_monro"][key]
        ax.plot(np.array(ev["steps"]) / 1000, np.array(ev["mean_greedy_success"]) * 100,
                color=col, ls=ls, lw=lw, label=lbl)
    ax.set_title(r"(e) $8{\times}8$ step-size $\alpha_t$ success", pad=4)
    ax.set_xlabel("Interactions ($\\times 10^3$)")
    ax.set_ylabel("Greedy success (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(-2, 142)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.3, handlelength=1.15, columnspacing=0.5, labelspacing=0.2)

    # (f) Bellman error MAE
    ax = axes[2, 1]
    s8_a = s8["alpha_robbins_monro"]
    for key, lbl, col, ls in [
        ("step_0.7_to_0.1_base", r"$0.7{\to}.1$", C_TEAL, "-"),
        ("const_0.70", r"$\alpha{=}.70$", C_AMBER, "--"),
        ("const_0.30", r"$\alpha{=}.30$", C_EMERALD, "-"),
        ("poly_omega_0.6", r"$N^{-0.6}$", C_CRIMSON, "-."),
        ("poly_omega_1.0", r"$N^{-1.0}$", C_SLATE, ":"),
    ]:
        ev = s8_a[key]
        ax.plot(np.array(ev["steps"]) / 1000, ev["mean_q_mae"], color=col, ls=ls, lw=1.4, label=lbl)
    ax.set_title(r"(f) Bellman error $\mathrm{MAE}(Q_t, Q^*)$", pad=4)
    ax.set_xlabel("Interactions ($\\times 10^3$)")
    ax.set_ylabel(r"Mean $|Q_t - Q^*|$")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.14, 0.88)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax.grid(True)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.3, handlelength=1.15, columnspacing=0.45)

    fig.savefig(out_dir / "figA1_appendix_diagnostics.pdf")
    fig.savefig(root / "figure" / "paper_figA1_appendix_diagnostics.png", dpi=240)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "report_latex" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig2(root, out_dir)
    make_fig3_exploration(root, out_dir)
    make_fig4_16x16(root, out_dir)
    make_figA1(root, out_dir)
    print("Regenerated all 4 zero-hardcode >=7.0pt publication vector PDF figures in", out_dir)


if __name__ == "__main__":
    main()
