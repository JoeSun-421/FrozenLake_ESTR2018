"""Programmatically generate all LaTeX tables directly from verified JSON/CSV artifacts (zero manual transcription)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .evaluation import exact_policy


def _read_json(path: Path):
    return json.loads(path.read_text())


def _safe_shortest_path_stats(root: Path):
    """Exact zero-hole-risk reachability and stochastic shortest safe path for all 18 maps."""
    out = {}
    for sz in ["8x8", "12x12", "16x16"]:
        inputs = np.load(root / f"results/baseline/{sz}/inputs.npz")
        runs = _read_json(root / f"results/baseline/{sz}/runs.json")
        seen = set()
        for i, r in enumerate(runs):
            key = (r["group"], r["map_seed"])
            if key in seen:
                continue
            seen.add(key)
            p, ns, rew, done = [inputs[k][i] for k in ["probability", "next_state", "reward", "terminal"]]
            term = inputs["terminal_states"][i]
            n_s = len(term)
            n = int(round(np.sqrt(n_s)))
            safe_states = np.array([c != "H" for row in r["rows"] for c in row], dtype=bool)
            while True:
                new_safe = np.zeros(n_s, dtype=bool)
                for s in range(n_s):
                    if r["rows"][s // n][s % n] == "G":
                        new_safe[s] = True
                    elif safe_states[s]:
                        new_safe[s] = any(
                            all(safe_states[int(ns[s, a, k])] for k in range(3) if p[s, a, k] > 0)
                            for a in range(4)
                        )
                if np.array_equal(new_safe, safe_states):
                    break
                safe_states = new_safe
            g_idx = n_s - 1
            safe_act = np.zeros((n_s, 4), dtype=bool)
            for s in range(n_s):
                if safe_states[s] and s != g_idx:
                    for a in range(4):
                        safe_act[s, a] = all(safe_states[int(ns[s, a, k])] for k in range(3) if p[s, a, k] > 0)
            J = np.full(n_s, 1e6, dtype=np.float64)
            J[g_idx] = 0.0
            for _ in range(20000):
                J_new = J.copy()
                for s in range(n_s):
                    if s == g_idx or not safe_states[s]:
                        continue
                    best = 1e6
                    for a in range(4):
                        if not safe_act[s, a]:
                            continue
                        val = 1.0 + sum(p[s, a, k] * (0.0 if done[s, a, k] else J[int(ns[s, a, k])]) for k in range(3))
                        if val < best:
                            best = val
                    J_new[s] = best
                if np.max(np.abs(J_new - J)) < 1e-12:
                    J = J_new
                    break
                J = J_new
            q_safe = np.full((n_s, 4), -1e9, dtype=np.float64)
            for s in range(n_s):
                if term[s]:
                    q_safe[s] = 0.0
                elif safe_states[s]:
                    for a in range(4):
                        if safe_act[s, a]:
                            q_safe[s, a] = -(1.0 + sum(p[s, a, k] * (0.0 if done[s, a, k] else J[int(ns[s, a, k])]) for k in range(3)))
            ev = exact_policy(q_safe, (p, ns, rew, done), 4 * n_s, 0.99)
            out[(sz, r["group"], r["map_seed"])] = dict(
                safe_from_start=bool(safe_states[0]),
                expected_safe_steps=float(J[0]),
                safe_h_succ=float(ev["success_probability"]),
                safe_h_hole=float(ev["failure_probability"]),
                safe_h_return=float(ev["discounted_return"]),
            )
    return out


def _fmt_sci(x: float, sig: int = 2) -> str:
    if x == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / (10 ** exp)
    return f"${mant:.{sig}f}{{\\times}}10^{{{exp}}}$"


def _fmt_pct(p: float) -> str:
    pct = 100.0 * p
    if pct < 0.01 and pct > 0:
        return f"{pct:.4f}"
    return f"{pct:.2f}"


def _fmt_range(lo: float, hi: float, tiny: bool = False) -> str:
    if tiny:
        return f"[{100*lo:.4f}--{100*hi:.4f}]".replace("0.", ".")
    return f"[{100*lo:.1f}--{100*hi:.1f}]"


def generate_tab1(root: Path, out_dir: Path):
    """Table 1: Main benchmark across 8x8, 12x12, 16x16 with exact min-max ranges and unrounded paired deltas."""
    b16 = _read_json(root / "results/baseline/16x16/aggregate.json")["groups"]
    v16_m_sci = _fmt_sci(b16["main"]["mean_return"], 1)
    v16_v_sci = _fmt_sci(b16["validation"]["mean_return"], 1)
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        (
            r"  \caption{\textbf{Exact benchmark across grid sizes ($H_{\max}{=}4n^2$, $\gamma{=}0.99$).} "
            r"$\E[T_{\mathrm{hit}}^{\mathrm{rand}}]$ and $\pi^*_{0.99}$ ($10^{-9}$ tie tol.\ for $+\varepsilon{=}.05$) average 3 maps; "
            r"Base ($Q_0{=}0$) and matched Opt ($Q_0{=}1$) average 9 runs with $[\min,\max]$ range. "
            f"Bold marks higher group means ($\\Delta{{\\ge}}10$ pp); $\\Delta$ uses unrounded means. "
            f"On $16{{\\times}}16$, $V_{{\\mathrm{{base}}}}{{=}}0.0000$ rounds {v16_m_sci}/{v16_v_sci}.}}"
        ),
        r"  \label{tab:main_summary}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{2.2pt}",
        r"  \begin{tabular}{@{}llrrrrrrr@{}}",
        r"    \toprule",
        r"    \textbf{Lake (Steps)} & \textbf{Grp} & $\E[T_{\mathrm{hit}}^{\mathrm{rand}}]$ & $\pi^*_{0.99}$ / $+\varepsilon{=}.05$ & \textbf{Base Succ [min--max]} & $V_{\mathrm{base}}$ & \textbf{Opt Succ [min--max]} & $V_{\mathrm{opt}}$ & $\Delta$ \textbf{(pp)} \\",
        r"    \midrule",
    ]
    specs = [("8x8", r"$8{\times}8$ (100k)"), ("12x12", r"$12{\times}12$ (1M)"), ("16x16", r"$16{\times}16$ (500k)")]
    for idx, (sz, label) in enumerate(specs):
        b = _read_json(root / f"results/baseline/{sz}/aggregate.json")["groups"]
        o = _read_json(root / f"results/optimistic/{sz}/aggregate.json")["groups"]
        r = _read_json(root / f"results/oracle/oracle_{sz}.json")["group_summary"]
        for g_idx, (g, glbl) in enumerate([("main", "Main"), ("validation", "Val")]):
            prefix = f"    \\multirow{{2}}{{*}}{{{label}}}" if g_idx == 0 else "    "
            ehit = _fmt_sci(r[g]["random_expected_steps_per_goal"], 2)
            ora = f"{100*r[g]['optimal_disc_mean_success']:.2f} / {100*r[g]['optimal_eps05_mean_success']:.2f}"
            bm, bmin, bmax = b[g]["mean_success"], b[g]["minimum_success"], b[g]["maximum_success"]
            om, omin, omax = o[g]["mean_success"], o[g]["minimum_success"], o[g]["maximum_success"]
            delta = (om - bm) * 100.0
            if sz == "16x16":
                b_str = f"{100*bm:.4f} {_fmt_range(bmin, bmax, tiny=True)}"
            else:
                b_str = f"{100*bm:.2f} {_fmt_range(bmin, bmax)}"
            o_str = f"\\textbf{{{100*om:.2f}}} {_fmt_range(omin, omax)}"
            d_str = f"\\textbf{{+{delta:.2f}}}" if delta >= 10 else f"+{delta:.2f}"
            lines.append(
                f"{prefix} & {glbl} & {ehit} & {ora} & {b_str} & {b[g]['mean_return']:.4f} & {o_str} & \\textbf{{{o[g]['mean_return']:.4f}}} & {d_str} \\\\"
            )
        if idx < len(specs) - 1:
            lines.append(r"    \midrule")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "tab1_main.tex").write_text("\n".join(lines) + "\n")


def generate_tab2(root: Path, out_dir: Path):
    """Table 2: Controlled 16x16 configurations on BOTH main and held-out validation maps with [min-max] dispersion."""
    s16 = _read_json(root / "results/studies/studies_16x16.json")
    o16 = _read_json(root / "results/oracle/oracle_16x16.json")["group_summary"]
    om_s = 100.0 * o16["main"]["optimal_disc_mean_success"]
    om_v = o16["main"]["optimal_disc_mean_return"]
    ov_s = 100.0 * o16["validation"]["optimal_disc_mean_success"]
    ov_v = o16["validation"]["optimal_disc_mean_return"]

    order = [
        ("baseline_q0_500k", r"Baseline ($Q_0{=}0$, $\varepsilon{:}1{\to}.05$)", "500k"),
        ("baseline_q0_2M", r"Baseline ($4{\times}$ steps, dec.\ 1.6M)", "2.0M"),
        ("opt_q1_matched_500k", r"Opt.\ matched ($\varepsilon{:}1{\to}.05$)", "500k"),
        ("opt_q1_eps00_500k", r"Opt.\ greedy ($\varepsilon{=}0, \alpha{=}0.1$)", "500k"),
        ("opt_q1_eps00_a02_500k", r"Opt.\ greedy ($\varepsilon{=}0, \alpha{=}0.2$)", "500k"),
        ("opt_q1_eps05_500k", r"Opt.\ ($\varepsilon{=}.05, \alpha{=}0.2$)", "500k"),
        ("ucbq_c005_500k", r"Opt.\ + MBIE-EB-style ($c{=}.05$)", "500k"),
        ("opt_per_500k", r"Opt.\ + PER ($\varepsilon{=}0$, 3/step)", "500k"),
        ("opt_dyna_ps_eps00_500k", r"Opt.\ + Dyna-PS ($\varepsilon{=}0, K{=}15$)", "500k"),
        ("opt_dyna_ps_500k", r"Opt.\ + Dyna-PS ($\varepsilon{=}.02, K{=}15$)", "500k"),
        ("opt_q1_eps00_2M", r"Opt.\ greedy ($\varepsilon{=}0, \alpha{=}0.1$)", "2.0M"),
        ("ucbq_c005_2M", r"Opt.\ + MBIE-EB-style ($c{=}.05$)", "2.0M"),
    ]

    # Dynamically identify best main/val success and return within each budget
    best = {}
    for bud_lbl in ("500k", "2.0M"):
        keys_b = [k for k, _, b in order if b == bud_lbl]
        best[(bud_lbl, "ms")] = max(keys_b, key=lambda k: s16["methods"][k]["mean_success"][-1])
        best[(bud_lbl, "mv")] = max(keys_b, key=lambda k: s16["methods"][k]["mean_return"][-1])
        best[(bud_lbl, "vs")] = max(keys_b, key=lambda k: s16["validation"][k]["mean_success"][-1])
        best[(bud_lbl, "vv")] = max(keys_b, key=lambda k: s16["validation"][k]["mean_return"][-1])

    def med_first_goal_censored(fg_list, budget):
        vals = sorted([x if x > 0 else budget + 1 for x in fg_list])
        med = vals[len(vals) // 2]
        if med > budget:
            return f"$>${budget//1000}k"
        return f"{med:,}"

    def succ_with_range(entry):
        mean_val = entry["mean_success"][-1]
        per_run = entry["final_per_run_success"]
        lo, hi = min(per_run), max(per_run)
        if mean_val < 1e-4:
            return f"{100*mean_val:.4f}", _fmt_range(lo, hi, tiny=True)
        return f"{100*mean_val:.2f}", _fmt_range(lo, hi)

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        (
            r"  \caption{\textbf{$16{\times}16$ configurations (9 methods, two budgets; 9 runs/split, frozen hyperparameters).} "
            r"Opt.\ rows use $Q_0{=}1$; \emph{Hits}: main/val runs (of 9) hitting $G$; \emph{Med.\ 1st $G$}: main median ($>B$ if none). "
            r"Bold: best mean per budget. PER/Dyna-PS add updates (3 sample vs.\ $\le 16$ expected/step; sample-matched, independent seeds). "
            f"Oracle $\\pi^*_{{0.99}}$: ${om_s:.2f}\\%$ (${om_v:.4f}$) main; ${ov_s:.2f}\\%$ (${ov_v:.4f}$) val.}}"
        ),
        r"  \label{tab:16x16_methods}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{1.6pt}",
        r"  \begin{tabular}{@{}lccrrrrr@{}}",
        r"    \toprule",
        r"    & & & \multicolumn{3}{c}{\textbf{Main Maps (2018--2020)}} & \multicolumn{2}{c}{\textbf{Validation (2021--2023)}} \\",
        r"    \cmidrule(lr){4-6}\cmidrule(lr){7-8}",
        r"    \textbf{Configuration (Zero Oracle Access)} & \textbf{Steps} & \textbf{Hits} & \textbf{Med.\ 1st} $G$ & \textbf{Succ [min--max]} & $V(s_0)$ & \textbf{Succ [min--max]} & $V(s_0)$ \\",
        r"    \midrule",
    ]
    for key, lbl, bud_str in order:
        m = s16["methods"][key]
        v = s16["validation"][key]
        bud = m["steps"][-1]
        mh = sum(1 for x in m["first_goal_step"] if x > 0)
        vh = sum(1 for x in v["first_goal_step"] if x > 0)
        med_m = med_first_goal_censored(m["first_goal_step"], bud)
        ms_num, ms_rng = succ_with_range(m)
        vs_num, vs_rng = succ_with_range(v)
        mv = f"{m['mean_return'][-1]:.4f}"
        vv = f"{v['mean_return'][-1]:.4f}"
        if key == best[(bud_str, "ms")]:
            ms_num = f"\\textbf{{{ms_num}}}"
        if key == best[(bud_str, "vs")]:
            vs_num = f"\\textbf{{{vs_num}}}"
        if key == best[(bud_str, "mv")]:
            mv = f"\\textbf{{{mv}}}"
        if key == best[(bud_str, "vv")]:
            vv = f"\\textbf{{{vv}}}"
        lines.append(
            f"    {lbl} & {bud_str} & {mh}/{vh} & {med_m} & {ms_num} {ms_rng} & {mv} & {vs_num} {vs_rng} & {vv} \\\\"
        )
        if key in ("baseline_q0_2M", "ucbq_c005_500k", "opt_dyna_ps_500k"):
            lines.append(r"    \midrule")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "tab2_16x16.tex").write_text("\n".join(lines) + "\n")


def generate_tabA1(root: Path, out_dir: Path):
    """Table A1: Exact per-map Bellman oracle, shortest zero-hole-risk safe policy, and absorbing Markov stats."""
    safe_stats = _safe_shortest_path_stats(root)
    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        (
            r"  \caption{\textbf{Per-map exact Bellman oracles, shortest zero-hole-risk policy ($\pi^*_{\mathrm{safe}}$), and absorbing Markov statistics across all 18 maps.} "
            r"All maps admit $P_{\mathrm{safe}}(\text{reach }G){=}1$ with zero hole risk; $\E[T_{\mathrm{safe}}]$ is the expected steps to reach $G$ under $\pi^*_{\mathrm{safe}}$, "
            r"$L^{\pi^*}_{\mathrm{succ}}$ is the expected arrival length under $\pi^*_{0.99}$ conditioned on reaching $G$, and $\pi^*_{\varepsilon=.05}$ uses $10^{-9}$ tie tolerance on $Q^*$.}"
        ),
        r"  \label{tab:app_maps}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3.1pt}",
        r"  \begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"    \toprule",
        r"    \textbf{Lake} & \textbf{Map (Grp)} & $\pi^*_{0.99}$ \textbf{(\%)} & $L^{\pi^*}_{\mathrm{succ}}$ & $V^{\pi^*}_{H_{\max}}$ & $V^*(s_0)$ & $\E[T_{\mathrm{safe}}]$ & $\pi^*_{\varepsilon=.05}$ \textbf{(\%)} & $p_G^{\mathrm{rand}}$ & $\E[T_{\mathrm{abs}}^{\mathrm{rand}}]$ & $\E[T_{\mathrm{hit}}^{\mathrm{rand}}]$ \\",
        r"    \midrule",
    ]
    for sz_idx, (sz, sz_lbl) in enumerate([("8x8", r"$8{\times}8$"), ("12x12", r"$12{\times}12$"), ("16x16", r"$16{\times}16$")]):
        o = _read_json(root / f"results/oracle/oracle_{sz}.json")["maps"]
        keys = [
            ("main", 2018, "2018 (M)"), ("main", 2019, "2019 (M)"), ("main", 2020, "2020 (M)"),
            ("validation", 2021, "2021 (V)"), ("validation", 2022, "2022 (V)"), ("validation", 2023, "2023 (V)"),
        ]
        for idx, (g, mseed, mlbl) in enumerate(keys):
            m = o[f"{g}_map_{mseed}"]
            od = m["optimal_discounted_eval"]
            oe = m["optimal_with_eps05_eval"]
            mr = m["markov_random"]
            sf = safe_stats[(sz, g, mseed)]
            pref = f"    \\multirow{{6}}{{*}}{{{sz_lbl}}}" if idx == 0 else "    "
            pg_str = _fmt_sci(mr["goal_absorption_prob"], 2)
            ehit = int(round(mr["expected_steps_per_goal"]))
            lines.append(
                f"{pref} & {mlbl} & {100*od['success_probability']:.2f} & {od['successful_episode_length']:.1f} & "
                f"{od['discounted_return']:.4f} & {m['vi_gamma_v0']:.4f} & {sf['expected_safe_steps']:.1f} & "
                f"{100*oe['success_probability']:.2f} & {pg_str} & {mr['expected_steps_to_absorption']:.1f} & {ehit:,} \\\\"
            )
        if sz_idx < 2:
            lines.append(r"    \midrule")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "tabA1_maps.tex").write_text("\n".join(lines) + "\n")


def generate_tabA2(root: Path, out_dir: Path):
    """Table A2: Complete, programmatically generated 8x8 ablation table (28 rows, 23 distinct cohorts)."""
    s8 = _read_json(root / "results/studies/studies_8x8.json")["studies"]
    sections = [
        (r"$\varepsilon$-Floor", "epsilon_floor", [
            ("eps_const_0.00_q0", r"Pure greedy ($\varepsilon{\equiv}0, Q_0{=}0$)"),
            ("eps_const_0.00_q1_opt", r"Pure optimistic ($\varepsilon{\equiv}0, Q_0{=}1$)"),
            ("eps_lin_to_0.00", r"Linear $1{\to}0.00$"),
            ("eps_lin_to_0.01", r"Linear $1{\to}0.01$"),
            ("eps_lin_to_0.05_base", r"Linear $1{\to}0.05$ (base)"),
            ("eps_lin_to_0.15", r"Linear $1{\to}0.15$"),
            ("eps_lin_to_0.30", r"Linear $1{\to}0.30$"),
            ("eps_lin_to_0.50", r"Linear $1{\to}0.50$"),
            ("eps_const_1.00_rand", r"Uniform random ($\varepsilon{\equiv}1.00$)"),
        ]),
        (r"$\varepsilon$-Sched.", "epsilon_schedule", [
            ("lin_fast_5k", r"Linear decay 5k (fast)"),
            ("lin_base_25k", r"Linear decay 25k (base)"),
            ("lin_slow_75k", r"Linear decay 75k (slow)"),
            ("exp_25k", r"Exp.\ (to .05 at 25k)"),
            ("inv_sqrt", r"$\max(.05,(1{+}t/50)^{-1/2})$"),
        ]),
        ("Q/SARSA", "q_vs_sarsa", [
            ("qlearning_eps05", r"Q-learning ($\varepsilon_{\mathrm{final}}{=}.05$)"),
            ("sarsa_eps05", r"SARSA ($\varepsilon_{\mathrm{final}}{=}.05$)"),
            ("qlearning_eps15", r"Q-learning ($\varepsilon_{\mathrm{final}}{=}.15$)"),
            ("sarsa_eps15", r"SARSA ($\varepsilon_{\mathrm{final}}{=}.15$)"),
            ("qlearning_eps30", r"Q-learning ($\varepsilon_{\mathrm{final}}{=}.30$)"),
            ("sarsa_eps30", r"SARSA ($\varepsilon_{\mathrm{final}}{=}.30$)"),
        ]),
        (r"Step $\alpha$", "alpha_robbins_monro", [
            ("step_0.7_to_0.1_base", r"Step $0.7{\to}0.1$ at 37.5k"),
            ("const_0.05", r"Constant $\alpha{=}0.05$"),
            ("const_0.10", r"Constant $\alpha{=}0.10$"),
            ("const_0.30", r"Constant $\alpha{=}0.30$"),
            ("const_0.70", r"Constant $\alpha{=}0.70$"),
            ("poly_omega_0.6", r"Poly.\ $(1{+}N)^{-0.6}$"),
            ("poly_omega_0.8", r"Poly.\ $(1{+}N)^{-0.8}$"),
            ("poly_omega_1.0", r"Poly.\ $(1{+}N)^{-1.0}$"),
        ]),
    ]

    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        (
            r"  \caption{\textbf{Complete $8{\times}8$ ablation results (9 main runs, 100k steps, 28 rows covering 23 distinct cohorts).} "
            r"The baseline repeats once per study, and the Q-learning rows at $\varepsilon_{\mathrm{final}}{\in}\{0.15,0.30\}$ repeat the corresponding $\varepsilon$-floor rows. "
            r"\emph{Gr.}: frozen greedy success; \emph{On.}: online $\varepsilon$-greedy success ($\varepsilon{=}0.05$ for schedule and step-size panels); "
            r"\emph{Goals}: total training goals summed over 9 runs. Non-step-size ablations inherit $\alpha{:}0.7{\to}0.1$ at 37.5k; linear $\varepsilon$-floor runs decay over 25k steps.}"
        ),
        r"  \label{tab:app_eps}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{2.5pt}",
        r"  \begin{tabular}{@{}llrrrrrrr@{}}",
        r"    \toprule",
        r"    \textbf{Study} & \textbf{Configuration} & \textbf{Gr.\ (\%)} & \textbf{[min--max]} & \textbf{On.\ (\%)} & $V_{\mathrm{gr}}$ & $V_{\mathrm{on}}$ & $\|Q{-}Q^*\|_\infty$ & \textbf{Goals} \\",
        r"    \midrule",
    ]
    for s_idx, (slbl, skey, rows) in enumerate(sections):
        for r_idx, (rkey, rlbl) in enumerate(rows):
            ev = s8[skey][rkey]
            gr = 100.0 * ev["mean_greedy_success"][-1]
            gmin = 100.0 * min(ev["final_per_run_greedy_success"])
            gmax = 100.0 * max(ev["final_per_run_greedy_success"])
            on = 100.0 * ev["mean_online_success"][-1]
            vg = ev["mean_greedy_return"][-1]
            vo = ev["mean_online_return"][-1]
            ql = ev["mean_q_linf"][-1]
            gl = ev["total_training_goals"]
            pref = f"    \\multirow{{{len(rows)}}}{{*}}{{{slbl}}}" if r_idx == 0 else "    "
            lines.append(
                f"{pref} & {rlbl} & {gr:.2f} & [{gmin:.1f}--{gmax:.1f}] & {on:.2f} & {vg:.4f} & {vo:.4f} & {ql:.4f} & {gl:,} \\\\"
            )
        if s_idx < len(sections) - 1:
            lines.append(r"    \midrule")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "tabA2_ablations.tex").write_text("\n".join(lines) + "\n")


def main():
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "report_latex" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_tab1(root, out_dir)
    generate_tab2(root, out_dir)
    generate_tabA1(root, out_dir)
    generate_tabA2(root, out_dir)
    print("Programmatically generated all 4 LaTeX tables in", out_dir)


if __name__ == "__main__":
    main()
