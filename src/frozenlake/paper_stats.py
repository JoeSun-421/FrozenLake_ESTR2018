"""Programmatically compute every in-text statistic from verified artifacts and emit JSON + LaTeX macros."""
from __future__ import annotations

import csv
import gzip
import json
from math import comb
from pathlib import Path
import numpy as np

from .oracle import epsilon_greedy_policy, exact_policy_probs, tolerance_greedy_policy, value_iteration
from .paper_tables import _safe_shortest_path_stats


def _read_json(path: Path):
    return json.loads(path.read_text())


def _two_sided_sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _poisson_binomial_cdf(probs: list[float], k_obs: int) -> float:
    """Exact P(X <= k_obs) for X = sum_i Bernoulli(p_i) via dynamic programming."""
    dp = np.array([1.0], dtype=np.float64)
    for p in probs:
        nxt = np.zeros(len(dp) + 1, dtype=np.float64)
        nxt[:-1] += dp * (1.0 - p)
        nxt[1:] += dp * p
        dp = nxt
    return float(dp[: k_obs + 1].sum())


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.1f}{{\\times}}10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    if p < 0.1:
        return f"{p:.3f}"
    return f"{p:.2f}"


def compute_all_stats(root: Path) -> dict:
    o8 = _read_json(root / "results/oracle/oracle_8x8.json")
    o12 = _read_json(root / "results/oracle/oracle_12x12.json")
    o16 = _read_json(root / "results/oracle/oracle_16x16.json")
    s8 = _read_json(root / "results/studies/studies_8x8.json")["studies"]
    s16 = _read_json(root / "results/studies/studies_16x16.json")
    sarsa_h = _read_json(root / "results/studies/sarsa_hole_metrics.json")
    safe = _safe_shortest_path_stats(root)

    # 1. Exact oracle and safe-path bounds across all 18 maps
    all_pi99 = [m["optimal_discounted_eval"]["success_probability"] for o in (o8, o12, o16) for m in o["maps"].values()]
    all_safe_succ = [v["safe_h_succ"] for v in safe.values()]
    m2019 = o8["maps"]["main_map_2019"]
    sf2019 = safe[("8x8", "main", 2019)]
    ratio_hit_main = o16["group_summary"]["main"]["random_expected_steps_per_goal"] / o8["group_summary"]["main"]["random_expected_steps_per_goal"]
    ratio_hit_val = o16["group_summary"]["validation"]["random_expected_steps_per_goal"] / o8["group_summary"]["validation"]["random_expected_steps_per_goal"]

    # 2. Exact PDL identity & epsilon=0.05 taxes (using 1e-9 tie tolerance on VI Q*)
    pdl_max_err_main = 0.0
    pdl_max_err_all = 0.0
    pdl_rel_loss_main = {}
    eps_succ_drop_main = {}
    for sz, o_obj in [("8x8", o8), ("12x12", o12), ("16x16", o16)]:
        inputs = np.load(root / f"results/baseline/{sz}/inputs.npz")
        runs = _read_json(root / f"results/baseline/{sz}/runs.json")
        seen = set()
        v_stars_main, v_eps_main = [], []
        for i, r in enumerate(runs):
            key = (r["group"], r["map_seed"])
            if key in seen:
                continue
            seen.add(key)
            model = tuple(inputs[k][i] for k in ["probability", "next_state", "reward", "terminal"])
            term = inputs["terminal_states"][i]
            vi = value_iteration(model, term, gamma=0.99)
            q_star, v_star = vi["q_star"], vi["v_star"]
            pi_eps = epsilon_greedy_policy(q_star, 0.05, atol=1e-9)
            p, ns, rew, done = model
            n_s = len(term)
            P_pi = np.zeros((n_s, n_s), dtype=np.float64)
            r_pi = np.zeros(n_s, dtype=np.float64)
            for s in range(n_s):
                if term[s]:
                    continue
                for a in range(4):
                    pa = pi_eps[s, a]
                    for k in range(3):
                        prob = pa * p[s, a, k]
                        r_pi[s] += prob * rew[s, a, k]
                        if not done[s, a, k]:
                            P_pi[s, int(ns[s, a, k])] += prob
            v_eps = np.linalg.solve(np.eye(n_s) - 0.99 * P_pi, r_pi)
            adv = np.zeros(n_s, dtype=np.float64)
            adv[~term] = 0.05 * (v_star[~term] - q_star[~term].mean(axis=1))
            rhs = np.linalg.solve(np.eye(n_s) - 0.99 * P_pi, adv)
            err = abs((v_star[0] - v_eps[0]) - rhs[0])
            pdl_max_err_all = max(pdl_max_err_all, err)
            if r["group"] == "main":
                pdl_max_err_main = max(pdl_max_err_main, err)
                v_stars_main.append(float(v_star[0]))
                v_eps_main.append(float(v_eps[0]))
        pdl_rel_loss_main[sz] = float((sum(v_stars_main) - sum(v_eps_main)) / sum(v_stars_main))
        gs = o_obj["group_summary"]["main"]
        eps_succ_drop_main[sz] = float(gs["optimal_disc_mean_success"] - gs["optimal_eps05_mean_success"])

    # 3. Prop. 1 restart-chain matrix powers, truncation bounds, and exact Poisson-binomial tails on 16x16
    inputs16 = np.load(root / "results/baseline/16x16/inputs.npz")
    runs16 = _read_json(root / "results/baseline/16x16/runs.json")
    snaps16 = np.load(root / "results/baseline/16x16/snapshots.npz")
    agg16 = _read_json(root / "results/baseline/16x16/aggregate.json")
    opt16_snaps = np.load(root / "results/optimistic/16x16/snapshots.npz")

    B = 500_000
    surv_by_map = {}
    max_pois_gap = 0.0
    max_trunc_ep = max(m["random_eval"]["truncation_probability"] for m in o16["maps"].values())
    max_trunc_union_b = 0.0
    seen = set()
    for i, r in enumerate(runs16):
        mkey = f"{r['group']}_map_{r['map_seed']}"
        if mkey in seen:
            continue
        seen.add(mkey)
        p, ns, rew, done = [inputs16[k][i] for k in ["probability", "next_state", "reward", "terminal"]]
        term = inputs16["terminal_states"][i]
        tr = np.flatnonzero(~term)
        idx_map = {int(s): j for j, s in enumerate(tr)}
        m = len(tr)
        P_tilde = np.zeros((m, m), dtype=np.float64)
        for j, s in enumerate(tr):
            for a in range(4):
                for k in range(3):
                    prob = 0.25 * p[s, a, k]
                    nxt = int(ns[s, a, k])
                    if done[s, a, k]:
                        if rew[s, a, k] == 0:
                            P_tilde[j, idx_map[0]] += prob
                    else:
                        P_tilde[j, idx_map[nxt]] += prob
        # Exact matrix power P_tilde^B via binary exponentiation (zeroing subnormals to avoid BLAS warnings)
        res_mat = np.eye(m, dtype=np.float64)
        base_mat = P_tilde.copy()
        exp = B
        with np.errstate(all="ignore"):
            while exp > 0:
                if exp & 1:
                    res_mat = res_mat @ base_mat
                    res_mat[res_mat < 1e-300] = 0.0
                base_mat = base_mat @ base_mat
                base_mat[base_mat < 1e-300] = 0.0
                exp >>= 1
        assert np.all(np.isfinite(res_mat)), f"Non-finite entries in P_tilde^B for {mkey}"
        p_zero = float(res_mat[idx_map[0]].sum())
        ehit = o16["maps"][mkey]["markov_random"]["expected_steps_per_goal"]
        eabs = o16["maps"][mkey]["markov_random"]["expected_steps_to_absorption"]
        p_trunc = o16["maps"][mkey]["random_eval"]["truncation_probability"]
        max_trunc_union_b = max(max_trunc_union_b, (B / eabs) * p_trunc)
        p_pois = float(np.exp(-B / ehit))
        max_pois_gap = max(max_pois_gap, abs(p_zero - p_pois))
        surv_by_map[mkey] = p_zero

    probs_main = [surv_by_map[f"main_map_{r['map_seed']}"] for r in runs16 if r["group"] == "main"]
    probs_val = [surv_by_map[f"validation_map_{r['map_seed']}"] for r in runs16 if r["group"] == "validation"]
    probs_all = probs_main + probs_val
    q_final16 = snaps16["q"][-1]
    zero_main = sum(1 for i, r in enumerate(runs16) if r["group"] == "main" and np.all(q_final16[i] == 0))
    zero_val = sum(1 for i, r in enumerate(runs16) if r["group"] == "validation" and np.all(q_final16[i] == 0))
    zero_all = zero_main + zero_val
    nonzero_counts = [int(np.count_nonzero(q_final16[i, ~inputs16["terminal_states"][i]])) for i in range(len(runs16))]

    # 4. 16x16 map 2018 spatial decay R^2 on log10(1 + visits)
    ep_count_rep16 = int(agg16["representative"]["completed_training_episodes"])
    mc_v = np.array(o16["maps"]["main_map_2018"]["markov_random"]["expected_visits_from_start"])
    emp_v = snaps16["visits"][-1, 0].sum(axis=1)
    nonterm16 = ~inputs16["terminal_states"][0]
    dists16 = np.array([r + c for r in range(16) for c in range(16)])
    d_vals = sorted(set(dists16[nonterm16]))
    th_d = np.array([np.mean(mc_v[nonterm16 & (dists16 == d)] * ep_count_rep16) for d in d_vals])
    em_d = np.array([np.mean(emp_v[nonterm16 & (dists16 == d)]) for d in d_vals])
    def _identity_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    r2_binned = _identity_r2(np.log10(1.0 + em_d), np.log10(1.0 + th_d))
    r2_cell = _identity_r2(np.log10(1.0 + emp_v[nonterm16]), np.log10(1.0 + mc_v[nonterm16] * ep_count_rep16))

    # 5. Exact 108-run MC calibration with 5000*p*(1-p) >= 1
    mc_diffs, nondeg_tot, nondeg_in2s = [], 0, 0
    for variant in ("baseline", "optimistic"):
        for sz in ("8x8", "12x12", "16x16"):
            with (root / f"results/{variant}/{sz}/summary.csv").open() as f:
                for row in csv.DictReader(f):
                    pe = float(row["success_probability"])
                    pm = float(row["monte_carlo_success"])
                    mc_diffs.append(abs(pm - pe))
                    if 5000.0 * pe * (1.0 - pe) >= 1.0:
                        nondeg_tot += 1
                        se = np.sqrt(pe * (1.0 - pe) / 5000.0)
                        if abs(pm - pe) <= 2.0 * se:
                            nondeg_in2s += 1

    # 6. 8x8 representative run (map 2018/seed 11): training window, optimal action agreement, per-map V gaps
    ep_path8 = root / "results/baseline/8x8/main/map_2018/seed_11/episodes.csv.gz"
    with gzip.open(ep_path8, "rt") as f:
        ep8 = np.atleast_1d(np.genfromtxt(f, delimiter=",", names=True))
    smooth8 = np.convolve(ep8["reward"], np.ones(100) / 100.0, mode="valid")
    train_win_mean = float(smooth8[2500 - 100 : 3260 - 100 + 1].mean())
    inputs8 = np.load(root / "results/baseline/8x8/inputs.npz")
    snaps8 = np.load(root / "results/baseline/8x8/snapshots.npz")
    m8_0 = tuple(inputs8[k][0] for k in ["probability", "next_state", "reward", "terminal"])
    term8_0 = inputs8["terminal_states"][0]
    vi8_0 = value_iteration(m8_0, term8_0, gamma=0.99)
    q_l8 = snaps8["q"][-1, 0]
    opt_set = vi8_0["q_star"] >= (vi8_0["v_star"][:, None] - 1e-9)
    nonterm8_0 = ~term8_0
    learned_best = np.argmax(q_l8, axis=1)
    agree_states = int(sum(1 for s in np.flatnonzero(nonterm8_0) if opt_set[s, learned_best[s]]))
    # Occupancy under pi*_{0.99}
    pi_s0 = tolerance_greedy_policy(vi8_0["q_star"], atol=1e-9)
    p0, ns0, _, d0 = m8_0
    cont0 = ((p0 * pi_s0[:, :, None]) * (~d0)).reshape(len(p0), -1)
    edges0 = ns0.ravel()
    mass0 = np.zeros(len(p0)); mass0[0] = 1.0
    occ0 = np.zeros(len(p0))
    for _ in range(256):
        occ0 += mass0
        mass0 = np.bincount(edges0, weights=(mass0[:, None] * cont0).ravel(), minlength=len(p0))
    agree_mask = np.array([bool(opt_set[s, learned_best[s]]) if nonterm8_0[s] else False for s in range(len(p0))])
    agree_occ_frac = float(occ0[agree_mask].sum() / occ0[nonterm8_0].sum())

    # 8x8 per-map return gaps
    v_gaps_8 = {}
    for ms in (2018, 2019, 2020):
        sub = [r["return_gap"] for r in o8["runs"] if r["group"] == "main" and r["map_seed"] == ms]
        v_gaps_8[str(ms)] = float(np.mean(sub))

    # 12x12 per-map validation means & map 2022 ratio
    ratio_12_m2022 = o12["maps"]["validation_map_2022"]["markov_random"]["expected_steps_per_goal"] / o12["group_summary"]["main"]["random_expected_steps_per_goal"]
    with (root / "results/baseline/12x12/summary.csv").open() as f:
        b12_rows = list(csv.DictReader(f))
    b12_val_by_map = {
        ms: float(np.mean([float(r["success_probability"]) for r in b12_rows if r["group"] == "validation" and int(r["map_seed"]) == ms]))
        for ms in (2021, 2022, 2023)
    }

    # 7. Paired sign tests (8x8 studies, SARSA, 12x12, 16x16)
    def paired_wl(a, b):
        w = sum(1 for x, y in zip(a, b) if x > y + 1e-12)
        l = sum(1 for x, y in zip(a, b) if y > x + 1e-12)
        return w, l, _two_sided_sign_test(w, l)

    base_gr = s8["epsilon_floor"]["eps_lin_to_0.05_base"]["final_per_run_greedy_success"]
    base_vr = s8["epsilon_floor"]["eps_lin_to_0.05_base"]["final_per_run_greedy_return"]
    e00_gr = s8["epsilon_floor"]["eps_lin_to_0.00"]["final_per_run_greedy_success"]
    opt8_gr = s8["epsilon_floor"]["eps_const_0.00_q1_opt"]["final_per_run_greedy_success"]
    opt8_vr = s8["epsilon_floor"]["eps_const_0.00_q1_opt"]["final_per_run_greedy_return"]
    l75_gr = s8["epsilon_schedule"]["lin_slow_75k"]["final_per_run_greedy_success"]

    sarsa_stats = {}
    for ef_str in ("05", "15", "30"):
        qk, sk = f"qlearning_eps{ef_str}", f"sarsa_eps{ef_str}"
        q_gr = s8["q_vs_sarsa"][qk]["final_per_run_greedy_success"]
        s_gr = s8["q_vs_sarsa"][sk]["final_per_run_greedy_success"]
        q_on = sarsa_h[qk]["per_run_online_succ"]
        s_on = sarsa_h[sk]["per_run_online_succ"]
        q_hf = sarsa_h[qk]["per_run_hole_fail"]
        s_hf = sarsa_h[sk]["per_run_hole_fail"]
        q_l1 = sarsa_h[qk]["per_run_l1_to_hole"]
        s_l1 = sarsa_h[sk]["per_run_l1_to_hole"]
        gw, gl, gp = paired_wl(q_gr, s_gr)
        ow, ol, op = paired_wl(s_on, q_on)
        hw, hl, hp = paired_wl(s_hf, q_hf)
        lw, ll, lp = paired_wl(s_l1, q_l1)
        sarsa_stats[ef_str] = dict(
            q_beats_s_greedy_wins=gw, q_beats_s_greedy_p=gp,
            s_minus_q_online_pp=100.0 * (sarsa_h[sk]["online_succ"] - sarsa_h[qk]["online_succ"]),
            s_beats_q_online_wins=ow, s_beats_q_online_p=op,
            q_hole_fail_pct=100.0 * sarsa_h[qk]["online_hole_fail"],
            s_hole_fail_pct=100.0 * sarsa_h[sk]["online_hole_fail"],
            s_worse_hole_fail_wins=hw, s_worse_hole_fail_p=hp,
            l1_diff=sarsa_h[sk]["mean_l1_to_hole"] - sarsa_h[qk]["mean_l1_to_hole"],
            s_higher_l1_wins=lw, s_higher_l1_p=lp,
        )

    # Matched Q0=1 paired tests across sizes
    matched_tests = {}
    for sz, cdir in [("8x8", "comparison_8x8"), ("12x12", "comparison_12x12"), ("16x16", "comparison")]:
        with (root / f"results/optimistic/{cdir}/pairs.csv").open() as f:
            pr = list(csv.DictReader(f))
        for g in ("main", "validation"):
            sub = [r for r in pr if r["group"] == g]
            w, l, pv = paired_wl([float(r["candidate_success"]) for r in sub], [float(r["baseline_success"]) for r in sub])
            matched_tests[f"{sz}_{g}"] = dict(wins=w, losses=l, p=pv)
        w, l, pv = paired_wl([float(r["candidate_success"]) for r in pr], [float(r["baseline_success"]) for r in pr])
        matched_tests[f"{sz}_pooled"] = dict(wins=w, losses=l, p=pv)

    # 16x16 pooled 18-run comparisons
    def get18(key, field):
        return s16["methods"][key][field] + s16["validation"][key][field]

    per_vs_a02_s = paired_wl(get18("opt_per_500k", "final_per_run_success"), get18("opt_q1_eps00_a02_500k", "final_per_run_success"))
    per_vs_a02_v = paired_wl(get18("opt_q1_eps00_a02_500k", "final_per_run_return"), get18("opt_per_500k", "final_per_run_return"))
    dyna02_vs_00_s = paired_wl(get18("opt_dyna_ps_500k", "final_per_run_success"), get18("opt_dyna_ps_eps00_500k", "final_per_run_success"))
    dyna02_vs_00_v = paired_wl(get18("opt_dyna_ps_500k", "final_per_run_return"), get18("opt_dyna_ps_eps00_500k", "final_per_run_return"))
    opt2m_vs_mbie_s = paired_wl(get18("opt_q1_eps00_2M", "final_per_run_success"), get18("ucbq_c005_2M", "final_per_run_success"))
    opt2m_vs_mbie_v = paired_wl(get18("opt_q1_eps00_2M", "final_per_run_return"), get18("ucbq_c005_2M", "final_per_run_return"))

    med_matched = int(np.median(s16["methods"]["opt_q1_matched_500k"]["first_goal_step"]))
    med_eps00 = int(np.median(s16["methods"]["opt_q1_eps00_500k"]["first_goal_step"]))
    dyna02_mean_fg_m = float(np.mean(s16["methods"]["opt_dyna_ps_500k"]["first_goal_step"]))
    dyna02_mean_fg_v = float(np.mean(s16["validation"]["opt_dyna_ps_500k"]["first_goal_step"]))
    dyna00_mean_fg_m = float(np.mean(s16["methods"]["opt_dyna_ps_eps00_500k"]["first_goal_step"]))
    dyna00_mean_fg_v = float(np.mean(s16["validation"]["opt_dyna_ps_eps00_500k"]["first_goal_step"]))
    ehit16_m = o16["group_summary"]["main"]["random_expected_steps_per_goal"]
    ehit16_v = o16["group_summary"]["validation"]["random_expected_steps_per_goal"]

    v_ora16_m = o16["group_summary"]["main"]["optimal_disc_mean_return"]
    v_ora16_v = o16["group_summary"]["validation"]["optimal_disc_mean_return"]

    stats = dict(
        min_pi99_succ_pct=100.0 * min(all_pi99),
        min_safe_succ_pct=100.0 * min(all_safe_succ),
        map2019=dict(
            safe_steps=sf2019["expected_safe_steps"],
            safe_succ_pct=100.0 * sf2019["safe_h_succ"],
            safe_return=sf2019["safe_h_return"],
            pi99_hole_pct=100.0 * m2019["optimal_discounted_eval"]["failure_probability"],
            pi99_lsucc=m2019["optimal_discounted_eval"]["successful_episode_length"],
            pi99_return=m2019["optimal_discounted_eval"]["discounted_return"],
        ),
        hit_ratio_main=ratio_hit_main,
        hit_ratio_val=ratio_hit_val,
        pdl=dict(
            max_err_main=pdl_max_err_main,
            max_err_all=pdl_max_err_all,
            rel_loss_pct={k: 100.0 * v for k, v in pdl_rel_loss_main.items()},
            succ_drop_pp={k: 100.0 * v for k, v in eps_succ_drop_main.items()},
        ),
        prop1=dict(
            max_trunc_ep=max_trunc_ep,
            max_trunc_union_b=max_trunc_union_b,
            max_pois_gap=max_pois_gap,
            exp_zero_main=float(sum(probs_main)),
            sd_zero_main=float(np.sqrt(sum(p * (1 - p) for p in probs_main))),
            obs_zero_main=zero_main,
            pb_tail_main=_poisson_binomial_cdf(probs_main, zero_main),
            exp_zero_val=float(sum(probs_val)),
            sd_zero_val=float(np.sqrt(sum(p * (1 - p) for p in probs_val))),
            obs_zero_val=zero_val,
            pb_tail_val=_poisson_binomial_cdf(probs_val, zero_val),
            exp_zero_pooled=float(sum(probs_all)),
            sd_zero_pooled=float(np.sqrt(sum(p * (1 - p) for p in probs_all))),
            obs_zero_pooled=zero_all,
            pb_tail_pooled=_poisson_binomial_cdf(probs_all, zero_all),
            nonzero_counts=nonzero_counts,
        ),
        spatial_16x16=dict(ep_count_rep=ep_count_rep16, r2_binned=r2_binned, r2_cell=r2_cell),
        mc_calibration=dict(max_diff_pp=100.0 * max(mc_diffs), nondeg_total=nondeg_tot, nondeg_within_2sigma=nondeg_in2s),
        rep_8x8=dict(
            train_win_pct=100.0 * train_win_mean,
            learned_greedy_pct=100.0 * o8["runs"][0]["final_success"],
            learned_eps05_pct=100.0 * o8["runs"][0]["final_success_eps05"],
            oracle_eps05_pct=100.0 * o8["maps"]["main_map_2018"]["optimal_with_eps05_eval"]["success_probability"],
            agree_states=agree_states,
            total_transient=int(nonterm8_0.sum()),
            agree_occ_pct=100.0 * agree_occ_frac,
            v_gaps_by_map=v_gaps_8,
        ),
        val_12x12=dict(ratio_map2022=ratio_12_m2022, by_map_pct={str(k): 100.0 * v for k, v in b12_val_by_map.items()}),
        tests_8x8=dict(
            eps0_vs_base=dict(diff_pp=100.0 * (np.mean(e00_gr) - np.mean(base_gr)), wins=paired_wl(e00_gr, base_gr)[0], p=paired_wl(e00_gr, base_gr)[2]),
            opt_vs_base_succ=dict(wins=paired_wl(opt8_gr, base_gr)[0], p=paired_wl(opt8_gr, base_gr)[2]),
            opt_vs_base_ret=dict(wins=paired_wl(opt8_vr, base_vr)[0], p=paired_wl(opt8_vr, base_vr)[2]),
            lin25_vs_75=dict(wins=paired_wl(base_gr, l75_gr)[0], p=paired_wl(base_gr, l75_gr)[2]),
            sarsa=sarsa_stats,
        ),
        matched_tests=matched_tests,
        tests_16x16=dict(
            dithering_med_ratio=med_matched / med_eps00,
            per_vs_a02_succ=dict(wins=per_vs_a02_s[0], p=per_vs_a02_s[2]),
            per_vs_a02_lower_ret=dict(wins=per_vs_a02_v[0], p=per_vs_a02_v[2]),
            per_min_succ_pct=100.0 * min(get18("opt_per_500k", "final_per_run_success")),
            dyna02_vs_00_succ=dict(wins=dyna02_vs_00_s[0], p=dyna02_vs_00_s[2]),
            dyna02_vs_00_ret=dict(wins=dyna02_vs_00_v[0], p=dyna02_vs_00_v[2]),
            dyna00_mean_fg_main=dyna00_mean_fg_m,
            dyna00_mean_fg_val=dyna00_mean_fg_v,
            dyna02_mean_fg_main=dyna02_mean_fg_m,
            dyna02_mean_fg_val=dyna02_mean_fg_v,
            dyna00_speedup_main=ehit16_m / dyna00_mean_fg_m,
            dyna02_speedup_main=ehit16_m / dyna02_mean_fg_m,
            dyna02_speedup_val=ehit16_v / dyna02_mean_fg_v,
            opt2m_vs_mbie_succ=dict(wins=opt2m_vs_mbie_s[0], p=opt2m_vs_mbie_s[2]),
            opt2m_vs_mbie_ret=dict(wins=opt2m_vs_mbie_v[0], p=opt2m_vs_mbie_v[2]),
            ret_pct_oracle=dict(
                opt2m_main=100.0 * s16["methods"]["opt_q1_eps00_2M"]["mean_return"][-1] / v_ora16_m,
                opt2m_val=100.0 * s16["validation"]["opt_q1_eps00_2M"]["mean_return"][-1] / v_ora16_v,
                per_main=100.0 * s16["methods"]["opt_per_500k"]["mean_return"][-1] / v_ora16_m,
                per_val=100.0 * s16["validation"]["opt_per_500k"]["mean_return"][-1] / v_ora16_v,
                dyna_main=100.0 * s16["methods"]["opt_dyna_ps_500k"]["mean_return"][-1] / v_ora16_m,
                dyna_val=100.0 * s16["validation"]["opt_dyna_ps_500k"]["mean_return"][-1] / v_ora16_v,
            ),
        ),
    )
    return stats


def write_latex_macros(stats: dict, out_path: Path):
    p = stats["prop1"]
    pdl = stats["pdl"]
    sa = stats["tests_8x8"]["sarsa"]
    t16 = stats["tests_16x16"]
    r8 = stats["rep_8x8"]
    m2019 = stats["map2019"]
    mc = stats["mc_calibration"]
    sp = stats["spatial_16x16"]
    v12 = stats["val_12x12"]
    def _fmt_sci_ceil(x: float) -> str:
        exp = int(np.floor(np.log10(x)))
        mant = np.ceil((x / (10 ** exp)) * 10.0) / 10.0
        return f"{mant:.1f}{{\\times}}10^{{{exp}}}"

    macros = [
        "% Auto-generated by src/frozenlake/paper_stats.py -- DO NOT EDIT BY HAND",
        f"\\newcommand{{\\statMinPiSucc}}{{{stats['min_pi99_succ_pct']:.2f}}}",
        f"\\newcommand{{\\statMinSafeSucc}}{{{stats['min_safe_succ_pct']:.2f}}}",
        f"\\newcommand{{\\statHitRatioMain}}{{{stats['hit_ratio_main']:.0f}}}",
        f"\\newcommand{{\\statHitRatioVal}}{{{stats['hit_ratio_val']:.0f}}}",
        f"\\newcommand{{\\statMapTwoNineSafeSteps}}{{{m2019['safe_steps']:.1f}}}",
        f"\\newcommand{{\\statMapTwoNineSafeSucc}}{{{m2019['safe_succ_pct']:.2f}}}",
        f"\\newcommand{{\\statMapTwoNineSafeRet}}{{{m2019['safe_return']:.4f}}}",
        f"\\newcommand{{\\statMapTwoNineHoleRisk}}{{{m2019['pi99_hole_pct']:.2f}}}",
        f"\\newcommand{{\\statMapTwoNineLSucc}}{{{m2019['pi99_lsucc']:.1f}}}",
        f"\\newcommand{{\\statMapTwoNineRet}}{{{m2019['pi99_return']:.4f}}}",
        f"\\newcommand{{\\statPdlErrAll}}{{{_fmt_sci_ceil(pdl['max_err_all'])}}}",
        f"\\newcommand{{\\statPdlRelEight}}{{{pdl['rel_loss_pct']['8x8']:.1f}}}",
        f"\\newcommand{{\\statPdlRelTwelve}}{{{pdl['rel_loss_pct']['12x12']:.1f}}}",
        f"\\newcommand{{\\statPdlRelSixteen}}{{{pdl['rel_loss_pct']['16x16']:.1f}}}",
        f"\\newcommand{{\\statEpsDropEight}}{{{pdl['succ_drop_pp']['8x8']:.2f}}}",
        f"\\newcommand{{\\statEpsDropTwelve}}{{{pdl['succ_drop_pp']['12x12']:.2f}}}",
        f"\\newcommand{{\\statEpsDropSixteen}}{{{pdl['succ_drop_pp']['16x16']:.2f}}}",
        f"\\newcommand{{\\statPropZeroExpMain}}{{{p['exp_zero_main']:.2f}}}",
        f"\\newcommand{{\\statPropZeroSdMain}}{{{p['sd_zero_main']:.2f}}}",
        f"\\newcommand{{\\statPropTailMain}}{{{p['pb_tail_main']:.3f}}}",
        f"\\newcommand{{\\statPropZeroExpVal}}{{{p['exp_zero_val']:.2f}}}",
        f"\\newcommand{{\\statPropZeroSdVal}}{{{p['sd_zero_val']:.2f}}}",
        f"\\newcommand{{\\statPropTailVal}}{{{p['pb_tail_val']:.3f}}}",
        f"\\newcommand{{\\statPropZeroExpPool}}{{{p['exp_zero_pooled']:.2f}}}",
        f"\\newcommand{{\\statPropZeroSdPool}}{{{p['sd_zero_pooled']:.2f}}}",
        f"\\newcommand{{\\statPropTailPool}}{{{p['pb_tail_pooled']:.3f}}}",
        f"\\newcommand{{\\statPropPoisGap}}{{{_fmt_sci_ceil(p['max_pois_gap'])}}}",
        f"\\newcommand{{\\statPropTruncEp}}{{{_fmt_sci_ceil(p['max_trunc_ep'])}}}",
        f"\\newcommand{{\\statPropTruncUnion}}{{{_fmt_sci_ceil(p['max_trunc_union_b'])}}}",
        f"\\newcommand{{\\statMcMaxDiff}}{{{mc['max_diff_pp']:.2f}}}",
        f"\\newcommand{{\\statMcInTwoS}}{{{mc['nondeg_within_2sigma']}}}",
        f"\\newcommand{{\\statMcNondegTot}}{{{mc['nondeg_total']}}}",
        f"\\newcommand{{\\statSpatialEep}}{{{sp['ep_count_rep']:,}}}",
        f"\\newcommand{{\\statSpatialRtwoBin}}{{{sp['r2_binned']:.4f}}}",
        f"\\newcommand{{\\statSpatialRtwoCell}}{{{sp['r2_cell']:.4f}}}",
        f"\\newcommand{{\\statRepTrainWin}}{{{r8['train_win_pct']:.1f}}}",
        f"\\newcommand{{\\statRepGreedy}}{{{r8['learned_greedy_pct']:.2f}}}",
        f"\\newcommand{{\\statRepLearnedEps}}{{{r8['learned_eps05_pct']:.2f}}}",
        f"\\newcommand{{\\statRepOracleEps}}{{{r8['oracle_eps05_pct']:.2f}}}",
        f"\\newcommand{{\\statRepAgreeN}}{{{r8['agree_states']}}}",
        f"\\newcommand{{\\statRepAgreeTot}}{{{r8['total_transient']}}}",
        f"\\newcommand{{\\statRepAgreeOcc}}{{{r8['agree_occ_pct']:.0f}}}",
        f"\\newcommand{{\\statTwelveMapRatio}}{{{v12['ratio_map2022']:.1f}}}",
        f"\\newcommand{{\\statTwelveValTwoOne}}{{{v12['by_map_pct']['2021']:.1f}}}",
        f"\\newcommand{{\\statTwelveValTwoThree}}{{{v12['by_map_pct']['2023']:.1f}}}",
        f"\\newcommand{{\\statSarsaOnlineZeroFive}}{{{abs(sa['05']['s_minus_q_online_pp']):.2f}}}",
        f"\\newcommand{{\\statSarsaHoleZeroFiveS}}{{{sa['05']['s_hole_fail_pct']:.1f}}}",
        f"\\newcommand{{\\statSarsaHoleZeroFiveQ}}{{{sa['05']['q_hole_fail_pct']:.1f}}}",
        f"\\newcommand{{\\statSarsaLOneZeroFive}}{{{sa['05']['l1_diff']:.2f}}}",
        f"\\newcommand{{\\statSarsaOnlineOneFive}}{{{sa['15']['s_minus_q_online_pp']:.2f}}}",
        f"\\newcommand{{\\statSarsaOnlineThreeZero}}{{{sa['30']['s_minus_q_online_pp']:.2f}}}",
        f"\\newcommand{{\\statSarsaHoleThreeZeroQ}}{{{sa['30']['q_hole_fail_pct']:.1f}}}",
        f"\\newcommand{{\\statSarsaHoleThreeZeroS}}{{{sa['30']['s_hole_fail_pct']:.1f}}}",
        f"\\newcommand{{\\statSarsaLOneThreeZero}}{{{sa['30']['l1_diff']:.2f}}}",
        f"\\newcommand{{\\statDitherMedRatio}}{{{t16['dithering_med_ratio']:.1f}}}",
        f"\\newcommand{{\\statDynaSpeedMain}}{{{t16['dyna02_speedup_main']:.0f}}}",
        f"\\newcommand{{\\statDynaSpeedVal}}{{{t16['dyna02_speedup_val']:.0f}}}",
        f"\\newcommand{{\\statDynaZeroMeanFg}}{{{t16['dyna00_mean_fg_main']/1000.0:.1f}}}",
        f"\\newcommand{{\\statDynaTwoMeanFgM}}{{{t16['dyna02_mean_fg_main']/1000.0:.1f}}}",
        f"\\newcommand{{\\statDynaTwoMeanFgV}}{{{t16['dyna02_mean_fg_val']/1000.0:.1f}}}",
        f"\\newcommand{{\\statRetPctOptTwoM}}{{{t16['ret_pct_oracle']['opt2m_main']:.1f}}}",
        f"\\newcommand{{\\statRetPctOptTwoV}}{{{t16['ret_pct_oracle']['opt2m_val']:.1f}}}",
        f"\\newcommand{{\\statRetPctPerM}}{{{t16['ret_pct_oracle']['per_main']:.1f}}}",
        f"\\newcommand{{\\statRetPctPerV}}{{{t16['ret_pct_oracle']['per_val']:.1f}}}",
        f"\\newcommand{{\\statRetPctDynaM}}{{{t16['ret_pct_oracle']['dyna_main']:.1f}}}",
        f"\\newcommand{{\\statRetPctDynaV}}{{{t16['ret_pct_oracle']['dyna_val']:.1f}}}",
    ]
    out_path.write_text("\n".join(macros) + "\n")


def main():
    root = Path(__file__).resolve().parents[2]
    stats = compute_all_stats(root)
    json_path = root / "results/studies/paper_stats.json"
    json_path.write_text(json.dumps(stats, indent=2) + "\n")
    tex_path = root / "report_latex/tables/paper_stats.tex"
    write_latex_macros(stats, tex_path)
    print(f"Wrote {json_path} and {tex_path}")
    print(f"  PDL max err (main/all): {stats['pdl']['max_err_main']:.2e} / {stats['pdl']['max_err_all']:.2e}")
    print(f"  PDL rel loss (8/12/16): {stats['pdl']['rel_loss_pct']}")
    print(f"  Eps05 succ drop (8/12/16): {stats['pdl']['succ_drop_pp']}")
    print(f"  Prop1 max trunc ep / union: {stats['prop1']['max_trunc_ep']:.2e} / {stats['prop1']['max_trunc_union_b']:.2e}")
    print(f"  Prop1 max Pois gap: {stats['prop1']['max_pois_gap']:.2e}")
    print(f"  Prop1 PB tails (M/V/P): {stats['prop1']['pb_tail_main']:.3f} / {stats['prop1']['pb_tail_val']:.3f} / {stats['prop1']['pb_tail_pooled']:.3f}")


if __name__ == "__main__":
    main()
