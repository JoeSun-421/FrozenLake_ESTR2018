"""Exact Bellman optimality (Value Iteration) and absorbing Markov chain analysis."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .evaluation import exact_policy, greedy_policy


def tolerance_greedy_policy(q: np.ndarray, atol: float = 1e-9) -> np.ndarray:
    """Uniform greedy policy over near-optimal actions {a : Q(s, a) >= max_a Q(s, a) - atol}."""
    q_arr = np.asarray(q, dtype=np.float64)
    best = q_arr.max(axis=1, keepdims=True)
    mask = q_arr >= (best - atol)
    return mask / mask.sum(axis=1, keepdims=True)


def epsilon_greedy_policy(q: np.ndarray, epsilon: float, atol: float = 0.0) -> np.ndarray:
    """Exact action-selection probabilities under epsilon-greedy with uniform tie-breaking.

    When atol == 0.0 (default), matches learner.py exact float equality among argmax_a Q(s, a).
    When atol > 0.0 (used for Value Iteration oracles), treats actions within atol of V*(s) as tied.
    """
    greedy = tolerance_greedy_policy(q, atol=atol) if atol > 0.0 else greedy_policy(q)
    n_actions = q.shape[1]
    return (1.0 - epsilon) * greedy + (epsilon / n_actions)


def exact_policy_probs(policy: np.ndarray, model, horizon: int, gamma: float) -> dict:
    """Propagate exact state probability mass for an arbitrary stationary policy pi(a|s)."""
    p, ns, reward, terminal = model
    weights = p * policy[:, :, None]
    goal_rate = (weights * reward).sum(axis=(1, 2))
    failure_rate = (weights * terminal * (reward == 0)).sum(axis=(1, 2))
    continuation = (weights * (~terminal)).reshape(len(p), -1)
    edges = ns.ravel()
    mass = np.zeros(len(p), dtype=np.float64)
    mass[0] = 1.0
    success = failure = discounted = length = success_length = 0.0
    for step in range(horizon):
        goal = float(mass @ goal_rate)
        success += goal
        failure += float(mass @ failure_rate)
        discounted += (gamma ** step) * goal
        success_length += (step + 1) * goal
        length += float(mass.sum())
        mass = np.bincount(edges, weights=(mass[:, None] * continuation).ravel(), minlength=len(p))
    return dict(
        success_probability=success,
        failure_probability=failure,
        truncation_probability=float(mass.sum()),
        discounted_return=discounted,
        mean_episode_length=length,
        successful_episode_length=success_length / success if success > 0 else None,
    )


def value_iteration(model, terminal_states: np.ndarray, gamma: float, tol: float = 1e-14, max_iter: int = 200000):
    """Solve exact Bellman optimality equations in float64."""
    p, ns, reward, done = model
    n_states = len(p)
    terminal_mask = np.asarray(terminal_states, dtype=bool)
    q = np.zeros((n_states, 4), dtype=np.float64)
    v = np.zeros(n_states, dtype=np.float64)
    iters = 0
    for it in range(1, max_iter + 1):
        v_next = v[ns]
        q_new = (p * (reward + gamma * (~done) * v_next)).sum(axis=2)
        q_new[terminal_mask] = 0.0
        v_new = q_new.max(axis=1)
        diff = float(np.max(np.abs(v_new - v)))
        q, v = q_new, v_new
        iters = it
        if diff < tol:
            break
    return dict(q_star=q, v_star=v, iterations=iters, residual=diff)


def absorbing_markov_analysis(policy: np.ndarray, model, terminal_states: np.ndarray) -> dict:
    """Exact absorbing Markov chain analysis via the fundamental matrix N = (I - Q_T)^{-1}."""
    p, ns, reward, done = model
    n_states = len(p)
    terminal_mask = np.asarray(terminal_states, dtype=bool)
    transient = np.flatnonzero(~terminal_mask)
    idx_map = {int(s): i for i, s in enumerate(transient)}
    m = len(transient)

    Q_mat = np.zeros((m, m), dtype=np.float64)
    r_goal = np.zeros(m, dtype=np.float64)
    r_hole = np.zeros(m, dtype=np.float64)

    for i, s in enumerate(transient):
        for a in range(4):
            pa = float(policy[s, a])
            if pa == 0.0:
                continue
            for k in range(3):
                prob = pa * float(p[s, a, k])
                if prob == 0.0:
                    continue
                nxt = int(ns[s, a, k])
                if done[s, a, k]:
                    if reward[s, a, k] > 0:
                        r_goal[i] += prob
                    else:
                        r_hole[i] += prob
                else:
                    Q_mat[i, idx_map[nxt]] += prob

    I_minus_Q = np.eye(m, dtype=np.float64) - Q_mat
    # Check invertibility / spectral radius via condition number and linear solve
    eigs = np.linalg.eigvals(Q_mat)
    spectral_radius = float(np.max(np.abs(eigs))) if m > 0 else 0.0
    if spectral_radius >= 1.0 - 1e-12:
        # Policy contains a closed recurrent class of transient states (never absorbs)
        return dict(
            absorbing=False,
            spectral_radius=spectral_radius,
            goal_absorption_prob=None,
            hole_absorption_prob=None,
            expected_steps_to_absorption=None,
            expected_episodes_per_goal=None,
            expected_steps_per_goal=None,
            expected_visits_from_start=None,
        )

    N_start = np.linalg.solve(I_minus_Q.T, np.eye(m, dtype=np.float64)[idx_map[0]])
    h_goal = np.linalg.solve(I_minus_Q, r_goal)
    h_hole = np.linalg.solve(I_minus_Q, r_hole)
    exp_steps = np.linalg.solve(I_minus_Q, np.ones(m, dtype=np.float64))

    s0_idx = idx_map[0]
    p_goal = float(h_goal[s0_idx])
    p_hole = float(h_hole[s0_idx])
    e_steps = float(exp_steps[s0_idx])

    visits_full = np.zeros(n_states, dtype=np.float64)
    visits_full[transient] = N_start

    return dict(
        absorbing=True,
        spectral_radius=spectral_radius,
        goal_absorption_prob=p_goal,
        hole_absorption_prob=p_hole,
        expected_steps_to_absorption=e_steps,
        expected_episodes_per_goal=(1.0 / p_goal) if p_goal > 0 else None,
        expected_steps_per_goal=(e_steps / p_goal) if p_goal > 0 else None,
        expected_visits_from_start=visits_full.tolist(),
    )


def analyze_baseline_directory(result_dir: Path) -> dict:
    """Compute exact Bellman oracles, absorbing Markov metrics, and optimality gaps for an experiment."""
    result_dir = Path(result_dir)
    cfg = json.loads((result_dir / "config.json").read_text())
    runs = json.loads((result_dir / "runs.json").read_text())
    inputs = np.load(result_dir / "inputs.npz")
    snapshots = np.load(result_dir / "snapshots.npz")
    horizon = cfg["environment"]["horizon"]
    gamma = cfg["training"]["gamma"]

    unique_maps = {}
    map_oracles = {}

    for i, run in enumerate(runs):
        key = (run["group"], run["map_seed"])
        if key in unique_maps:
            continue
        unique_maps[key] = i
        model = tuple(inputs[k][i] for k in ["probability", "next_state", "reward", "terminal"])
        term = inputs["terminal_states"][i]

        vi_disc = value_iteration(model, term, gamma=gamma)
        vi_undisc = value_iteration(model, term, gamma=1.0, tol=1e-13, max_iter=500000)

        pi_star_disc = tolerance_greedy_policy(vi_disc["q_star"], atol=1e-9)
        pi_star_undisc = tolerance_greedy_policy(vi_undisc["q_star"], atol=1e-9)
        pi_rand = np.full((len(term), 4), 0.25, dtype=np.float64)

        eval_star_disc = exact_policy_probs(pi_star_disc, model, horizon, gamma)
        eval_star_undisc = exact_policy_probs(pi_star_undisc, model, horizon, gamma)
        eval_rand = exact_policy_probs(pi_rand, model, horizon, gamma)

        # Also evaluate optimal policy under epsilon-greedy noise at epsilon = 0.05 (1e-9 tie tolerance)
        eval_star_eps05 = exact_policy_probs(
            epsilon_greedy_policy(vi_disc["q_star"], 0.05, atol=1e-9), model, horizon, gamma
        )

        mc_rand = absorbing_markov_analysis(pi_rand, model, term)
        mc_star = absorbing_markov_analysis(pi_star_disc, model, term)

        map_oracles[f'{run["group"]}_map_{run["map_seed"]}'] = dict(
            group=run["group"],
            map_seed=run["map_seed"],
            shortest_path=run["shortest_path"],
            vi_gamma_iterations=vi_disc["iterations"],
            vi_gamma_v0=float(vi_disc["v_star"][0]),
            vi_undisc_v0=float(vi_undisc["v_star"][0]),
            optimal_discounted_eval=eval_star_disc,
            optimal_undiscounted_eval=eval_star_undisc,
            optimal_with_eps05_eval=eval_star_eps05,
            random_eval=eval_rand,
            markov_random=mc_rand,
            markov_optimal=mc_star,
            _q_star=vi_disc["q_star"],  # internal, stripped before json save
            _v_star=vi_disc["v_star"],
        )

    # Compute per-run final optimality gaps and checkpoint error trajectories
    run_gaps = []
    steps = snapshots["steps"].tolist()
    for i, run in enumerate(runs):
        mkey = f'{run["group"]}_map_{run["map_seed"]}'
        q_star = map_oracles[mkey]["_q_star"]
        term = inputs["terminal_states"][i]
        nonterm = ~term
        model = tuple(inputs[k][i] for k in ["probability", "next_state", "reward", "terminal"])

        q_final = snapshots["q"][-1, i]
        eval_final = exact_policy(q_final, model, horizon, gamma)
        eval_final_eps05 = exact_policy_probs(epsilon_greedy_policy(q_final, 0.05), model, horizon, gamma)
        star_succ = map_oracles[mkey]["optimal_discounted_eval"]["success_probability"]
        star_ret = map_oracles[mkey]["optimal_discounted_eval"]["discounted_return"]

        q_linf_curve = [float(np.max(np.abs(snapshots["q"][j, i, nonterm] - q_star[nonterm]))) for j in range(len(steps))]
        q_mae_curve = [float(np.mean(np.abs(snapshots["q"][j, i, nonterm] - q_star[nonterm]))) for j in range(len(steps))]

        run_gaps.append(dict(
            index=i,
            group=run["group"],
            map_seed=run["map_seed"],
            training_seed=run["training_seed"],
            final_success=eval_final["success_probability"],
            final_success_eps05=eval_final_eps05["success_probability"],
            optimal_success=star_succ,
            success_ratio=(eval_final["success_probability"] / star_succ) if star_succ > 0 else 0.0,
            final_return=eval_final["discounted_return"],
            optimal_return=star_ret,
            return_gap=star_ret - eval_final["discounted_return"],
            final_q_linf=q_linf_curve[-1],
            final_q_mae=q_mae_curve[-1],
            q_linf_curve=q_linf_curve,
            q_mae_curve=q_mae_curve,
        ))

    # Strip numpy arrays for JSON serialization
    clean_maps = {}
    for k, v in map_oracles.items():
        clean_maps[k] = {fk: fv for fk, fv in v.items() if not fk.startswith("_")}

    # Summarize by group
    group_summary = {}
    for g in ["main", "validation"]:
        gmaps = [v for v in clean_maps.values() if v["group"] == g]
        gruns = [r for r in run_gaps if r["group"] == g]
        if not gmaps:
            continue
        group_summary[g] = dict(
            optimal_disc_mean_success=float(np.mean([m["optimal_discounted_eval"]["success_probability"] for m in gmaps])),
            optimal_undisc_mean_success=float(np.mean([m["optimal_undiscounted_eval"]["success_probability"] for m in gmaps])),
            optimal_eps05_mean_success=float(np.mean([m["optimal_with_eps05_eval"]["success_probability"] for m in gmaps])),
            optimal_disc_mean_return=float(np.mean([m["optimal_discounted_eval"]["discounted_return"] for m in gmaps])),
            learned_mean_success=float(np.mean([r["final_success"] for r in gruns])),
            learned_eps05_mean_success=float(np.mean([r["final_success_eps05"] for r in gruns])),
            learned_mean_return=float(np.mean([r["final_return"] for r in gruns])),
            mean_success_ratio=float(np.mean([r["success_ratio"] for r in gruns])),
            mean_q_linf=float(np.mean([r["final_q_linf"] for r in gruns])),
            mean_q_mae=float(np.mean([r["final_q_mae"] for r in gruns])),
            random_inf_goal_prob=float(np.mean([m["markov_random"]["goal_absorption_prob"] for m in gmaps])),
            random_expected_steps_to_abs=float(np.mean([m["markov_random"]["expected_steps_to_absorption"] for m in gmaps])),
            random_expected_episodes_per_goal=float(np.mean([m["markov_random"]["expected_episodes_per_goal"] for m in gmaps])),
            random_expected_steps_per_goal=float(np.mean([m["markov_random"]["expected_steps_per_goal"] for m in gmaps])),
        )

    return dict(
        experiment=cfg["name"],
        size=cfg["environment"]["size"],
        horizon=horizon,
        gamma=gamma,
        steps=steps,
        group_summary=group_summary,
        maps=clean_maps,
        runs=run_gaps,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "results" / "oracle"
    out_dir.mkdir(parents=True, exist_ok=True)
    for size_name in ["8x8", "12x12", "16x16"]:
        res = analyze_baseline_directory(root / "results" / "baseline" / size_name)
        (out_dir / f"oracle_{size_name}.json").write_text(json.dumps(res, indent=2) + "\n")
        gs = res["group_summary"]
        print(f"=== {size_name} ===")
        for g in ["main", "validation"]:
            s = gs[g]
            print(
                f"  [{g}] VI*(gamma=0.99)={100*s['optimal_disc_mean_success']:.2f}% "
                f"(V*={s['optimal_disc_mean_return']:.4f}), "
                f"VI*(gamma=1.0)={100*s['optimal_undisc_mean_success']:.2f}%, "
                f"VI*+eps0.05={100*s['optimal_eps05_mean_success']:.2f}%, "
                f"Q-learn={100*s['learned_mean_success']:.4f}% "
                f"(ratio={100*s['mean_success_ratio']:.2f}%, ||Q-Q*||_inf={s['mean_q_linf']:.4f}), "
                f"Rand p_G={s['random_inf_goal_prob']:.6e}, "
                f"E[eps/goal]={s['random_expected_episodes_per_goal']:.1f}, "
                f"E[steps/goal]={s['random_expected_steps_per_goal']:.1f}"
            )
