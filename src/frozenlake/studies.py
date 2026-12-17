"""Controlled studies on epsilon-greedy exploration, Q-learning vs SARSA, and Robbins-Monro step sizes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "true")

import jax
import jax.numpy as jnp
import numpy as np

from .configuration import load as load_cfg
from .environment import build_model, generate_map
from .evaluation import exact_policy
from .oracle import epsilon_greedy_policy, exact_policy_probs, value_iteration


def _build_8x8_main_inputs(cfg):
    env = cfg["environment"]
    map_seeds = cfg["groups"]["main"]["map_seeds"]
    train_seeds = cfg["groups"]["main"]["training_seeds"]
    models, runs, terms, q_stars = [], [], [], []
    for mseed in map_seeds:
        rows, _ = generate_map(env["size"], mseed, env["hole_fraction"])
        model = build_model(rows, env["intended_probability"])
        term = np.array([c in "HG" for row in rows for c in row], dtype=bool)
        vi = value_iteration(model, term, gamma=cfg["training"]["gamma"])
        for tseed in train_seeds:
            models.append(model)
            terms.append(term)
            q_stars.append(vi["q_star"])
            runs.append(dict(map_seed=mseed, training_seed=tseed, rows=rows))
    arrays = (
        np.stack([m[0] for m in models]),
        np.stack([m[1] for m in models]),
        np.stack([m[2] for m in models]),
        np.stack([m[3] for m in models]),
    )
    return arrays, np.stack(terms), np.stack(q_stars), runs


def _run_jax_study(
    arrays,
    terminal_states,
    runs,
    *,
    interactions: int,
    chunk_steps: int,
    horizon: int,
    gamma: float,
    algo: str = "qlearning",  # "qlearning" or "sarsa"
    init_value: float = 0.0,
    eps_mode: str = "linear",  # "linear", "constant", "exp", "inv_sqrt"
    eps_initial: float = 1.0,
    eps_final: float = 0.05,
    eps_decay_steps: int = 25000,
    alpha_mode: str = "step",  # "step", "constant", "poly"
    alpha_initial: float = 0.7,
    alpha_final: float = 0.1,
    alpha_switch_step: int = 37500,
    alpha_omega: float = 0.8,
):
    device = jax.devices()[0]
    count = len(runs)
    batch = jnp.arange(count, dtype=jnp.int32)
    n_states = terminal_states.shape[1]

    q0 = np.full((count, n_states, 4), init_value, dtype=np.float64)
    q0[terminal_states] = 0.0
    keys = np.stack([np.array(jax.random.PRNGKey(r["map_seed"] * 100000 + r["training_seed"])) for r in runs])

    inputs = tuple(jax.device_put(x, device) for x in arrays)

    def get_eps(step_idx):
        if eps_mode == "constant":
            return jnp.asarray(eps_final, dtype=jnp.float64)
        elif eps_mode == "linear":
            frac = jnp.minimum(1.0, step_idx / float(max(1, eps_decay_steps)))
            return eps_initial + (eps_final - eps_initial) * frac
        elif eps_mode == "exp":
            # Reaches eps_final at eps_decay_steps (or decays smoothly toward eps_final)
            rate = jnp.log(max(1e-6, eps_final) / max(1e-6, eps_initial)) / float(max(1, eps_decay_steps))
            return jnp.maximum(eps_final, eps_initial * jnp.exp(rate * step_idx))
        elif eps_mode == "inv_sqrt":
            return jnp.maximum(eps_final, eps_initial / jnp.sqrt(1.0 + step_idx / 50.0))
        raise ValueError(f"Unknown eps_mode: {eps_mode}")

    def select_action(q_table, state, eps, u_explore, u_rand, u_tie):
        values = q_table[batch, state, :]
        mask = values == jnp.max(values, axis=1, keepdims=True)
        rank = jnp.floor(u_tie * jnp.sum(mask, axis=1)).astype(jnp.int32) + 1
        greedy = jnp.argmax(mask & (jnp.cumsum(mask, axis=1) == rank[:, None]), axis=1).astype(jnp.int32)
        return jnp.where(u_explore < eps, jnp.floor(4.0 * u_rand).astype(jnp.int32), greedy).astype(jnp.int32)

    def kernel(carry, probability, next_state, reward, terminal):
        def step(c, _):
            split = jax.vmap(lambda key: jax.random.split(key, 2))(c["keys"])
            keys_new = split[:, 0, :]
            u = jax.vmap(lambda key: jax.random.uniform(key, (7,), dtype=jnp.float64))(split[:, 1, :])

            eps = get_eps(c["step"])
            state = c["position"]
            if algo == "qlearning":
                action = select_action(c["q"], state, eps, u[:, 0], u[:, 1], u[:, 2])
            else:
                action = c["action"]

            probs = probability[batch, state, action, :]
            outcome = jnp.minimum(2, jnp.sum(u[:, 3, None] >= jnp.cumsum(probs, axis=1), axis=1)).astype(jnp.int32)
            nxt = next_state[batch, state, action, outcome]
            r = reward[batch, state, action, outcome]
            terminated = terminal[batch, state, action, outcome]

            old = c["q"][batch, state, action]
            visit_count = c["visits"][batch, state, action]
            if alpha_mode == "step":
                alpha = jnp.where(c["step"] >= alpha_switch_step, alpha_final, alpha_initial)
            elif alpha_mode == "constant":
                alpha = jnp.asarray(alpha_initial, dtype=jnp.float64)
            elif alpha_mode == "poly":
                alpha = jnp.power(1.0 + visit_count.astype(jnp.float64), -alpha_omega)
            else:
                raise ValueError(f"Unknown alpha_mode: {alpha_mode}")

            eps_next = get_eps(c["step"] + 1)
            next_action = select_action(c["q"], nxt, eps_next, u[:, 4], u[:, 5], u[:, 6])

            if algo == "qlearning":
                continuation = jnp.max(c["q"][batch, nxt, :], axis=1)
            else:
                continuation = c["q"][batch, nxt, next_action]

            target = jnp.where(terminated, r, r + gamma * continuation)
            q_new = c["q"].at[batch, state, action].set(old + alpha * (target - old))
            visits_new = c["visits"].at[batch, state, action].add(1)

            length = c["length"] + 1
            ended = terminated | (length >= horizon)
            new_pos = jnp.where(ended, 0, nxt)

            # For SARSA, if episode ended, select fresh action at state 0 using updated Q
            reset_action = select_action(q_new, jnp.zeros(count, dtype=jnp.int32), eps_next, u[:, 4], u[:, 5], u[:, 6])
            carry_action = jnp.where(ended, reset_action, next_action)

            new_c = dict(
                q=q_new,
                visits=visits_new,
                position=new_pos,
                action=carry_action,
                length=jnp.where(ended, 0, length),
                episodes=c["episodes"] + ended.astype(jnp.int32),
                goals=c["goals"] + (ended & (r > 0)).astype(jnp.int32),
                keys=keys_new,
                step=c["step"] + 1,
            )
            return new_c, None

        return jax.lax.scan(step, carry, xs=None, length=chunk_steps)

    # Initial action for SARSA (uniform random at step 0)
    init_keys = jax.device_put(keys, device)
    split0 = jax.vmap(lambda key: jax.random.split(key, 2))(init_keys)
    u0 = jax.vmap(lambda key: jax.random.uniform(key, (3,), dtype=jnp.float64))(split0[:, 1, :])
    q0_dev = jax.device_put(q0, device)
    init_action = select_action(
        q0_dev,
        jnp.zeros(count, dtype=jnp.int32),
        get_eps(jnp.array(0, dtype=jnp.int32)),
        u0[:, 0],
        u0[:, 1],
        u0[:, 2],
    )

    carry = jax.device_put(
        dict(
            q=q0,
            visits=np.zeros_like(q0, dtype=np.int32),
            position=np.zeros(count, dtype=np.int32),
            action=np.asarray(init_action, dtype=np.int32),
            length=np.zeros(count, dtype=np.int32),
            episodes=np.zeros(count, dtype=np.int32),
            goals=np.zeros(count, dtype=np.int32),
            keys=np.asarray(split0[:, 0, :]) if algo == "sarsa" else keys,
            step=np.array(0, dtype=np.int32),
        ),
        device,
    )

    compiled = jax.jit(kernel).lower(carry, *inputs).compile()
    q_snaps = [np.asarray(carry["q"])]
    v_snaps = [np.asarray(carry["visits"])]
    steps = [0]
    for end in range(chunk_steps, interactions + 1, chunk_steps):
        carry, _ = compiled(carry, *inputs)
        q_snaps.append(np.asarray(carry["q"]))
        v_snaps.append(np.asarray(carry["visits"]))
        steps.append(end)

    return dict(
        steps=steps,
        q=np.stack(q_snaps),
        visits=np.stack(v_snaps),
        episodes=np.asarray(carry["episodes"]).tolist(),
        goals=np.asarray(carry["goals"]).tolist(),
    )


def _evaluate_run_trace(trace, arrays, terminal_states, q_stars, runs, horizon, gamma, eps_eval_fn):
    """Evaluate greedy success, online eps-greedy success, discounted return, and Bellman error."""
    models = [tuple(arr[i] for arr in arrays) for i in range(len(runs))]
    steps = trace["steps"]
    n_steps = len(steps)
    n_runs = len(runs)

    greedy_succ = np.zeros((n_steps, n_runs))
    greedy_ret = np.zeros((n_steps, n_runs))
    online_succ = np.zeros((n_steps, n_runs))
    online_ret = np.zeros((n_steps, n_runs))
    q_linf = np.zeros((n_steps, n_runs))
    q_mae = np.zeros((n_steps, n_runs))
    visited_frac = np.zeros((n_steps, n_runs))

    for j, step in enumerate(steps):
        eps_t = eps_eval_fn(step)
        for i in range(n_runs):
            q = trace["q"][j, i]
            nonterm = ~terminal_states[i]
            eg = exact_policy(q, models[i], horizon, gamma)
            eo = exact_policy_probs(epsilon_greedy_policy(q, eps_t), models[i], horizon, gamma)
            greedy_succ[j, i] = eg["success_probability"]
            greedy_ret[j, i] = eg["discounted_return"]
            online_succ[j, i] = eo["success_probability"]
            online_ret[j, i] = eo["discounted_return"]
            q_linf[j, i] = float(np.max(np.abs(q[nonterm] - q_stars[i, nonterm])))
            q_mae[j, i] = float(np.mean(np.abs(q[nonterm] - q_stars[i, nonterm])))
            visited_frac[j, i] = float((trace["visits"][j, i, nonterm] > 0).mean())

    return dict(
        steps=steps,
        mean_greedy_success=greedy_succ.mean(axis=1).tolist(),
        min_greedy_success=greedy_succ.min(axis=1).tolist(),
        max_greedy_success=greedy_succ.max(axis=1).tolist(),
        mean_greedy_return=greedy_ret.mean(axis=1).tolist(),
        mean_online_success=online_succ.mean(axis=1).tolist(),
        mean_online_return=online_ret.mean(axis=1).tolist(),
        mean_q_linf=q_linf.mean(axis=1).tolist(),
        mean_q_mae=q_mae.mean(axis=1).tolist(),
        mean_visited_frac=visited_frac.mean(axis=1).tolist(),
        final_per_run_greedy_success=greedy_succ[-1].tolist(),
        final_per_run_online_success=online_succ[-1].tolist(),
        final_per_run_greedy_return=greedy_ret[-1].tolist(),
        final_per_run_online_return=online_ret[-1].tolist(),
        final_per_run_q_linf=q_linf[-1].tolist(),
        final_per_run_q_mae=q_mae[-1].tolist(),
        total_training_goals=int(sum(trace["goals"])),
        per_run_goals=trace["goals"],
        per_run_episodes=trace["episodes"],
    )


def compute_hole_metrics(q_tables: np.ndarray, arrays, runs: list[dict], horizon: int, gamma: float, eps: float) -> dict:
    """Compute exact finite-horizon online hole failure rate, mean L1 hole clearance, and hole-adjacent step fraction."""
    models = [tuple(arr[i] for arr in arrays) for i in range(len(runs))]
    succs, fails, lens, l1s, adjs = [], [], [], [], []
    for i, run in enumerate(runs):
        rows = run["rows"]
        n = len(rows)
        holes = [(r, c) for r in range(n) for c in range(n) if rows[r][c] == "H"]
        dist = np.array(
            [min(abs(r - hr) + abs(c - hc) for hr, hc in holes) for r in range(n) for c in range(n)],
            dtype=np.float64,
        )
        adj = (dist == 1).astype(np.float64)
        pol = epsilon_greedy_policy(q_tables[i], eps)
        ev = exact_policy_probs(pol, models[i], horizon, gamma)
        p, ns, _, done = models[i]
        weights = p * pol[:, :, None]
        cont = (weights * (~done)).reshape(len(p), -1)
        edges = ns.ravel()
        mass = np.zeros(len(p), dtype=np.float64)
        mass[0] = 1.0
        occ = np.zeros(len(p), dtype=np.float64)
        for _ in range(horizon):
            occ += mass
            mass = np.bincount(edges, weights=(mass[:, None] * cont).ravel(), minlength=len(p))
        total_occ = float(occ.sum())
        succs.append(float(ev["success_probability"]))
        fails.append(float(ev["failure_probability"]))
        lens.append(float(ev["mean_episode_length"]))
        l1s.append(float((occ @ dist) / total_occ))
        adjs.append(float((occ @ adj) / total_occ))
    return dict(
        online_succ=float(np.mean(succs)),
        online_hole_fail=float(np.mean(fails)),
        online_len=float(np.mean(lens)),
        mean_l1_to_hole=float(np.mean(l1s)),
        hole_adjacent_step_frac=float(np.mean(adjs)),
        per_run_online_succ=succs,
        per_run_hole_fail=fails,
        per_run_l1_to_hole=l1s,
    )


def run_all_8x8_studies(output_path: Path):
    root = Path(__file__).resolve().parents[2]
    cfg = load_cfg(root / "config" / "baseline_8.json")
    arrays, terms, q_stars, runs = _build_8x8_main_inputs(cfg)
    horizon = cfg["environment"]["horizon"]
    gamma = cfg["training"]["gamma"]
    interactions = cfg["training"]["interactions"]
    chunk_steps = 5000  # 21 clean checkpoints from 0 to 100k

    results = dict(meta=dict(size=8, horizon=horizon, gamma=gamma, interactions=interactions, n_runs=len(runs)), studies={})
    t0 = time.perf_counter()

    # Study A: Epsilon floor ablation + pure greedy (Q0=0 vs Q0=1)
    eps_configs = [
        ("eps_const_0.00_q0", dict(init_value=0.0, eps_mode="constant", eps_initial=0.0, eps_final=0.0)),
        ("eps_const_0.00_q1_opt", dict(init_value=1.0, eps_mode="constant", eps_initial=0.0, eps_final=0.0)),
        ("eps_lin_to_0.00", dict(init_value=0.0, eps_mode="linear", eps_initial=1.0, eps_final=0.0, eps_decay_steps=25000)),
        ("eps_lin_to_0.01", dict(init_value=0.0, eps_mode="linear", eps_initial=1.0, eps_final=0.01, eps_decay_steps=25000)),
        ("eps_lin_to_0.05_base", dict(init_value=0.0, eps_mode="linear", eps_initial=1.0, eps_final=0.05, eps_decay_steps=25000)),
        ("eps_lin_to_0.15", dict(init_value=0.0, eps_mode="linear", eps_initial=1.0, eps_final=0.15, eps_decay_steps=25000)),
        ("eps_lin_to_0.30", dict(init_value=0.0, eps_mode="linear", eps_initial=1.0, eps_final=0.30, eps_decay_steps=25000)),
        ("eps_lin_to_0.50", dict(init_value=0.0, eps_mode="linear", eps_initial=1.0, eps_final=0.50, eps_decay_steps=25000)),
        ("eps_const_1.00_rand", dict(init_value=0.0, eps_mode="constant", eps_initial=1.0, eps_final=1.0)),
    ]
    results["studies"]["epsilon_floor"] = {}
    for name, kw in eps_configs:
        trace = _run_jax_study(arrays, terms, runs, interactions=interactions, chunk_steps=chunk_steps, horizon=horizon, gamma=gamma, **kw)
        em = kw["eps_mode"]
        ei, ef, ed = kw["eps_initial"], kw["eps_final"], kw.get("eps_decay_steps", 25000)
        eps_fn = (lambda s, ef=ef: ef) if em == "constant" else (lambda s, ei=ei, ef=ef, ed=ed: ei + (ef - ei) * min(1.0, s / ed))
        ev = _evaluate_run_trace(trace, arrays, terms, q_stars, runs, horizon, gamma, eps_fn)
        results["studies"]["epsilon_floor"][name] = ev
        print(f"[eps_floor] {name:22s}: greedy={100*ev['mean_greedy_success'][-1]:6.2f}%, online={100*ev['mean_online_success'][-1]:6.2f}%, V={ev['mean_greedy_return'][-1]:.4f}, ||Q-Q*||={ev['mean_q_linf'][-1]:.4f}, goals={ev['total_training_goals']}", flush=True)

    # Study B: Decay schedule shape & speed
    sched_configs = [
        ("lin_fast_5k", dict(eps_mode="linear", eps_initial=1.0, eps_final=0.05, eps_decay_steps=5000)),
        ("lin_base_25k", dict(eps_mode="linear", eps_initial=1.0, eps_final=0.05, eps_decay_steps=25000)),
        ("lin_slow_75k", dict(eps_mode="linear", eps_initial=1.0, eps_final=0.05, eps_decay_steps=75000)),
        ("exp_25k", dict(eps_mode="exp", eps_initial=1.0, eps_final=0.05, eps_decay_steps=25000)),
        ("inv_sqrt", dict(eps_mode="inv_sqrt", eps_initial=1.0, eps_final=0.05, eps_decay_steps=25000)),
    ]
    results["studies"]["epsilon_schedule"] = {}
    for name, kw in sched_configs:
        trace = _run_jax_study(arrays, terms, runs, interactions=interactions, chunk_steps=chunk_steps, horizon=horizon, gamma=gamma, **kw)
        ev = _evaluate_run_trace(trace, arrays, terms, q_stars, runs, horizon, gamma, lambda s: 0.05)
        results["studies"]["epsilon_schedule"][name] = ev
        print(f"[eps_sched] {name:22s}: greedy={100*ev['mean_greedy_success'][-1]:6.2f}%, V={ev['mean_greedy_return'][-1]:.4f}, ||Q-Q*||={ev['mean_q_linf'][-1]:.4f}", flush=True)

    # Study C: Off-policy Q-learning vs On-policy SARSA across epsilon_final
    results["studies"]["q_vs_sarsa"] = {}
    hole_metrics = {}
    for eps_f in [0.05, 0.15, 0.30]:
        for algo in ["qlearning", "sarsa"]:
            name = f"{algo}_eps{int(round(eps_f*100)):02d}"
            trace = _run_jax_study(
                arrays, terms, runs, interactions=interactions, chunk_steps=chunk_steps, horizon=horizon, gamma=gamma,
                algo=algo, eps_mode="linear", eps_initial=1.0, eps_final=eps_f, eps_decay_steps=25000
            )
            ev = _evaluate_run_trace(trace, arrays, terms, q_stars, runs, horizon, gamma, lambda s, ef=eps_f: ef)
            results["studies"]["q_vs_sarsa"][name] = ev
            hole_metrics[name] = compute_hole_metrics(trace["q"][-1], arrays, runs, horizon, gamma, eps_f)
            print(f"[q_vs_sarsa] {name:21s}: greedy={100*ev['mean_greedy_success'][-1]:6.2f}%, online(eps={eps_f:.2f})={100*ev['mean_online_success'][-1]:6.2f}%, V_greedy={ev['mean_greedy_return'][-1]:.4f}, V_online={ev['mean_online_return'][-1]:.4f}", flush=True)

    # Study D: Robbins-Monro Learning Rate Schedules
    alpha_configs = [
        ("const_0.05", dict(alpha_mode="constant", alpha_initial=0.05)),
        ("const_0.10", dict(alpha_mode="constant", alpha_initial=0.10)),
        ("const_0.30", dict(alpha_mode="constant", alpha_initial=0.30)),
        ("const_0.70", dict(alpha_mode="constant", alpha_initial=0.70)),
        ("step_0.7_to_0.1_base", dict(alpha_mode="step", alpha_initial=0.7, alpha_final=0.1, alpha_switch_step=37500)),
        ("poly_omega_0.6", dict(alpha_mode="poly", alpha_omega=0.6)),
        ("poly_omega_0.8", dict(alpha_mode="poly", alpha_omega=0.8)),
        ("poly_omega_1.0", dict(alpha_mode="poly", alpha_omega=1.0)),
    ]
    results["studies"]["alpha_robbins_monro"] = {}
    for name, kw in alpha_configs:
        trace = _run_jax_study(arrays, terms, runs, interactions=interactions, chunk_steps=chunk_steps, horizon=horizon, gamma=gamma, **kw)
        ev = _evaluate_run_trace(trace, arrays, terms, q_stars, runs, horizon, gamma, lambda s: 0.05)
        results["studies"]["alpha_robbins_monro"][name] = ev
        print(f"[alpha_rm]  {name:22s}: greedy={100*ev['mean_greedy_success'][-1]:6.2f}%, V={ev['mean_greedy_return'][-1]:.4f}, ||Q-Q*||={ev['mean_q_linf'][-1]:.4f}, MAE={ev['mean_q_mae'][-1]:.4f}", flush=True)

    results["meta"]["elapsed_seconds"] = time.perf_counter() - t0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    (output_path.parent / "sarsa_hole_metrics.json").write_text(json.dumps(hole_metrics, indent=2) + "\n")
    print(f"Saved 8x8 studies to {output_path} in {results['meta']['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_all_8x8_studies(root / "results" / "studies" / "studies_8x8.json")
