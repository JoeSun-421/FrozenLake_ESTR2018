"""Controlled 16x16 exploration & credit-assignment studies on both main and held-out validation maps."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "true")

import numpy as np

from .configuration import load as load_cfg
from .environment import build_model, generate_map
from .evaluation import exact_policy
from .oracle import value_iteration


def _build_16x16_inputs(cfg, groups=("main", "validation")):
    env = cfg["environment"]
    models, runs, terms, q_stars = [], [], [], []
    for g in groups:
        spec = cfg["groups"][g]
        for mseed in spec["map_seeds"]:
            rows, _ = generate_map(env["size"], mseed, env["hole_fraction"])
            model = build_model(rows, env["intended_probability"])
            term = np.array([c in "HG" for row in rows for c in row], dtype=bool)
            vi = value_iteration(model, term, gamma=cfg["training"]["gamma"])
            for tseed in spec["training_seeds"]:
                models.append(model)
                terms.append(term)
                q_stars.append(vi["q_star"])
                runs.append(dict(group=g, map_seed=mseed, training_seed=tseed, rows=rows))
    arrays = (
        np.stack([m[0] for m in models]),
        np.stack([m[1] for m in models]),
        np.stack([m[2] for m in models]),
        np.stack([m[3] for m in models]),
    )
    return arrays, np.stack(terms), np.stack(q_stars), runs


def _run_jax_16x16_variant(
    arrays,
    terminal_states,
    runs,
    *,
    interactions: int,
    chunk_steps: int,
    horizon: int,
    gamma: float,
    init_value: float = 0.0,
    alpha_val: float = 0.1,
    eps_initial: float = 1.0,
    eps_final: float = 0.05,
    eps_decay_steps: int = 400000,
    ucb_c: float = 0.0,
):
    """Vectorized float64 JAX Q-learning supporting optimistic init and MBIE-EB-style count bonus."""
    import jax
    import jax.numpy as jnp

    device = jax.devices("gpu")[0] if jax.devices("gpu") else jax.devices("cpu")[0]
    count = len(runs)
    batch = jnp.arange(count, dtype=jnp.int32)
    n_states = terminal_states.shape[1]

    q0 = np.full((count, n_states, 4), init_value, dtype=np.float64)
    q0[terminal_states] = 0.0
    keys = np.stack([np.array(jax.random.PRNGKey(r["map_seed"] * 100000 + r["training_seed"])) for r in runs])
    inputs = tuple(jax.device_put(x, device) for x in arrays)

    def kernel(carry, probability, next_state, reward, terminal):
        def step(c, _):
            split = jax.vmap(lambda key: jax.random.split(key, 2))(c["keys"])
            keys_new = split[:, 0, :]
            u = jax.vmap(lambda key: jax.random.uniform(key, (4,), dtype=jnp.float64))(split[:, 1, :])

            if eps_decay_steps > 0:
                eps = eps_initial + (eps_final - eps_initial) * jnp.minimum(1.0, c["step"] / float(eps_decay_steps))
            else:
                eps = jnp.asarray(eps_final, dtype=jnp.float64)

            state = c["position"]
            values = c["q"][batch, state, :]
            mask = values == jnp.max(values, axis=1, keepdims=True)
            rank = jnp.floor(u[:, 2] * jnp.sum(mask, axis=1)).astype(jnp.int32) + 1
            greedy = jnp.argmax(mask & (jnp.cumsum(mask, axis=1) == rank[:, None]), axis=1).astype(jnp.int32)
            action = jnp.where(u[:, 0] < eps, jnp.floor(4.0 * u[:, 1]).astype(jnp.int32), greedy).astype(jnp.int32)

            probs = probability[batch, state, action, :]
            outcome = jnp.minimum(2, jnp.sum(u[:, 3, None] >= jnp.cumsum(probs, axis=1), axis=1)).astype(jnp.int32)
            nxt = next_state[batch, state, action, outcome]
            r = reward[batch, state, action, outcome]
            terminated = terminal[batch, state, action, outcome]

            old = c["q"][batch, state, action]
            visits_new = c["visits"].at[batch, state, action].add(1)
            n_sa = visits_new[batch, state, action].astype(jnp.float64)

            if ucb_c > 0.0:
                bonus = ucb_c / jnp.sqrt(n_sa)
                continuation = jnp.minimum(1.0, jnp.max(c["q"][batch, nxt, :], axis=1))
                raw_target = jnp.where(terminated, r, r + bonus + gamma * continuation)
                target = jnp.minimum(1.0, raw_target)
            else:
                continuation = jnp.max(c["q"][batch, nxt, :], axis=1)
                target = jnp.where(terminated, r, r + gamma * continuation)

            q_new = c["q"].at[batch, state, action].set(old + alpha_val * (target - old))
            length = c["length"] + 1
            ended = terminated | (length >= horizon)
            new_c = dict(
                q=q_new,
                visits=visits_new,
                position=jnp.where(ended, 0, nxt),
                length=jnp.where(ended, 0, length),
                episodes=c["episodes"] + ended.astype(jnp.int32),
                goals=c["goals"] + (ended & (r > 0)).astype(jnp.int32),
                first_goal_step=jnp.where((c["first_goal_step"] < 0) & (r > 0), c["step"] + 1, c["first_goal_step"]),
                keys=keys_new,
                step=c["step"] + 1,
            )
            return new_c, None

        return jax.lax.scan(step, carry, xs=None, length=chunk_steps)

    carry = jax.device_put(
        dict(
            q=q0,
            visits=np.zeros_like(q0, dtype=np.int32),
            position=np.zeros(count, dtype=np.int32),
            length=np.zeros(count, dtype=np.int32),
            episodes=np.zeros(count, dtype=np.int32),
            goals=np.zeros(count, dtype=np.int32),
            first_goal_step=np.full(count, -1, dtype=np.int32),
            keys=keys,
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
        first_goal_step=np.asarray(carry["first_goal_step"]).tolist(),
    )


def _single_prioritized_sweeping_worker(args):
    """Single learner running either Optimistic Prioritized Experience Replay or Empirical-Model Prioritized Sweeping."""
    (
        idx, p_arr, ns_arr, r_arr, d_arr, term_mask,
        map_seed, train_seed, interactions, chunk_steps, horizon, gamma,
        init_value, eps_final, k_backups, theta, mode
    ) = args
    rng = np.random.default_rng(map_seed * 100000 + train_seed)
    n_states = len(term_mask)
    q = np.full((n_states, 4), init_value, dtype=np.float64)
    q[term_mask] = 0.0
    visits = np.zeros((n_states, 4), dtype=np.int32)

    trans_counts = [[{} for _ in range(4)] for _ in range(n_states)]
    predecessors = [set() for _ in range(n_states)]
    pq = []
    in_pq = {}

    # Circular replay buffer for model-free PER (50k capacity, priority = (|td| + 1e-4)^0.7)
    buf_cap = 50000
    buf_s = np.zeros(buf_cap, dtype=np.int32)
    buf_a = np.zeros(buf_cap, dtype=np.int32)
    buf_r = np.zeros(buf_cap, dtype=np.float64)
    buf_ns = np.zeros(buf_cap, dtype=np.int32)
    buf_d = np.zeros(buf_cap, dtype=bool)
    buf_pri = np.zeros(buf_cap, dtype=np.float64)
    buf_len = 0
    buf_ptr = 0
    alpha_per = 0.1

    def push_pq(s_p, a_p, pri):
        if pri > theta:
            prev = in_pq.get((s_p, a_p), 0.0)
            if pri > prev:
                in_pq[(s_p, a_p)] = pri
                heapq.heappush(pq, (-pri, s_p, a_p))

    def model_target(s_m, a_m):
        total = visits[s_m, a_m]
        if total == 0:
            return init_value
        val = 0.0
        for (nxt_m, done_m, rew_m), cnt in trans_counts[s_m][a_m].items():
            if done_m:
                val += cnt * rew_m
            else:
                val += cnt * (rew_m + gamma * q[nxt_m].max())
        return val / total

    q_snaps = [q.copy()]
    v_snaps = [visits.copy()]
    steps = [0]

    state = 0
    ep_len = 0
    episodes = 0
    goals = 0
    first_goal = -1

    for t in range(1, interactions + 1):
        if rng.random() < eps_final:
            action = int(rng.integers(0, 4))
        else:
            row = q[state]
            mx = row.max()
            choices = np.flatnonzero(row == mx)
            action = int(choices[0]) if len(choices) == 1 else int(choices[rng.integers(0, len(choices))])

        u = rng.random()
        probs = p_arr[state, action]
        if u < probs[0]:
            k = 0
        elif u < probs[0] + probs[1]:
            k = 1
        else:
            k = 2
        nxt = int(ns_arr[state, action, k])
        rew = float(r_arr[state, action, k])
        done = bool(d_arr[state, action, k])

        visits[state, action] += 1
        if rew > 0 and first_goal < 0:
            first_goal = t

        if mode == "dyna_ps":
            key = (nxt, done, rew)
            tc = trans_counts[state][action]
            tc[key] = tc.get(key, 0) + 1
            if not done:
                predecessors[nxt].add((state, action))
            old_v = q[state].max()
            new_q = model_target(state, action)
            td = abs(new_q - q[state, action])
            q[state, action] = new_q
            if td > theta:
                push_pq(state, action, td)
            if abs(q[state].max() - old_v) > theta:
                for ps, pa in predecessors[state]:
                    push_pq(ps, pa, abs(model_target(ps, pa) - q[ps, pa]))

            backups = 0
            while pq and backups < k_backups:
                neg_p, ps, pa = heapq.heappop(pq)
                if in_pq.get((ps, pa), 0.0) != -neg_p:
                    continue
                del in_pq[(ps, pa)]
                old_sv = q[ps].max()
                q[ps, pa] = model_target(ps, pa)
                backups += 1
                if abs(q[ps].max() - old_sv) > theta:
                    for pps, ppa in predecessors[ps]:
                        push_pq(pps, ppa, abs(model_target(pps, ppa) - q[pps, ppa]))

        elif mode == "per":
            target = rew if done else rew + gamma * q[nxt].max()
            td = target - q[state, action]
            q[state, action] += alpha_per * td

            buf_s[buf_ptr] = state
            buf_a[buf_ptr] = action
            buf_r[buf_ptr] = rew
            buf_ns[buf_ptr] = nxt
            buf_d[buf_ptr] = done
            buf_pri[buf_ptr] = abs(td) + 1e-4
            buf_ptr = (buf_ptr + 1) % buf_cap
            if buf_len < buf_cap:
                buf_len += 1

            # Replay k_backups transitions every 4 interactions (3 extra sample backups per step)
            # using priority-proportional draw from a 128-transition uniform candidate pool.
            if buf_len >= 32 and (t % 4 == 0):
                cand = rng.integers(0, buf_len, size=min(128, buf_len))
                w = buf_pri[cand] ** 0.7
                w /= w.sum()
                chosen = rng.choice(cand, size=k_backups, replace=True, p=w)
                for ci in chosen:
                    cs, ca, cr, cns, cd = int(buf_s[ci]), int(buf_a[ci]), float(buf_r[ci]), int(buf_ns[ci]), bool(buf_d[ci])
                    ct = cr if cd else cr + gamma * q[cns].max()
                    ctd = ct - q[cs, ca]
                    q[cs, ca] += alpha_per * ctd
                    buf_pri[ci] = abs(ctd) + 1e-4

        ep_len += 1
        ended = done or (ep_len >= horizon)
        if ended:
            episodes += 1
            if rew > 0:
                goals += 1
            state = 0
            ep_len = 0
        else:
            state = nxt

        if t % chunk_steps == 0:
            q_snaps.append(q.copy())
            v_snaps.append(visits.copy())
            steps.append(t)

    return dict(
        index=idx,
        steps=steps,
        q=np.stack(q_snaps),
        visits=np.stack(v_snaps),
        episodes=episodes,
        goals=goals,
        first_goal_step=first_goal,
    )


def _run_cpu_parallel_variant(
    arrays, terminal_states, runs, *, interactions, chunk_steps, horizon, gamma,
    init_value, eps_final, k_backups, theta, mode
):
    worker_args = [
        (
            i, arrays[0][i], arrays[1][i], arrays[2][i], arrays[3][i], terminal_states[i],
            r["map_seed"], r["training_seed"], interactions, chunk_steps, horizon, gamma,
            init_value, eps_final, k_backups, theta, mode
        )
        for i, r in enumerate(runs)
    ]
    with ProcessPoolExecutor(max_workers=min(18, len(runs)), mp_context=mp.get_context("spawn")) as ex:
        outs = list(ex.map(_single_prioritized_sweeping_worker, worker_args))
    outs.sort(key=lambda x: x["index"])
    return dict(
        steps=outs[0]["steps"],
        q=np.stack([o["q"] for o in outs], axis=1),
        visits=np.stack([o["visits"] for o in outs], axis=1),
        episodes=[o["episodes"] for o in outs],
        goals=[o["goals"] for o in outs],
        first_goal_step=[o["first_goal_step"] for o in outs],
    )


def _summarize_group(trace, arrays, terminal_states, q_stars, runs, horizon, gamma, group_name):
    ids = [i for i, r in enumerate(runs) if r["group"] == group_name]
    models = [tuple(arr[i] for arr in arrays) for i in ids]
    steps = trace["steps"]
    n_steps, n_runs = len(steps), len(ids)
    succ = np.zeros((n_steps, n_runs))
    ret = np.zeros((n_steps, n_runs))
    q_linf = np.zeros((n_steps, n_runs))
    vis_frac = np.zeros((n_steps, n_runs))
    for j in range(n_steps):
        for local_i, i in enumerate(ids):
            q = trace["q"][j, i]
            nonterm = ~terminal_states[i]
            ev = exact_policy(q, models[local_i], horizon, gamma)
            succ[j, local_i] = ev["success_probability"]
            ret[j, local_i] = ev["discounted_return"]
            q_linf[j, local_i] = float(np.max(np.abs(q[nonterm] - q_stars[i, nonterm])))
            vis_frac[j, local_i] = float((trace["visits"][j, i, nonterm] > 0).mean())

    map_seeds = sorted({runs[i]["map_seed"] for i in ids})
    map_means = np.array([
        np.mean([succ[:, local_i] for local_i, i in enumerate(ids) if runs[i]["map_seed"] == m], axis=0)
        for m in map_seeds
    ])
    fg = [trace["first_goal_step"][i] for i in ids]
    goals = [trace["goals"][i] for i in ids]
    eps = [trace["episodes"][i] for i in ids]
    return dict(
        steps=steps,
        mean_success=succ.mean(axis=1).tolist(),
        map_min_success=map_means.min(axis=0).tolist(),
        map_max_success=map_means.max(axis=0).tolist(),
        mean_return=ret.mean(axis=1).tolist(),
        mean_q_linf=q_linf.mean(axis=1).tolist(),
        mean_visited_frac=vis_frac.mean(axis=1).tolist(),
        final_per_run_success=succ[-1].tolist(),
        final_per_run_return=ret[-1].tolist(),
        final_per_run_visited_frac=vis_frac[-1].tolist(),
        total_training_goals=int(sum(goals)),
        per_run_goals=goals,
        per_run_episodes=eps,
        first_goal_step=fg,
        final_rep_visits=trace["visits"][-1, ids[0]].sum(axis=1).tolist(),
    )


def run_all_16x16_studies(output_path: Path):
    root = Path(__file__).resolve().parents[2]
    cfg = load_cfg(root / "config" / "baseline_16.json")
    arrays, terms, q_stars, runs = _build_16x16_inputs(cfg, groups=("main", "validation"))
    horizon = cfg["environment"]["horizon"]
    gamma = cfg["training"]["gamma"]

    results = dict(meta=dict(size=16, horizon=horizon, gamma=gamma, n_runs_total=len(runs)), methods={}, validation={})
    t0 = time.perf_counter()

    jax_specs = [
        ("baseline_q0_500k", dict(interactions=500000, chunk_steps=25000, init_value=0.0, alpha_val=0.1, eps_initial=1.0, eps_final=0.05, eps_decay_steps=400000, ucb_c=0.0)),
        ("baseline_q0_2M", dict(interactions=2000000, chunk_steps=100000, init_value=0.0, alpha_val=0.1, eps_initial=1.0, eps_final=0.05, eps_decay_steps=1600000, ucb_c=0.0)),
        ("opt_q1_matched_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, alpha_val=0.1, eps_initial=1.0, eps_final=0.05, eps_decay_steps=400000, ucb_c=0.0)),
        ("opt_q1_eps00_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, alpha_val=0.1, eps_initial=0.0, eps_final=0.0, eps_decay_steps=0, ucb_c=0.0)),
        ("opt_q1_eps00_a02_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, alpha_val=0.2, eps_initial=0.0, eps_final=0.0, eps_decay_steps=0, ucb_c=0.0)),
        ("opt_q1_eps05_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, alpha_val=0.2, eps_initial=0.05, eps_final=0.05, eps_decay_steps=0, ucb_c=0.0)),
        ("opt_q1_eps00_2M", dict(interactions=2000000, chunk_steps=100000, init_value=1.0, alpha_val=0.1, eps_initial=0.0, eps_final=0.0, eps_decay_steps=0, ucb_c=0.0)),
        ("ucbq_c005_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, alpha_val=0.1, eps_initial=0.0, eps_final=0.0, eps_decay_steps=0, ucb_c=0.05)),
        ("ucbq_c005_2M", dict(interactions=2000000, chunk_steps=100000, init_value=1.0, alpha_val=0.1, eps_initial=0.0, eps_final=0.0, eps_decay_steps=0, ucb_c=0.05)),
    ]

    for name, kw in jax_specs:
        ts = time.perf_counter()
        trace = _run_jax_16x16_variant(arrays, terms, runs, horizon=horizon, gamma=gamma, **kw)
        ev_m = _summarize_group(trace, arrays, terms, q_stars, runs, horizon, gamma, "main")
        ev_v = _summarize_group(trace, arrays, terms, q_stars, runs, horizon, gamma, "validation")
        wall = time.perf_counter() - ts
        ev_m["wall_seconds"] = wall
        ev_v["wall_seconds"] = wall
        results["methods"][name] = ev_m
        results["validation"][name] = ev_v
        print(
            f"[16x16] {name:22s} | MAIN: {100*ev_m['mean_success'][-1]:6.2f}% (V={ev_m['mean_return'][-1]:.4f}, G={ev_m['total_training_goals']:6d}) "
            f"| VAL: {100*ev_v['mean_success'][-1]:6.2f}% (V={ev_v['mean_return'][-1]:.4f}, G={ev_v['total_training_goals']:6d}) | t={wall:.1f}s",
            flush=True,
        )

    cpu_specs = [
        ("opt_per_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, eps_final=0.0, k_backups=12, theta=1e-4, mode="per")),
        ("opt_dyna_ps_eps00_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, eps_final=0.0, k_backups=15, theta=1e-4, mode="dyna_ps")),
        ("opt_dyna_ps_500k", dict(interactions=500000, chunk_steps=25000, init_value=1.0, eps_final=0.02, k_backups=15, theta=1e-4, mode="dyna_ps")),
    ]
    for name, kw in cpu_specs:
        ts = time.perf_counter()
        trace = _run_cpu_parallel_variant(arrays, terms, runs, horizon=horizon, gamma=gamma, **kw)
        ev_m = _summarize_group(trace, arrays, terms, q_stars, runs, horizon, gamma, "main")
        ev_v = _summarize_group(trace, arrays, terms, q_stars, runs, horizon, gamma, "validation")
        wall = time.perf_counter() - ts
        ev_m["wall_seconds"] = wall
        ev_v["wall_seconds"] = wall
        results["methods"][name] = ev_m
        results["validation"][name] = ev_v
        print(
            f"[16x16] {name:22s} | MAIN: {100*ev_m['mean_success'][-1]:6.2f}% (V={ev_m['mean_return'][-1]:.4f}, G={ev_m['total_training_goals']:6d}) "
            f"| VAL: {100*ev_v['mean_success'][-1]:6.2f}% (V={ev_v['mean_return'][-1]:.4f}, G={ev_v['total_training_goals']:6d}) | t={wall:.1f}s",
            flush=True,
        )

    results["meta"]["elapsed_seconds"] = time.perf_counter() - t0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved full 16x16 main+val studies to {output_path} in {results['meta']['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_all_16x16_studies(root / "results" / "studies" / "studies_16x16.json")
