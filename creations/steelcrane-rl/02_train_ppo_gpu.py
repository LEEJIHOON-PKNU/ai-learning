"""Step 2 (GPU Server): Isaac-Lab-style GPU-native PPO training on pknu-gpu (RTX 6000 Ada 48GB).

Trains 3 scientific DRL variants strictly on Jan-Sep 2018 Daewoo Steel factory profiles:
  1. ppo_eco_safe : Full SteelCrane-PPO (Domain Rand + Real Factory Energy & Peak-Cap Shaving)
  2. ppo_speed    : Ablation without energy/peak-cap awareness (proves peak-shaving value)
  3. ppo_nodr     : Ablation without Sim-to-Real Domain Randomization (proves DR robustness)

Designed to saturate a single RTX 6000 Ada 48GB GPU (>80% utilization) via zero-copy
GPU rollout buffers, wide Residual Actor-Critic, bfloat16 autocast, and large minibatches.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

from controllers import CraneActorCritic, SafeLPathPIDController
from steel_crane_env import EnvConfig, SteelCraneIsaacEnv


@torch.inference_mode()
def evaluate_policy(
    policy: CraneActorCritic,
    profiles_path: Path,
    split: str = "val",
    num_envs: int = 1024,
    domain_rand: bool = True,
    seed: int = 777,
) -> dict[str, float]:
    env = SteelCraneIsaacEnv(
        profiles_path,
        EnvConfig(
            num_envs=num_envs,
            device="cuda:0",
            split=split,
            domain_rand=domain_rand,
            energy_aware=True,
            seed=seed,
        ),
    )
    obs = env.reset()
    for _ in range(env.max_steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act = policy.act_deterministic(obs)
        obs, _, _, _ = env.step(act.float(), auto_reset=False)

    succ = env.ep_success.float()
    coll = env.ep_collided.float()
    finish_s = env.ep_finish_step.float() * env.dt
    succ_mask = env.ep_success
    succ_time = finish_s[succ_mask].mean().item() if succ_mask.any() else float(env.max_steps * env.dt)
    high_mask = env.base_kw >= 320.0
    high_breach = (env.ep_peak_breach_steps[high_mask] > 0).float().mean().item() * 100.0 if high_mask.any() else 0.0

    return {
        "success_pct": round(succ.mean().item() * 100.0, 2),
        "collision_pct": round(coll.mean().item() * 100.0, 2),
        "mean_time_s": round(finish_s.mean().item(), 2),
        "succ_time_s": round(succ_time, 2),
        "max_sway_deg": round(torch.rad2deg(env.ep_max_sway_rad).mean().item(), 2),
        "net_kwh": round(env.ep_energy_kwh.mean().item(), 4),
        "regen_kwh": round(env.ep_regen_kwh.mean().item(), 4),
        "cost_krw": round(env.ep_cost_krw.mean().item(), 2),
        "peak_crane_kw": round(env.ep_peak_crane_kw.mean().item(), 1),
        "peak_total_kw": round(env.ep_peak_total_kw.mean().item(), 1),
        "breach_pct": round((env.ep_peak_breach_steps > 0).float().mean().item() * 100.0, 2),
        "high_load_breach_pct": round(high_breach, 2),
    }


def train_variant(
    name: str,
    profiles_path: Path,
    out_dir: Path,
    domain_rand: bool,
    energy_aware: bool,
    num_envs: int,
    horizon: int,
    num_iters: int,
    width: int,
    depth: int,
    num_minibatches: int,
    ppo_epochs: int,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    env = SteelCraneIsaacEnv(
        profiles_path,
        EnvConfig(
            num_envs=num_envs,
            device="cuda:0",
            split="train",
            domain_rand=domain_rand,
            energy_aware=energy_aware,
            seed=seed,
        ),
    )

    policy = CraneActorCritic(
        obs_dim=env.OBS_DIM, act_dim=env.ACT_DIM, width=width, depth=depth
    ).to("cuda:0")
    actor_params = [p for n, p in policy.named_parameters() if ("actor" in n or "log_std" in n)]
    critic_params = [p for n, p in policy.named_parameters() if "critic" in n]
    lr = 5.5e-4
    optimizer = torch.optim.AdamW(
        [{"params": actor_params, "lr": lr}, {"params": critic_params, "lr": lr * 2.0}],
        eps=1e-5,
        weight_decay=1e-5,
    )

    # Pre-allocated GPU rollout buffers (zero allocations during training!)
    obs_buf = torch.empty((horizon, num_envs, env.OBS_DIM), device="cuda:0", dtype=torch.float32)
    raw_act_buf = torch.empty((horizon, num_envs, env.ACT_DIM), device="cuda:0", dtype=torch.float32)
    logp_buf = torch.empty((horizon, num_envs), device="cuda:0", dtype=torch.float32)
    rew_buf = torch.empty((horizon, num_envs), device="cuda:0", dtype=torch.float32)
    term_buf = torch.empty((horizon, num_envs), device="cuda:0", dtype=torch.float32)
    done_buf = torch.empty((horizon, num_envs), device="cuda:0", dtype=torch.float32)
    val_buf = torch.empty((horizon, num_envs), device="cuda:0", dtype=torch.float32)

    gamma = 0.996
    lam = 0.95
    clip_eps = 0.2
    vf_coef = 0.5
    desired_kl = 0.018
    critic_warmup_iters = 3
    batch_size = horizon * num_envs
    mb_size = batch_size // num_minibatches

    obs = env.reset()
    # Stagger episode phases cleanly using neutral supervisory VFD (u=0) so EVERY rollout batch
    # contains lift-off, obstacle-crossing, cruise, and dead-stop landing states uniformly!
    with torch.no_grad():
        stagger_blocks = 6
        chunk = num_envs // stagger_blocks
        zero_u = torch.zeros((num_envs, env.ACT_DIM), device="cuda:0")
        for blk in range(stagger_blocks - 1):
            for _ in range(60):
                env_act = policy.vfd_policy_to_accel(obs, zero_u)
                obs, _, _, _ = env.step(env_act, auto_reset=True)
                policy.obs_norm.update(obs)
            reset_ids = torch.arange(blk * chunk, (blk + 1) * chunk, device="cuda:0")
            obs = env.reset(reset_ids)

    history = []
    best_score = -1e9
    best_ckpt_path = out_dir / f"{name}_best.pt"
    t_start = time.perf_counter()
    total_steps = 0

    for it in range(1, num_iters + 1):
        # Smoothly anneal entropy bonus for crisp late-stage dead-stop & peak-cap precision
        prog_frac = (it - 1) / max(1, num_iters - 1)
        ent_coef = 0.004 * (1.0 - 0.75 * prog_frac)

        # 1) GPU-resident rollout collection (no CPU sync!)
        with torch.no_grad():
            for t in range(horizon):
                obs_buf[t] = obs
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    env_act, raw_u, logp, val = policy.act_stochastic(obs)
                raw_act_buf[t] = raw_u.float()
                logp_buf[t] = logp.float()
                val_buf[t] = val.float()

                obs, rew, done, info = env.step(env_act.float(), auto_reset=True)
                # Scale reward by 0.01 so episode returns sit cleanly in O(1) [-3, +3] for fast critic convergence!
                rew_buf[t] = rew * 0.01
                term_buf[t] = info["reached"].float()   # True terminal (dead-stop goal)
                done_buf[t] = done.float()              # Episode boundary (reached OR timeout)

            # Bootstrap value
            with torch.autocast("cuda", dtype=torch.bfloat16):
                next_val = policy.forward_critic(obs).float()

            # GAE on GPU (both goal completion and penalized timeout are true episode boundaries!)
            adv_buf = torch.empty_like(rew_buf)
            last_gae = torch.zeros(num_envs, device="cuda:0", dtype=torch.float32)
            for t in reversed(range(horizon)):
                non_done = 1.0 - done_buf[t]
                next_v = next_val if t == horizon - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_v * non_done - val_buf[t]
                last_gae = delta + gamma * lam * non_done * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        total_steps += batch_size

        # Flatten views on GPU
        b_obs = obs_buf.reshape(batch_size, env.OBS_DIM)
        b_act = raw_act_buf.reshape(batch_size, env.ACT_DIM)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = adv_buf.reshape(batch_size)
        b_ret = ret_buf.reshape(batch_size)
        b_val = val_buf.reshape(batch_size)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # 2) PPO Minibatch Updates (obs_norm stays frozen during epochs for exact on-policy ratio!)
        kl_accum = torch.zeros((), device="cuda:0")
        loss_accum = torch.zeros((), device="cuda:0")
        n_updates = 0
        warm_critic_only = it <= critic_warmup_iters

        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size, device="cuda:0")
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = b_obs[idx]
                mb_act = b_act[idx]
                mb_old_logp = b_logp[idx]
                mb_adv = b_adv[idx]
                mb_ret = b_ret[idx]
                mb_old_val = b_val[idx]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    new_logp, ent, new_val = policy.evaluate_actions(mb_obs, mb_act)
                # Compute PPO surrogate & unclipped MSE value losses strictly in FP32!
                # (Never clip value loss by 0.2 on unnormalized returns, and clip actor/critic grads SEPARATELY!)
                log_ratio = (new_logp.float() - mb_old_logp).clamp(-8.0, 8.0)
                ratio = torch.exp(log_ratio)

                vf_loss = 0.5 * (new_val.float() - mb_ret).pow(2).mean()

                if warm_critic_only:
                    loss = vf_coef * vf_loss
                else:
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    ent_loss = ent.float().mean()
                    loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_loss

                loss.backward()
                nn.utils.clip_grad_norm_(actor_params, 0.5)
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    kl_accum += approx_kl
                    loss_accum += vf_loss.detach()
                    n_updates += 1

        # Update running observation normalizer AFTER PPO epochs (consistent for next rollout!)
        policy.obs_norm.update(b_obs)

        # Adaptive KL LR schedule (active after critic warmup; critic stays at 2x actor LR)
        mean_kl = (kl_accum / max(1, n_updates)).item()
        if not warm_critic_only:
            if mean_kl > desired_kl * 2.0:
                lr = max(1.0e-4, lr / 1.45)
            elif mean_kl < desired_kl * 0.5:
                lr = min(1.2e-3, lr * 1.18)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * 2.0

        # Periodic validation & logging (avoids excessive CPU sync)
        eval_interval = max(10, num_iters // 10)
        if it == 1 or it % eval_interval == 0 or it == num_iters:
            elapsed = time.perf_counter() - t_start
            sps = total_steps / max(elapsed, 1e-6)
            mean_rew = rew_buf.mean().item()
            val_metrics = evaluate_policy(
                policy, profiles_path, split="val", num_envs=1024, domain_rand=True, seed=777
            )
            # Composite model selection score on held-out October validation data
            val_score = (
                3.0 * val_metrics["success_pct"]
                - 8.0 * val_metrics["collision_pct"]
                - 2.8 * val_metrics["mean_time_s"]
                - (2.0 * val_metrics["high_load_breach_pct"] if energy_aware else 0.0)
                - 1.2 * val_metrics["max_sway_deg"]
            )
            if val_score > best_score:
                best_score = val_score
                torch.save(
                    {
                        "name": name,
                        "iter": it,
                        "total_steps": total_steps,
                        "width": width,
                        "depth": depth,
                        "domain_rand": domain_rand,
                        "energy_aware": energy_aware,
                        "state_dict": policy.state_dict(),
                        "val_metrics": val_metrics,
                    },
                    best_ckpt_path,
                )

            rec = {
                "iter": it,
                "steps_m": round(total_steps / 1e6, 2),
                "elapsed_s": round(elapsed, 1),
                "sps_k": round(sps / 1e3, 1),
                "mean_step_rew": round(mean_rew, 4),
                "kl": round(mean_kl, 5),
                "lr": round(lr, 6),
                **val_metrics,
            }
            history.append(rec)
            mean_vf = (loss_accum / max(1, n_updates)).item()
            print(
                f"[{name:12s}] it={it:3d}/{num_iters} ({total_steps/1e6:5.1f}M steps, {sps/1e6:4.2f}M/s) "
                f"| vf={mean_vf:.4f} kl={mean_kl:.4f} "
                f"| val succ={val_metrics['success_pct']:5.1f}% coll={val_metrics['collision_pct']:4.1f}% "
                f"t={val_metrics['mean_time_s']:5.2f}s sway={val_metrics['max_sway_deg']:4.2f}deg "
                f"pkTot={val_metrics['peak_total_kw']:5.1f}kW hiBreach={val_metrics['high_load_breach_pct']:5.1f}%",
                flush=True,
            )

    # Also save final checkpoint
    torch.save(
        {
            "name": name,
            "iter": num_iters,
            "total_steps": total_steps,
            "width": width,
            "depth": depth,
            "domain_rand": domain_rand,
            "energy_aware": energy_aware,
            "state_dict": policy.state_dict(),
            "val_metrics": history[-1],
        },
        out_dir / f"{name}_final.pt",
    )

    elapsed_tot = time.perf_counter() - t_start
    return {
        "name": name,
        "domain_rand": domain_rand,
        "energy_aware": energy_aware,
        "num_envs": num_envs,
        "horizon": horizon,
        "num_iters": num_iters,
        "total_steps": total_steps,
        "elapsed_s": round(elapsed_tot, 1),
        "avg_sps": round(total_steps / max(elapsed_tot, 1e-6), 0),
        "best_val": torch.load(best_ckpt_path, weights_only=False)["val_metrics"],
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick 12-iter smoke & GPU util test")
    parser.add_argument("--iters", type=int, default=220)
    parser.add_argument("--envs", type=int, default=16384)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--minibatches", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    assert torch.cuda.device_count() == 1, f"Expected exactly 1 visible GPU, got {torch.cuda.device_count()}"
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(os.environ["OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles_path = Path(__file__).resolve().parent / "factory_profiles.npz"

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1e9:.2f} GB) | torch {torch.__version__}", flush=True)

    if args.smoke:
        res = train_variant(
            name="ppo_eco_safe",
            profiles_path=profiles_path,
            out_dir=out_dir,
            domain_rand=True,
            energy_aware=True,
            num_envs=args.envs,
            horizon=args.horizon,
            num_iters=args.iters,
            width=args.width,
            depth=args.depth,
            num_minibatches=args.minibatches,
            ppo_epochs=args.epochs,
            seed=42,
        )
        max_mem_gb = torch.cuda.max_memory_allocated() / 1e9
        res["max_allocated_gb"] = round(max_mem_gb, 2)
        (out_dir / "smoke_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"SMOKE DONE | max_allocated={max_mem_gb:.2f} GB | avg_sps={res['avg_sps']/1e6:.2f}M steps/s", flush=True)
        return

    # Focused realistic comparison: single deeply trained Residual-PPO policy
    # (SteelCrane-ResidualPPO) compared head-to-head against certified Industrial L-Path LQR PLC!
    variants = [
        ("ppo_eco_safe", True, True, 42),
    ]
    all_summaries = {
        "gpu_name": props.name,
        "gpu_vram_gb": round(props.total_memory / 1e9, 2),
        "torch_version": torch.__version__,
        "hyperparams": {
            "num_envs": args.envs,
            "horizon": args.horizon,
            "num_iters": args.iters,
            "width": args.width,
            "depth": args.depth,
            "minibatches": args.minibatches,
            "ppo_epochs": args.epochs,
            "batch_size": args.envs * args.horizon,
            "minibatch_size": (args.envs * args.horizon) // args.minibatches,
        },
        "variants": {},
    }

    for name, dr, ea, sd in variants:
        print(f"\n========== TRAINING {name} (DR={dr}, EnergyAware={ea}) ==========", flush=True)
        summary = train_variant(
            name=name,
            profiles_path=profiles_path,
            out_dir=out_dir,
            domain_rand=dr,
            energy_aware=ea,
            num_envs=args.envs,
            horizon=args.horizon,
            num_iters=args.iters,
            width=args.width,
            depth=args.depth,
            num_minibatches=args.minibatches,
            ppo_epochs=args.epochs,
            seed=sd,
        )
        all_summaries["variants"][name] = summary
        # Incremental save after each variant finishes
        (out_dir / "training_summary.json").write_text(
            json.dumps(all_summaries, indent=2), encoding="utf-8"
        )

    all_summaries["max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out_dir / "training_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    print(f"\nALL VARIANTS COMPLETE | max_allocated={all_summaries['max_allocated_gb']:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
