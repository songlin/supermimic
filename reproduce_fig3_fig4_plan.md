# Plan: reproduce SuperMimic Figures 3 and 4

Paper: arXiv 2610.28480 (SuperMimic). Repo: `supermimic_ws/supermimic` (commit f28290b),
sibling `supermimic_ws/mjlab_research`. Written 2026-12-07. Nothing in this plan has
been implemented yet.

## 1. The metric

The paper (section 4) defines normalized return as the undiscounted sum of the
per-step reward over the full episode, divided by the largest value that sum can take.

- Per-step ceiling: `max_step_reward = step_dt * sum(positive reward weights)`
  = 0.02 * (1+1+1+1+0.5+0.5) = 0.1. Already computed at
  `src/supermimic/envs/world_model_env.py:49`.
- Normalized return of one episode of T control steps:
  `sum_t r_t / (max_step_reward * T)`. Steps after an early termination count as 0,
  because T is the full length.
- The repo never computes this. It has no evaluation script; `scripts/benchmark.py`
  only measures steps per second.

The figures use two different returns:

| Panel | What is scored | Conditions |
|---|---|---|
| 3(a), 4(a) | Saved checkpoints, every motion once from frame 0 | Simulator, friction 1.0, no domain randomization, no observation noise (App. F.1) |
| 4(b), 4(c) | Training episodes during data collection | Action noise, sensor noise, domain randomization, return-based reset sampling |

A motion counts as failed if the rollout triggers the training termination
(root height error > 0.25 m or tilt error > 0.8).

## 2. Gaps in the released code

1. Checkpoints are overwritten. `runners/supermimic_runner.py:653-661` writes
   `actor.pt` / `world_model.pt` to the same path every `save_interval`; the W&B
   artifact is pruned to the last 5 plus every 25th version
   (`utils/wandb_artifacts.py:71`).
2. The logger's episode sum is not a clean episode return. `motion_end` is a
   time-out (`mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py:259`), and
   `utils/logger.py:56` only closes an episode on `terminated` or after
   `max_episode_length` steps, so sums run across clip-end resets.
3. Defaults differ from the paper's Table A.5:
   - `history_length` 1 (paper: last 10 observations)
   - `max_iterations` 1,000,000 (paper: 320,000)
   - no cosine learning-rate schedule (paper: decay to 0.03x over 250,000 iterations)
   - no multi-GPU path in the runner (paper: data parallel, gradients averaged)
   - `save_interval` 1000 (paper scores checkpoints every 4000 iterations)
4. Hardware: nebula102 has A100-80GB, the paper used H100. Wall-clock axes will not
   match the paper's.

## 3. Scripts to write

### 3.1 `src/supermimic/scripts/evaluate.py` (core)

Score one checkpoint on a set of motions.

- Build the env with `load_env_cfg(task_id, play=True)`: start-of-clip resets, no
  observation corruption, unlimited episode length
  (`mjlab_research/.../tracking/config/g1/env_cfgs.py:87-98`).
- Remove the domain-randomization events (`foot_friction`, `base_com`,
  `encoder_bias`) and set foot friction to 1.0.
- One env per motion, each from frame 0 until clip end or termination. Mask
  everything after an env's first episode ends (the env auto-resets).
- Load the actor and world model the way `scripts/play.py:97-107` does. The policy
  step is the one in `scripts/benchmark.py:109-124`.
- Output one row per motion: name, reward sum, clip steps, failed flag, normalized
  return. Also print the mean and the failed count.
- Accept a local checkpoint directory as well as a W&B run path.

Open item: how to pin env i to motion i in mjlab's multi-motion `MotionCommand`.
Not read yet. `mjlab_research/src/mjlab/tasks/tracking/scripts/evaluate.py` may
already do this and is the first thing to read.

### 3.2 Runner patch: keep every checkpoint

- Save to `<log_dir>/ckpt_<iteration>/` instead of overwriting.
- Write a small JSON next to it: iteration, cumulative training wall-clock seconds
  (excluding save and upload time), number of GPUs.
- Add a config flag so the old overwrite behaviour stays the default.

### 3.3 `src/supermimic/scripts/eval_run.py`

Loop `evaluate.py` over a run's checkpoints. Write one CSV: iteration, wall-clock
hours, GPU-hours, mean normalized return, failed-motion count.

### 3.4 Logger patch: `Train/normalized_return`

- Close an episode on any reset (`dones`), not only on `terminated`.
- Divide each sum by `max_step_reward * possible_steps`, where `possible_steps` is
  the remaining clip frames from the episode's start, capped at `max_episode_length`.
- This denominator is a choice. The paper does not define "full episode" for
  training episodes that start mid-clip.
- Keep `Train/mean_reward` unchanged so old runs stay comparable.

### 3.5 Launch scripts

- Fig. 4(a), SuperMimic: one run on the 40 LAFAN1 clips in `motions/lafan_g1`, one GPU.
- Fig. 4(a), PPO-Sim: mjlab's PPO trainer (`mjlab_research/src/mjlab/scripts/train.py`,
  already multi-GPU) on 1, 4 and 8 GPUs, 8192 envs per GPU, 18 h each. Needs a
  registered env config that copies SuperMimic's reward, termination and
  randomization (`tasks/env_cfgs.py:gencoord_env_cfg`) with PPO observations.
- Fig. 4(b, c): `--runner.policy.horizon` in {8, 16, 32, 64, 128} x
  {`actor-critic`, `bptt`}. Ten runs. Both policy variants already exist.

### 3.6 Plot scripts

- `plot_fig4.py`: (a) return vs wall-clock from the `eval_run.py` CSVs; (b) final
  training return per H; (c) hours until training return first reaches 0.82, with a
  cross where it never does.
- `plot_fig3.py`: (a) return vs GPU-hours, log x; (b) GPU-hours to target vs dataset
  hours; (c) 8-step prediction error vs dataset hours.

## 4. Figure 3 specifically

- Data: BONES-SEED G1 retarget from Hugging Face (`bones-studio/seed`, 142,220
  clips). Needs a filter script implementing Appendix E (name filter, then
  elevated-support / ground-penetration / floating-feet checks) to reach 129,514.
- 3(a), SuperMimic curve: scripts 3.1-3.3.
- 3(a), SONIC line: its released checkpoint run through the same evaluator with its
  own gains, action scale and observations. Separate integration. Draw the paper's
  0.90 as a cited line first.
- 3(a), two-GPU curve: needs data-parallel training added to the runner.
- 3(b, c): four runs on 1, 7, 40 and 264 h subsets. The paper does not state the
  target return for "compute to target"; one has to be picked. The 8-step prediction
  error should be the world-model loss already logged; the exact key is unconfirmed.

## 5. Order

1. Scripts 3.1-3.4, tested on the existing all-LAFAN run.
2. Fig. 4(a) SuperMimic curve.
3. Fig. 4(b, c) horizon sweep.
4. PPO-Sim baselines: about 234 GPU-hours (1 + 4 + 8 GPUs x 18 h); the 8-GPU run
   needs the whole machine.
5. Figure 3.

## 6. Open decisions

- Paper hyperparameters (history 10, 320k iterations, cosine schedule added) or the
  released defaults? Recommended: the paper's.
- Run PPO-Sim at all, given the GPU cost?
- Is Figure 3 in scope now (BONES-SEED download, SONIC integration, multi-GPU)?
