# supermimic_ws: LAFAN G1 data and multi-clip training

## 1. Motion data

Source: the G1 retargeted LAFAN1 CSVs in `/hfm/data/simple/LAFAN1_Retargeting_Dataset/g1/`
(40 clips: dance, fallAndGetUp, fight, jumps, run, sprint, walk).

The CSVs are 30 fps. `motions/convert_lafan_g1.py` resamples each one to 50 fps, the
policy's control rate (sim step 0.005 s × decimation 4 = 0.02 s), and saves it as an mjlab
motion `.npz`. It uses mjlab's `csv_to_npz` `MotionLoader` (interpolation plus
finite-difference velocities), writes the files locally and skips the W&B upload. For
example, `run1_subject5.csv` has 7,135 rows at 30 fps, which becomes 11,891 frames at 50 fps:

```bash
cd mjlab_research
uv run python /hfm/songlin/supermimic_ws/motions/convert_lafan_g1.py \
  --input-dir /hfm/data/simple/LAFAN1_Retargeting_Dataset/g1 \
  --output-dir /hfm/songlin/supermimic_ws/motions/lafan_g1
```

Output: `motions/lafan_g1/lafan_<clip>.npz`, 40 files and 441,140 frames (2.45 h at 50 fps).
Each file holds `fps, joint_names, joint_pos, joint_vel, root_pos_w, root_quat_w,
root_lin_vel_w, root_ang_vel_w`. Existing files are skipped unless `--overwrite` is given.

`motions/lafan_run1_subject5.npz` is the single clip used in the earlier runs.

## 2. Training (tmux `supermimic-1`, window 5)

`supermimic/.env` provides `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT=simple`.
`--motion-file` takes a glob. mjlab concatenates the clips, and an episode ends at its
clip's last frame (`motion_end`), so no episode runs across two clips.

```bash
cd supermimic
CUDA_VISIBLE_DEVICES=2 uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file '/hfm/songlin/supermimic_ws/motions/lafan_g1/*.npz' \
  --runner.run_name lafan_g1_all_v2 2>&1 \
  | grep --line-buffered -v -E 'nefc overflow|To disable the print warning' \
  | tee /hfm/songlin/supermimic_ws/lafan_g1_all_v2.log
```

- 4096 envs; the run stops at `max_iterations` = 1,000,000 loop steps (100,000 logged iterations).
- A checkpoint is uploaded to W&B every 1000 loop steps as `model-<run_id>`.
- The `grep` drops the MuJoCo overflow warnings, which otherwise flood the log.
- The first run, `lafan_g1_all`, used the same command without the `grep` and diverged
  from its first update. Its root cause is unknown, so watch `Loss/state` (about 0.05 is
  healthy) and `Policy/value_function` early in a run.

## 3. Eval

```bash
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 \
  --wandb-path ggsonglin/simple/<run_id> \
  --motion-file '/hfm/songlin/supermimic_ws/motions/lafan_g1/*.npz' \
  [--model-version v75]
```

The viser viewer opens at http://localhost:8080.
