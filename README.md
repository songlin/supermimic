# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

### Motion data

By default, training downloads `supermimic/wandb-registry-motions/lafan_run1_subject5` from the authors' W&B organization, so other accounts cannot fetch it. To build the same motion yourself, download the G1 retargeted CSV [`g1/run1_subject5.csv`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/blob/main/g1/run1_subject5.csv) and convert it from the `mjlab_research` checkout:

```bash
uv run src/mjlab/scripts/csv_to_npz.py --input-file /path/to/run1_subject5.csv \
  --output-name lafan_run1_subject5 --input-fps 30 --output-fps 50
cp /tmp/motion.npz ~/motions/lafan_run1_subject5.npz
```

The script writes `/tmp/motion.npz` and then uploads it to your own W&B account. Linking it to a registry fails unless your organization has a `motions` registry, but the local file is already written by then.

Train on the local file with `--motion-file ~/motions/lafan_run1_subject5.npz`, or set `SUPERMIMIC_MOTION_FILE` (see below). `--motion-file` also takes a comma-separated list or a glob.

### Local settings

`train.py` and `play.py` read a `.env` file (gitignored) from the working directory. Variables already set in the shell take precedence:

```bash
WANDB_API_KEY=<your key>
WANDB_ENTITY=<your entity>
WANDB_PROJECT=supermimic
WANDB_RUN_GROUP=<group>
SUPERMIMIC_MOTION_FILE=/path/to/lafan_run1_subject5.npz
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
