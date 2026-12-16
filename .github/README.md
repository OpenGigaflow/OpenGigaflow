# OpenGigaFlow: SHIFT fine-tuning

This branch adds [SHIFT](https://rohit-ash.github.io/SHIFT/) fine-tuning to [OpenGigaFlow](https://github.com/OpenGigaflow/OpenGigaflow). Install, data
and evaluation setup are as in the [main README](https://github.com/OpenGigaflow/OpenGigaflow/blob/main/README.md).

![SHIFT method: self-play pretraining, then human imitation fine-tuning](/docs/method.gif)

SHIFT fine-tunes a released checkpoint on logged nuPlan driving. In `replay` mode the policy drives the logged ego
while every other agent follows the log. Each step costs `env.reward_shift · dt · ‖ego position − logged position‖`,
so the policy is pushed to stay close to how the human drove. A KL penalty towards the starting policy
(`train.kl_coef`, `train.kl_reference_path`) keeps it from drifting away from what it learned in self-play. The SHIFT
weight is fixed and hidden from the policy (`env.reward_shift_conditioning: false`), so a fine-tuned checkpoint has
the released observation layout and runs in every evaluation unchanged. The penalty compares step `t` with log frame
`t`, so `env.dt` must equal the logs' 0.1 s; the environment refuses to start otherwise. The recipe is
`opengigaflow/config/experiment/shift_finetune.yaml`.

## Results

nuPlan Val14 with non-reactive agents, all 1,118 scenarios. Every fine-tune starts from the released seed-1000
checkpoint (first row). Fine-tuned rows are the mean ± std over 14 training seeds.

| Run                           | Seeds |          CLS | Collisions (%) | Offroad (%) | Uncomfortable (%) | Brake taps (%) | ADE mean (m) | ADE median (m) |
|-------------------------------|------:|-------------:|---------------:|------------:|------------------:|---------------:|-------------:|---------------:|
| OpenGigaFlow 1.0.0, seed 1000 |     1 |        87.57 |           4.92 |        0.54 |              8.05 |           5.81 |         7.74 |           5.33 |
| No SHIFT, KL 0.01             |    14 | 89.03 ± 1.41 |    2.89 ± 0.54 | 0.44 ± 0.09 |       7.28 ± 1.03 |    5.90 ± 1.02 |  8.92 ± 0.43 |    5.87 ± 0.33 |
| SHIFT, KL 0.01                |    14 | 91.65 ± 1.09 |    2.36 ± 0.61 | 0.43 ± 0.12 |       4.29 ± 0.71 |    3.37 ± 0.49 |  6.63 ± 0.40 |    4.42 ± 0.28 |
| No SHIFT, KL 0                |    14 | 83.13 ± 2.13 |    3.85 ± 0.52 | 0.81 ± 0.29 |      13.72 ± 2.60 |   11.40 ± 2.20 | 10.87 ± 0.82 |    7.81 ± 0.87 |
| SHIFT, KL 0                   |    14 | 88.88 ± 1.39 |    3.07 ± 0.45 | 1.11 ± 0.46 |       6.22 ± 1.37 |    5.93 ± 1.40 |  6.66 ± 0.32 |    4.31 ± 0.29 |

- **CLS:** nuPlan's closed-loop score, ×100.
- **Collisions, Offroad, Uncomfortable:** share of scenarios that fail nuPlan's at-fault collision, drivable-area and
  comfort checks.
- **Brake taps:** share of scenarios with a longitudinal jerk below −3.7 m/s³.
- **ADE:** the ego's average distance to its logged trajectory in a scenario, as the mean and median over scenarios.

Fine-tuning on the logs alone already raises CLS and cuts collisions, so the No SHIFT runs isolate what the penalty
adds. SHIFT minus No SHIFT, with 95% bootstrap confidence intervals over seeds:

| Metric            | Difference | 95% CI         |
|-------------------|-----------:|----------------|
| CLS               |      +2.62 | +1.73 to +3.53 |
| Collisions (%)    |      −0.52 | −0.93 to −0.11 |
| Offroad (%)       |      −0.01 | −0.09 to +0.06 |
| Uncomfortable (%) |      −2.98 | −3.63 to −2.37 |
| Brake taps (%)    |      −2.53 | −3.11 to −1.97 |
| ADE mean (m)      |      −2.29 | −2.59 to −2.00 |
| ADE median (m)    |      −1.46 | −1.68 to −1.24 |

## Reproduce

### Train

`env.map_dir` is a folder of nuPlan train scenarios converted to `.bin` with
[py123d_flow](https://github.com/OpenGigaflow/py123d_flow). Our runs used 15,000 scenarios in which the ego moves and
stays on the road. Each run takes about 55 minutes on one RTX 4090. The `noshift` runs are the control: the same
fine-tune with `env.reward_shift=0.0`.

```bash
SEEDS="94 113 174 314 355 433 832 940 1943 2201 4423 5849 7456 8567"
for seed in $SEEDS; do
    for variant in shift noshift; do
        if [ "$variant" = shift ]; then reward_shift=0.005; else reward_shift=0.0; fi
        opengigaflow train +experiment=shift_finetune \
            env.map_dir=/path/to/nuplan_train_bins \
            env.reward_shift=$reward_shift train.seed=$seed \
            run_name=${variant}_finetune_kl0.01_seed_1000_s${seed}
    done
done
```

### Evaluate

The nuPlan co-simulation is set up as in the main README's
[nuPlan (Val14)](https://github.com/OpenGigaflow/OpenGigaflow/blob/main/README.md#nuplan-val14) section. It builds its
environment from the `config.yaml` next to the checkpoint, so each fine-tuned `final_model.pt` is paired with the
released `config.yaml`, which keeps the evaluation identical to the baseline's. `EXTRA_HYDRA` adds nuPlan's ADE
metric. About 20 minutes per run with 24 workers on a 32-core machine.

```bash
export PY=/path/to/nuplan_env/bin/python PD=$PWD \
    NUPLAN_DEVKIT_ROOT=/path/to/nuplan-devkit \
    NUPLAN_DATA_ROOT=/path/to/nuplan NUPLAN_MAPS_ROOT=/path/to/nuplan/maps NUPLAN_EXP_ROOT=/path/to/nuplan_exp \
    CITY_BIN_DIR=/path/to/nuplan_city_bins \
    PYTHONPATH=$PWD:/path/to/CaRL/nuPlan:/path/to/nuplan-devkit \
    CHALLENGES=closed_loop_nonreactive_agents_opengigaflow THREADS_PER_NODE=24 \
    EXTRA_HYDRA="+simulation_metric/low_level=ego_expert_l2_error_statistics" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Baseline: the released checkpoint the fine-tunes start from
CKPT=$PWD/weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt \
GROUP=$NUPLAN_EXP_ROOT/val14_released_nonreactive \
bash opengigaflow/ocean/cosim/nuplan/run_nuplan_planner.sh

for seed in $SEEDS; do
    for variant in shift noshift; do
        eval_dir=$PWD/experiments/eval_${variant}_kl0.01_s${seed}
        mkdir -p $eval_dir
        cp experiments/${variant}_finetune_kl0.01_seed_1000_s${seed}/final_model.pt \
            weights/opengigaflow_v_1_0_0_seed_1000/config.yaml $eval_dir/
        CKPT=$eval_dir/final_model.pt GROUP=$NUPLAN_EXP_ROOT/val14_${variant}_kl0.01_s${seed}_nonreactive \
        bash opengigaflow/ocean/cosim/nuplan/run_nuplan_planner.sh
    done
done
```

With the ADE metric added, each run ends with `KeyError: 'score'` from CaRL's CSV callback. nuPlan has written all
metrics by then, and the tables read those.

### Tables

```bash
$PY scripts/eval/shift_seed_table.py \
    --group "OpenGigaFlow 1.0.0, seed 1000=$NUPLAN_EXP_ROOT/val14_released_nonreactive" \
    --group "No SHIFT, KL 0.01=$NUPLAN_EXP_ROOT/val14_noshift_kl0.01_s*_nonreactive" \
    --group "SHIFT, KL 0.01=$NUPLAN_EXP_ROOT/val14_shift_kl0.01_s*_nonreactive" \
    --compare "No SHIFT, KL 0.01" "SHIFT, KL 0.01"
```
