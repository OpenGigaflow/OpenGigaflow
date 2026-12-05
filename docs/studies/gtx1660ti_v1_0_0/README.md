# v1.0.0 checkpoints on a GTX 1660 Ti: evaluation and throughput

Study of the three released `opengigaflow_v_1_0_0` checkpoints (training seeds 1000, 2000, 3000) on a laptop
GPU older than compute capability 8.0, run on 2026-12-05.

| Hardware | |
|---|---|
| GPU | GeForce GTX 1660 Ti Max-Q, compute capability 7.5, 6 GB, no bf16 tensor cores |
| CPU | 12 threads |
| RAM | 31 GB, about 9-12 GB free during the runs (swap in use) |

## Evaluation study (`selfplay_fast`)

250 generated scenarios over 8 CARLA towns, 50 policy-controlled vehicles, 500 steps each, benchmark seed 42,
so every checkpoint drives exactly the same scenarios and the comparison is paired.

```bash
opengigaflow eval selfplay_fast \
  load_model_path=weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt \
  eval.num_agents=50 vec.num_envs=2
```

### Across training seeds

`score` is the fraction of agents that reach all 3 goals without being removed. The interval is a 95% bootstrap
over all 750 episodes.

| metric | seed 1000 | seed 2000 | seed 3000 | mean ± std of seeds | pooled 95% CI |
|---|---|---|---|---|---|
| score | 0.2672 | 0.2602 | 0.2642 | 0.2639 ± 0.0035 | [0.247, 0.281] |
| goals reached / agent | 1.928 | 1.905 | 1.922 | 1.919 ± 0.012 | [1.876, 1.962] |
| dnf rate | 0.0434 | 0.0487 | 0.0450 | 0.0457 ± 0.0027 | [0.042, 0.050] |
| collision rate | 0 | 0 | 0 | 0 | |
| offroad rate | 0 | 0 | 0 | 0 | |
| progress ratio | 0.729 | 0.724 | 0.729 | 0.727 ± 0.003 | [0.712, 0.742] |
| comfort score | 0.553 | 0.551 | 0.557 | 0.554 ± 0.003 | [0.548, 0.560] |
| lane center rate | 0.834 | 0.840 | 0.829 | 0.835 ± 0.006 | [0.830, 0.839] |
| driving direction score | 0.983 | 0.984 | 0.981 | 0.983 ± 0.001 | [0.981, 0.985] |
| speed limit compliance | 0.999 | 0.999 | 0.999 | 0.999 | |
| multi-lane score | 0.847 | 0.853 | 0.830 | 0.844 ± 0.012 | [0.837, 0.850] |

Full tables: [`seeds/run_summary.csv`](seeds/run_summary.csv), [`seeds/paired_deltas.csv`](seeds/paired_deltas.csv).

- **Safe but slow to finish.** No collisions or offroad events in 37,500 agent-episodes. Agents cover 73% of the
  reference distance, but only about a quarter complete the full goal set inside 500 steps.
- **Comfort is the weakest sub-score** (0.55). Comfort is also the largest negative reward component (-0.25 per
  agent against +1.92 from goals).
- **Seeds agree closely.** The score spread across seeds is 0.0035, a tenth of the scenario-sampling interval.
  Because the scenarios are paired, the small gaps are still resolvable: seed 2000 is 0.007 below seed 1000
  (paired 95% CI [-0.0094, -0.0048]) and seed 3000 is 0.003 below (CI [-0.0054, -0.0006]).

### Per map

![score per map](seeds/per_map_score.png)

| map | mean score of seeds | std |
|---|---|---|
| Town06 | 0.683 | 0.011 |
| Town04 | 0.605 | 0.005 |
| Town10HD | 0.275 | 0.005 |
| Town05 | 0.257 | 0.001 |
| Town03 | 0.123 | 0.001 |
| Town01 | 0.089 | 0.002 |
| Town07 | 0.047 | 0.002 |
| Town02 | 0.045 | 0.006 |

The map matters far more than the seed: the multi-lane highway towns (06, 04) score more than 10x the small urban
towns (02, 07, 01). That gap is what makes the per-episode score distribution bimodal:

![score distribution](seeds/score_distribution.png)

### CPU vs GPU parity (seed 1000)

The same checkpoint was evaluated with `train.device=cpu` and on the GPU.

| | GPU | CPU |
|---|---|---|
| mean score | 0.2672 | 0.2672 |
| episodes whose score differs | 9 / 250 (max 0.04) | |
| episodes whose return differs | 250 / 250 (mean abs 0.008) | |

The two devices are not bitwise identical: floating-point differences in the policy forward pass change some
actions, so continuous metrics drift in every episode. They agree statistically, though; every paired mean delta
is within ±0.002 ([`cpu_vs_gpu/paired_deltas.csv`](cpu_vs_gpu/paired_deltas.csv)). Compare scores across devices
at the aggregate level, not episode by episode.

## Throughput

### Evaluation

`selfplay_fast`, `vec.num_envs=2`, 250 scenarios x 50 agents x 500 steps = 6.25M agent-steps.

| device | wall clock | s / scenario | agent-steps / s |
|---|---|---|---|
| GTX 1660 Ti (seed 1000 / 2000 / 3000) | 6:55 / 7:07 / 7:22 | 1.66 / 1.71 / 1.77 | about 14-15k |
| CPU | 33:25 | 8.02 | about 3.1k |

The GPU is about 4.8x faster. The first scenario includes compile warm-up (20 s on the GPU, 33 s on the CPU).

### Training

`policy.fused_slot_encoder=false` (the fused encoder needs compute 8.0), `vec.num_envs=2`, `env.num_agents=256`,
`train.bptt_horizon=32`, `train.batch_size=16384`, `train.minibatch_size=8192`. The 7.6M-parameter policy trains in
float32 because the card has no bf16 support, and MFU is not logged.

SPS is the median of the logged windows, excluding the first two (warm-up).

| agents / env | batch | `train.compile` | epochs | steady SPS (range) | train / evaluate share | env share | wall clock |
|---|---|---|---|---|---|---|---|
| 256 | 16384 | false | 30 | 6.07k (5.4k-6.2k) | 79% / 20% | 3% | 3:14 |
| 256 | 16384 | true | 60 | 6.25k (5.1k-7.2k) | 81% / 18% | 3% | 4:43 |
| 512 | 32768 | false | 20 | 6.02k (5.7k-9.8k) | 66% / 33% | 5% | 3:11 |

- **GPU-bound at about 6k SPS.** The C simulator takes 3-5% of the time. The PPO update (backward pass 46-57%)
  and the policy forward pass take the rest, so doubling the agents does not raise throughput.
- **`torch.compile` buys about 3%** on this card with bf16 unavailable. Use `train.compile=false` for short runs:
  it skips the compile wait and loses almost nothing.
- Peak host RSS was about 6.6-6.8 GB per run. VRAM was not the limit at these sizes.
- At 6k SPS, one billion agent-steps would take about 46 hours. This card is fine for smoke tests and small
  experiments, not for reproducing the full training runs.

## Caveats

- The laptop ran with other services resident, so RAM was tight and swap was active. During the
  `torch.compile` phase that caused heavy I/O wait.
- The README's short GPU training example (64 agents, 8192 steps) took about 8m50s here, not "about a minute",
  almost all of it compile time under memory pressure. On a machine with free RAM, expect it to be much closer to
  the README figure.
- One run per configuration; eval timings varied by ±3% across the three seeds.

## Reproduce

```bash
W=weights/opengigaflow_v_1_0_0_seed
python scripts/eval/compare_selfplay_runs.py \
  --run seed_1000=${W}_1000/eval/selfplay_fast/20261205-144954 \
  --run seed_2000=${W}_2000/eval/selfplay_fast/20261205-145808 \
  --run seed_3000=${W}_3000/eval/selfplay_fast/20261205-150537 \
  --output-dir docs/studies/gtx1660ti_v1_0_0/seeds

python scripts/eval/compare_selfplay_runs.py \
  --run gpu=${W}_1000/eval/selfplay_fast/20261205-144954 \
  --run cpu=${W}_1000/eval/selfplay_fast/20261204-102356 \
  --output-dir docs/studies/gtx1660ti_v1_0_0/cpu_vs_gpu --no-charts
```

Pass any eval run directories that share a benchmark. Runs are joined on `(map_name, seed)` and the first `--run`
is the baseline for paired deltas.
