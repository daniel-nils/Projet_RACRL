# Four-region monitoring experiment

This experiment reconstructs Section IV and produces plots analogous to Figures 5
and 6 of [ACRL, arXiv:2102.11941v2](https://arxiv.org/abs/2102.11941v2).
It is ready for reproduction attempts, not a validated reproduction. The defaults
deliberately retain the simple policy-gradient learner instead of silently using PPO
or SAC. The separate three-state example is still unimplemented.

## Run from PowerShell

```powershell
cd "C:\Users\niils\Downloads\Projet RACRL\ACRL_implementation"
python -m pip install -e ".[experiments]"
```

Quick training, evaluation and plots:

```powershell
python run_four_region.py run --config configs/four_region.json --output outputs/first_run --iterations 2000 --eval-steps 5000 --eval-runs 5
```

The launcher uses CUDA by default. Pass `--device cpu` to use a CPU.
The standalone launcher resolves `src` automatically. Once installed, the equivalent
entry points are `acrl-four-region` and `python -m acrl.experiments.four_region`.
Matplotlib is optional with `--no-plots`. Existing output directories are refused
to prevent mixing runs; choose a different name for each new run.

Training at the published iteration budget:

```powershell
python run_four_region.py train --config configs/four_region.json --policy-kind conditioned_rbf --no-relative-multipliers --no-persistence-baseline --output outputs/reference_attempt
```

This uses the original affine reconstruction and 1,000,000 rollouts of 20
transitions, for 20,000,000 training transitions.
Use `evaluate` separately to run the long evaluation.
The numerical hyperparameters alone do not guarantee convergence with our
reconstructed policy and estimator.

Evaluate a saved policy with the published trajectory count and duration:

```powershell
python run_four_region.py evaluate --checkpoint outputs/reference_attempt/checkpoint.pt --output outputs/reference_evaluation --steps 200000 --runs 100
```

Resume a shorter or interrupted training run into a new directory:

```powershell
python run_four_region.py train --resume outputs/first_run/checkpoint.pt --output outputs/continued --iterations 1000000
```

`--iterations` is the target **total** optimizer update count. Pass `--resume`
on its own to load the configuration from the checkpoint. Checkpoints are saved
every 10,000 updates by default and at successful completion, with atomic
replacement. They save the policy, optimizer, transition count and rollout RNG
state. An interruption can lose work since the last checkpoint. CSV logs for
resumed runs contain only new updates.

## CUDA and batched training

On a node with CUDA-enabled PyTorch and a visible NVIDIA GPU, run a short job to
measure throughput on that hardware:

```bash
python run_four_region.py train --config configs/mlp_h200.json --batch-size 64 --iterations 100 --output outputs/mlp_h200_cuda_smoke
```

The defaults are `--device cuda` and `batch_size: 1`. Fresh CPU runs with an
RBF policy and batch size 1 use a NumPy collector that folds the fixed
multipliers into the RBF weights once per rollout. PyTorch computes the
gradient and optimizer update. Other fresh runs collect with PyTorch tensors.
The collector is recorded in provenance and kept on same-device, same-batch
resumes, including resumes of older CPU checkpoints.

Each batch draws independent initial positions, multiplier vectors and action noise.
Multipliers stay fixed within each rollout. One REINFORCE update averages the
loss over all batch members and time steps. Report the batch size with results
because it changes the gradient estimate and each update collects
`batch_size × horizon` transitions. `training_summary.json` records actual
transition counts and throughput. To compare devices with the tensor backend,
run the same short job with `--device cpu` and a different output directory.

Use `--device cuda:N` to choose a specific visible GPU. Both `evaluate` and `run`
accept `--device`. The `run` command uses it for both phases. Evaluation batches independent
executions with separate dual states. Time steps are sequential in both phases.

To resume the existing MLP H200 checkpoint at 10,000 updates and collect 8 million
additional transitions (the original remaining transition budget) with batches of 64:

```bash
python run_four_region.py train --resume outputs/mlp_h200/checkpoint.pt --batch-size 64 --iterations 10625 --output outputs/mlp_h200_cuda_resumed
```

The resume command loads the policy and optimizer from the old checkpoint. With
this batch size, 625 new optimizer updates collect as many transitions as 40,000
single-rollout updates. For the original update count, use `--iterations 50000`.
Changing the rollout backend or device type initializes a fresh rollout RNG;
provenance records whether it was restored. For exact continuation, use the
same device, batch size and software environment.

For sweeps, use a common JSON config and override `--horizon`, `--seed`,
`--batch-size`, and `--iterations` on `train` or `run`. The resolved settings
are written to each run directory. `--checkpoint-every` and `--log-every`
set the intervals in optimizer updates for both fresh runs and resumes.
Use `evaluate --seed` to control evaluation randomness separately.

`--priority-sampling-fraction 0.5` selects a sampling variant. Half of the
rollouts in expectation keep one multiplier drawn from the usual uniform
range, with its region selected uniformly. The other components are zero.
The remaining rollouts use the original independent uniform draw. The
reference value is `0.0`. Use the same horizon, batch size, update count, and
evaluation settings when comparing the two samplers.

## Persistence baseline

Fresh runs use the persistence baseline by default. It subtracts
`(T - t) * r_lambda(s_t)` from the return-to-go at step `t` (indexed from zero).
This is the return from maintaining the current occupancy over the rest of the
rollout. The pre-action reward, fixed horizon and fixed multipliers make the
baseline independent of the sampled action. Use `--no-persistence-baseline`
to run the same experiment with the original return-to-go estimator. A resume
uses the estimator recorded in the checkpoint. Checkpoints saved before the
option existed use the original estimator.

## Multiplier conditioning

New runs divide the policy's multiplier input by its largest component. The
all-zero vector stays zero. This encodes the relative priorities because a
common positive rescaling preserves the Lagrangian maximizers when `r0 = 0`.
Training rewards and execution-time dual updates use the raw multipliers.
Use `--no-relative-multipliers` or set `relative_multipliers` to `false` in the
JSON config to select the previous behavior. Checkpoints retain their mode
for evaluation and resumption. Older checkpoints use absolute conditioning.

`nonlinear_rbf` is the default for new runs. It adds 16 normalized Gaussian
features centered at the corners of the four-dimensional unit cube. The
bandwidth is 0.5 in normalized coordinates. Each feature modulates a field
of spatial RBFs. The nonlinear weights start at zero and the affine weights
use the original initialization. In absolute mode, it divides the multipliers
by `max(multiplier_upper, max(lambda))`. The affine RBF and MLP divide by the
fixed training upper bound in absolute mode.

Use the affine RBF for a direct H60 comparison with the earlier seed-17 run.

```bash
python run_four_region.py run --config configs/four_region.json --device cpu --batch-size 1 --policy-kind conditioned_rbf --horizon 60 --iterations 250000 --seed 17 --priority-sampling-fraction 0.5 --checkpoint-every 5000 --eval-steps 200000 --eval-runs 10 --output outputs/rbf_h60_relative_priority50_s17_250k
```

Compare the per-run quotas and use `probe` to check the response to fixed
multipliers. Resuming a run restores the architecture saved in its checkpoint.

## Fixed-multiplier diagnostic

```bash
python run_four_region.py probe --checkpoint outputs/reference_attempt/checkpoint.pt --device cpu --output outputs/reference_probe.json
```

The probe holds multipliers constant for each trajectory. It reports occupancy
and the fraction of trajectories visiting each region at zero multipliers,
each single-region priority, and the joint blue and green priority from Fig. 5.
All cases share initial positions and action noise within each run. The
default is 128 trajectories of 2,000 steps per multiplier vector. Use
`evaluate` to measure quotas under online dual dynamics.

## Published parameters and reconstruction choices

| Item | Implementation | Source/status |
| --- | --- | --- |
| Position domain | `[0,10] x [0,10]` | Section IV |
| Interior dynamics | `s_next = s + 0.05 * action` | Section IV |
| Objective reward | Zero | Section IV |
| Constraint rewards | Indicator of current/pre-action position in each circle | Paper reward convention |
| Targets | Red 0.20, blue 0.15, green 0.10, orange 0.05 | Section IV |
| Circle centers | `(2.5,7.5), (7.5,7.5), (2.5,2.5), (7.5,2.5)` | Inferred from Figure 5, not numerical text |
| Circle radius | 2.0, inclusive boundary | Radius inferred from Figure 5; boundary convention chosen |
| Policy | Diagonal Gaussian with fixed standard deviation 1 per axis | Gaussian specified; covariance chosen |
| Spatial kernels | Centers every 1 unit, bandwidth 1 | Spacing/bandwidth from Section IV |
| Multiplier conditioning | Relative priorities with affine and Gaussian features for spatial kernels | Reconstruction choice |
| Training multipliers | Independent uniform components in `[0,5)` | Chosen; no dual dynamics during training |
| Initial positions | Uniform over the square, reset each rollout/run | Chosen |
| Boundaries | Clip positions to the square; retain sampled unbounded actions | Chosen; no interior walls |
| Rollout length | 20 | Section IV |
| Policy updates | REINFORCE reward-to-go, SGD step 0.001, 1,000,000 updates | Gradient/step/budget published; exact estimator and scaling reconstructed |
| Dual dynamics | Step 0.01, epoch length 1, initial multipliers zero | Section IV / Algorithm 2 |
| Evaluation | 100 stochastic executions, 200,000 steps each | Section IV |

There is no reward shaping, goal-directed initialization, learned value baseline,
entropy bonus, discounting, action squashing or upper clipping of dual variables.
Short-horizon score-function gradients with sparse occupancy rewards can be noisy.
The implementation minimizes the **mean** score-function loss across the rollout;
the paper does not specify this estimator normalization. Changing horizon therefore
also changes the relationship between the update and the total-return objective.

The affine mean (`conditioned_rbf`) is

`mu(s, lambda) = sum_j phi_j(s) * (w_j0 + sum_i input_i(lambda) * w_ji)`

where `phi_j(s) = exp(-||s-center_j||^2 / (2*bandwidth^2))`. The 121 spatial
centers and five conditioning features give 1,210 trained scalar weights.
Initial weights are zero-mean Gaussian with standard deviation 0.01. The
default nonlinear model adds the 16 Gaussian features for a total of 5,082
weights at the same spatial resolution.

Set `policy_kind` to `mlp` in a copied JSON config for an explicit alternative
architecture. It also normalizes positions by the domain size.
Set `optimizer` to `adam` only for an explicitly labeled optimization
variant; defaults use SGD. Configuration files reject unknown fields.

## Outputs and interpretation

Training directory:

- `config.json`: resolved settings, including command-line iteration overrides.
- `provenance.json`: software versions, source checkpoint and reconstruction assumptions.
- `training.csv`: sampled training diagnostics; each row is one rollout, not a running average.
- `checkpoint.pt`: final/latest periodic policy, optimizer and RNG states.
- `training_summary.json`: update/transition counts, device, batch size, elapsed time and transition throughput.

Evaluation directory:

- `summary.json`: final occupancy per region **and per run**, simultaneous quota
  success fraction, deficits, outside-region time, movement, boundary clipping,
  maximum multipliers and fraction of steps outside the training multiplier box.
- `evaluation.npz`: cumulative occupancy curves for all runs, full position/dual
  traces for the first run, first-run time-average duals, and pooled occupancy counts.
- `figure5_policy_occupancy.png` / `.pdf`: policy fields at `[5,0,0,0]` and `[0,5,5,0]`,
  plus the occupancy histogram pooled over all evaluation runs. These lambda slices
  match the paper even if the configured training box changes; check coverage.
- `figure6_duals_quotas.png` / `.pdf`: first-run dual averages, instantaneous duals
  over the final 10,000 steps, mean occupancy with min/max envelope and quota lines.
- `config.json` and `source.json`: training configuration and source checkpoint.
  Effective evaluation length, run count and seed overrides are in `summary.json`.

Occupancy statistics use every pre-action state, even when curves are recorded only
every 100 steps. The final incomplete interval is included. No warm-up is discarded.
The evaluation horizon does not terminate the continuing task or flush a partial
dual epoch. `first_duals[t]` is the multiplier after `t` transitions; the running
dual average at step `t` averages `first_duals[0:t]`, the values used for actions.

Runs share trained weights but have independent random initial positions and action
draws. Their spread measures execution variability for **one trained policy**.
Repeat training with multiple seeds to assess training variability. The shaded
min/max envelope is not a confidence interval. Quota success is an empirical
finite-time test, not proof of asymptotic feasibility. A short run can legitimately
have zero simultaneous successes.

The histogram includes all runs (the paper shows one occupation measure without
fully specifying its aggregation). Policy arrows show mean actions, whereas
evaluation samples actions. The environment reports raw signals and supports
batched transitions, so future RCRL variants can use the same dynamics and metrics.

## Validation

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m unittest discover -s tests -v
```

Tests cover geometry, pre-action reward timing, boundary handling, batched dynamics,
dual/occupancy accounting, finite recording intervals, evaluation without parameter
updates, and bit-for-bit resumed training on this software stack. Short end-to-end
checks validate files and plots; they do not establish reproduction of Figures 5–6.
