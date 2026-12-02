# ACRL implementation

A compact PyTorch implementation of the core of **State Augmented Constrained
Reinforcement Learning**, Calvo-Fullana et al., arXiv:2102.11941v2, Algorithms 1–2.
The four-region experiment is implemented with explicit reconstruction choices;
the three-state experiment remains a placeholder. Numerical results and theoretical
guarantees of the paper have not yet been reproduced.

## Four-region experiment

See [the experiment guide](docs/four_region.md) for assumptions, outputs and long runs.
From this directory, a short training/evaluation run with plots is:

```powershell
python run_four_region.py run --config configs/four_region.json --output outputs/first_run --iterations 2000 --eval-steps 5000 --eval-runs 5
```

The launcher works directly from the checkout, without setting `PYTHONPATH`.
Plotting requires Matplotlib; `python -m pip install -e ".[experiments]"` installs
the package and plotting dependency. Output directories must be new.
Short runs check the pipeline and do not establish quota satisfaction.
The runner uses CUDA for training and evaluation by default. Pass `--device cpu`
to run on a CPU.
Set `--batch-size` to collect multiple training rollouts per optimizer update.
New runs default to nonlinear RBF conditioning on relative multipliers and use
the persistence baseline.
CPU runs with an RBF policy and batch size 1 use the fast NumPy collector.
See [CUDA and batched training](docs/four_region.md#cuda-and-batched-training) for
throughput checks and checkpoint migration.

## Setup and checks

From this directory, install into your chosen environment:

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

Tests can also run without installation:

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m unittest discover -s tests -v
```

The core requires NumPy and PyTorch; Gym, TensorFlow, Ray and safe-control-gym are
not dependencies. CPU execution is sufficient for the unit checks.

## Algorithm contract

The environment returns a scalar objective reward `r0` and a vector of constraint
rewards `r`. Targets `c` are **lower bounds**, not upper bounds on costs.
For monitoring, each component of `r` is the occupancy indicator of its region.
Use the pre-action state consistently when reproducing the paper.

During training, sample nonnegative multipliers and keep them fixed throughout a
rollout. Optimize the policy conditioned on `(observation, multipliers)` with

`r_lambda = r0 + sum(lambda * (r - c))`.

`ReinforceTrainer` uses score-function REINFORCE with reward-to-go. Its defaults
are undiscounted rewards, no entropy regularization, and no gradient clipping.
Finite rollouts with zero continuation are a practical approximation to the
paper's long-run average-reward subproblem, not an exact average-reward solver.
The implementation has no value baseline yet. Short rollouts and sparse region
rewards may require careful sampling and variance reduction in the experiments.
Each trajectory must be collected from the current policy and used on-policy.

During execution, freeze policy parameters and update the dual state every `T0`
transitions:

`lambda_next = maximum(0, lambda + eta * (c - mean_epoch(r)))`.

`DualController` uses the complete epoch mean, including the `1 / T0` factor.
It does not clip multipliers to an upper limit or flush incomplete epochs.
`state_dict()` preserves partial epochs for resumable execution.
Environment resets do not implicitly reset the controller. Reset it explicitly
for a new independent evaluation run.

## Minimal composition

The following illustrates composition with a user-supplied continuous environment
implementing `Environment`. It is not a reference experiment.

```python
import torch
from acrl import (
    ACRLController, DualController, GaussianPolicy, ReinforceTrainer,
    UniformMultiplierSampler, collect_trajectory, seed_everything,
)

seed_everything(7)
targets = (0.20, 0.15, 0.10, 0.05)
policy = GaussianPolicy(observation_dim=2, num_constraints=4, action_dim=2)
optimizer = torch.optim.SGD(policy.parameters(), lr=0.001)
trainer = ReinforceTrainer(policy, optimizer, targets)
sampler = UniformMultiplierSampler([0.0] * 4, [5.0] * 4, seed=7)

# env is supplied by the experiment; bounds [0,5] are illustrative, not published settings.
observation, _ = env.reset(seed=7)
trajectory = collect_trajectory(env, policy, observation, sampler.sample(), horizon=20)
metrics = trainer.update(trajectory)

policy.eval()
controller = ACRLController(policy, DualController(targets, learning_rate=0.01, epoch_length=1))
observation, _ = env.reset(seed=8)
action = controller.act(observation)  # Stochastic execution is the default.
result = env.step(action)
controller.observe(result.constraint_rewards)
```

Move the policy to its device/dtype **before** constructing the optimizer and trainer.
The provided policies have no dropout or batch normalization. Custom policies
must preserve consistent action distributions between collection and optimization;
call `eval()` for execution to freeze any training-dependent module behavior.

## Modules

| Module | Responsibility |
| --- | --- |
| `data.py` | Environment protocol, raw signals, ordered trajectories |
| `utils.py` | State augmentation, Lagrangian rewards, returns, global seeds |
| `policies.py` | Conditional Gaussian policy; MLP or explicit Gaussian RBF mean |
| `sampling.py` | Multiplier sampling and fixed-multiplier rollout collection |
| `training.py` | On-policy REINFORCE update and diagnostics |
| `dual.py` | Execution-time projected dual dynamics |
| `execution.py` | Frozen-parameter policy execution coupled to dual dynamics |
| `environments/` | Four circular regions with vectorized dynamics and raw occupancy rewards |
| `experiments/` | Four-region configuration, training, evaluation, plots; three-state placeholder |

RBF centers and bandwidths are explicit inputs. For a six-dimensional augmented
state, a full Cartesian kernel grid may be prohibitively large. The MLP is a
convenient alternative, not a reproduction of the paper's kernel parameterization.
Gaussian actions are unsquashed; bounds or transformations must be specified by
the experiment. If the environment clips actions, retain the original sampled
action in the trajectory for the score-function gradient.

The three-state reference needs a future categorical policy with valid actions;
the continuous Gaussian policy is not a discrete-action implementation.

## Preparing for RCRL

Physical observations, multipliers, objective rewards and individual constraint
rewards remain separate. `Trajectory.states` and `Trajectory.next_states` expose
transition pairs. Termination and time-limit truncation are separate flags; a
collection horizon does not silently create an environment termination.

Future RCRL critics can consume augmented observations through the shared utility,
while retaining their own signed safety signal `h` and learned multiplier network.
That multiplier network is distinct from ACRL's execution-time dual state.
No safety critic, replay buffer, SAC optimizer or RCRL guarantee is implemented here.

An eventual hybrid collecting trajectories with evolving multipliers must store
both current and successor multipliers in a separate transition/replay structure.
The fixed-multiplier `Trajectory` intentionally cannot represent that execution.
Similarly, a safety signal cannot be inferred by treating every missed room visit
as an immediate violation: the future task must define its temporal constraints.

Training-box bounds for multipliers, region coordinates, boundary behavior,
initial-state sampling, policy covariance, and the precise kernel arrangement
remain explicit decisions for reproduction. Do not silently clip execution
multipliers to the training box; measure out-of-distribution execution instead.

For reproducible runs, seed global generators, the environment, and the multiplier
sampler. The four-region runner saves policy, optimizer and RNG states at rollout
boundaries and supports exact training resumption in the same software environment.
Online dual-controller `state_dict()` also preserves partial epochs; the experiment
runner starts evaluation runs independently and does not resume partial evaluations.
