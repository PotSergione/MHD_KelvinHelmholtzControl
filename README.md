# MHD_KelvinHelmholtzControl

This repository accompanies *Reinforcement Learning Control of the Kelvin-Helmholtz
Instability Across Inductionless and Inductive MHD Regimes*. The study asks how the
magnetic response of a conducting fluid determines where and when to apply a field to
suppress a shear-layer instability.

In the **inductionless** model, the controller varies the amplitude of an imposed
Helmholtz-coil field. In the **inductive** model, it observes vorticity probes and
chooses where and when to inject current so that magnetic tension can develop at the
shear layer. The repository includes both BOUT++ models, the Python controllers,
Dedalus linear-stability calculations and the launchers for training and evaluation.
Checkpoints, trajectories and figures are generated locally under the Git-ignored
`runs/` directory. See the [paper-to-code map](docs/paper-code-map.md) for the
implementation of each part of the study.

![Inductive Kelvin–Helmholtz simulation with the current-injection intensity plotted over time](docs/media/inductive-control.gif)

In this inductive run, the policy applies current early and then switches it off.
The lower panel shows the injection intensity as the fields evolve above.

## Reproduce the control experiments

### 1. Install the dependencies and build the models

Start at the repository root with Python 3.10 or later, a C++ compiler, CMake and an
MPI-enabled BOUT++ installation accessible to CMake. The campaign used a CPU build of
BOUT++ `5.1.2.dev73+g9b6ce3ac6` with FFTW, NetCDF and PVODE. The inductionless model
also requires the Boost.Math headers. See the [installation guide](docs/installation.md)
for CMake configuration and [Conda environments](environments/) for an alternative
Python setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[rl]'

cmake -S examples/kelvin_helmholtz/inductionless -B build/kh-inductionless
cmake --build build/kh-inductionless
cmake -S examples/kelvin_helmholtz/inductive -B build/kh-inductive
cmake --build build/kh-inductive
```

### 2. Train and evaluate the three seeds

```bash
./launch_kh.sh
```

The launcher prints its campaign directory (`runs/kh-*`). It trains each regime with
PPO seeds 101, 202 and 303, using ten parallel environments per policy. It then
evaluates each of the six checkpoints on the same 30 test conditions, giving 180
evaluations. At test time the initial perturbation amplitude is fixed at ε = 0.005.
Each shear-layer position (0.4, 0.5 and 0.6) has ten phase draws. The training seeds
vary both network initialisation and training randomness, including the draws of
training conditions. The test conditions are matched across seeds.

| Regime | Training grid | Evaluation grids | Training steps per policy |
| --- | --- | --- | ---: |
| Inductionless | 128 × 64 | 192 × 96 (three seeds)<br>**512 × 256** (paper’s seed-101 PPO–PID comparison, step 3) | 100,000 |
| Inductive | 256 × 128 | 512 × 256 (three seeds) | 70,000 |

In the inductive fine-grid evaluation at magnetic Reynolds number 100, all three
policies placed the active current at the shear layer and switched it off after four
or five control intervals. The sampled perturbation amplitude stayed below 0.01 in
all 90 evaluations. The inductionless policies showed greater seed sensitivity:
seeds 101, 202 and 303 kept the perturbation below 0.02 in 30, 20 and 26 of their
30 cases, respectively.

### 3. Reproduce the paired inductionless comparison and Figure 2

Set `campaign` to the directory printed in step 2. Once the inductionless seed-101
checkpoint exists, the comparison can run independently of the rest of the campaign.

```bash
campaign=runs/kh-REPLACE-WITH-YOUR-RUN
./test_inductionless_512.sh "$campaign/inductionless/seed-101/model/ppo_inductionless.zip"
```

This launcher runs the comparison at the **512 × 256** resolution used in Figure 2.
To evaluate only PPO at this resolution, append `--ppo-only` to the command above.
It draws 30 initial conditions with ε in [0.001, 0.01], shear position in [0.4, 0.6]
and phase in [π/2, 3π/2], and checks that both controllers receive identical inputs
within each pair. Both controllers kept the perturbation below 0.02 in all 30 cases.
PPO reached a lower peak field in every pair and a lower time-averaged perturbation
amplitude in 23 of 30.

The launcher prints a separate results directory under `runs/inductionless-512x256-*`.
It contains `figure-2.pdf`, a 1200 dpi `figure-2.png` and the plotted values in
`figure-2.csv`. Figure 2 shows the interaction parameter and the squared spatial
L² norm of the Lorentz-force curl. Black denotes PPO and orange denotes PID.
The [campaign guide](examples/kelvin_helmholtz/README.md) describes the sampling
distributions and the paired bootstrap intervals shown in the figure.

### Inspect a run

Each campaign records its test conditions in `cases.tsv`. In the three-seed campaign,
look under `<regime>/seed-<seed>/test/case-*/episode-*/`. In the paired comparison,
look under `case-*/ppo/episode-*/` or `case-*/pid/episode-*/`.

| File | Contents |
| --- | --- |
| `BOUT.inp` | Exact simulator input, including the realised initial conditions. |
| `run.json` | Grid, evaluation seed, controller, PPO checkpoint checksum where applicable, code and BOUT++ revisions, and termination reason. |
| `trajectory.csv` | Initial observation and subsequent actions, action times, observation times and probe amplitudes. |
| `applied_control.csv` | Inductionless field amplitude at each solver output, including ramps between decisions. The paired comparison also records the Lorentz-curl diagnostic. |
| `evaluation.png` | Probe amplitude over time and final vorticity field. |

Training retains checkpoints, monitor logs, TensorBoard events and episode inputs.
The campaign disables NetCDF field histories and restart dumps. The binary observation
buffers hold the latest fields and are overwritten during each episode.

## Linear stability calculations

Install the stability dependencies and run the Dedalus commands independently of PPO.

```bash
python -m pip install -e '.[stability]'
kh-stability-inductionless --re 1000 --ha 100 --delta 0.05 --output runs/stability
kh-stability-inductive --re 1000 --rem 100 --alfven-squared 3 \
  --shear-position 0.5 --current-position 0.5 --output runs/stability
kh-stability-plot runs/stability/*_summary.csv --output runs/stability/growth-rates.png
```

## Use the controller interface with another model

At each control point, BOUT++ rank 0 writes observations and reads the next Python
action from standard input. The action is broadcast to the other MPI ranks before
integration resumes. A minimal example exercises this protocol with a short episode.

```bash
cmake -S examples/minimal -B build/minimal
cmake --build build/minimal
bout-control-run --executable build/minimal/BOUT_controlled_decay \
  --input examples/minimal/BOUT.inp --shape 16,1,16 --steps 5
```

Add `--nproc 2` to run on two MPI ranks. See the [control protocol](docs/control-protocol.md)
and [guide to adapting a BOUT++ model](docs/adapting-a-bout-model.md).

## Tests and citation

The Python tests exercise the protocol with a lightweight simulator.

```bash
python -m pip install -e '.[dev]'
pytest
```

Please cite the accompanying study when using this work. Citation metadata is in
[CITATION.cff](CITATION.cff).
