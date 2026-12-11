# BOUT-Control

BOUT-Control provides a reusable interface for closed-loop control of MPI-backed
[BOUT++](https://boutproject.github.io/) simulations from Python. It accompanies the paper
*Reinforcement Learning Control of the Kelvin-Helmholtz Instability Across Inductionless
and Inductive MHD Regimes*.

The repository contains a process runner and control protocol, a minimal controlled BOUT++
model, the inductionless and inductive Kelvin-Helmholtz examples used in the paper, and
Dedalus command-line tools for the corresponding linear-stability calculations. Python
controllers can be reinforcement-learning policies, classical controllers, or arbitrary
user-defined functions.

## Architecture

At a control point, BOUT++ rank 0 writes the requested observations, announces that they
are ready, and reads the next action from standard input. The action is broadcast to the
remaining MPI ranks before integration resumes. The Python runner owns the process,
enforces timeouts, reads observations, sends actions, and manages the run directory.

```text
Python controller -> BOUT++ rank 0 -> MPI broadcast -> BOUT++ simulation
                  <- observation files <- MPI gather <-
```

See [docs/control-protocol.md](docs/control-protocol.md) for the protocol contract and
[docs/adapting-a-bout-model.md](docs/adapting-a-bout-model.md) for an extension guide.

## Installation

BOUT++, CMake, and an MPI implementation must be installed separately. Install the Python
core in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Optional components are installed with extras:

```bash
python -m pip install -e '.[rl]'
python -m pip install -e '.[stability]'
python -m pip install -e '.[dev]'
```

Conda environment specifications are also provided under `environments/`. More detailed
instructions are in [docs/installation.md](docs/installation.md).

## Minimal example

Build the example:

```bash
cmake -S examples/minimal -B build/minimal
cmake --build build/minimal
```

Run a short closed-loop episode:

```bash
bout-control-run \
  --executable build/minimal/BOUT_controlled_decay \
  --input examples/minimal/BOUT.inp \
  --shape 16,1,16 \
  --steps 5
```

Add `--nproc 2` to launch the BOUT++ executable under MPI.

## Paper examples

The two paper cases are under `examples/kelvin_helmholtz/`:

- `inductionless`: scalar control of the externally imposed Helmholtz-coil field.
- `inductive`: position and intensity control of a localised, zero-net-current actuator.

Each example contains its BOUT++ model, input file, Gymnasium environment, training and
evaluation commands, and a case-specific README.

After building both examples and activating the RL environment, run these launchers from
the repository root:

- `./launch_kh.sh` trains three seeds per regime and evaluates each checkpoint on 30 cases.
- `./test_inductionless_512.sh "$campaign/inductionless/seed-101/model/ppo_inductionless.zip"`
  compares seed 101 with PID on 30 matched cases at 512 × 256 and generates Figure 2.
  Set `campaign` to the directory printed by the first launcher, or supply the path to
  an existing checkpoint.

The [campaign guide](examples/kelvin_helmholtz/README.md) describes the grids, initial
conditions, output files and figure statistics.

### Evaluation records

Each `evaluate.py` writes a unique `episode-*` directory under `runs/inductionless` or
`runs/inductive`. Use `--runs-root` to choose a different parent directory. The evaluator
prints the path as `run_directory=...`. Rebuild the simulator to pick up the evaluation
output support.

- `run.json` records the evaluation seed, controller and policy checksum, code and
  BOUT++ versions, realised initial conditions, grid, and termination reason.
- `BOUT.inp` is the exact input passed to the simulator, including episode overrides.
- `trajectory.csv` starts with the initial observation. Each later row pairs the command
  issued at `action_time` with the returned probe amplitude at `time`, using the BOUT++
  monitor timestamps. A missing response after a simulator error leaves `time` blank.
  When a run reaches the final solver output, that observation is included.
- For inductionless evaluations, `applied_control.csv` records the applied amplitude at
  each solver output, including intermediate ramp samples. `run.json` reports the sum
  of squared amplitudes over those samples, with no time weighting.

Evaluations disable NetCDF field histories and restart dumps. The two binary observation
buffers are overwritten at each control point. The files above are sufficient to share
the scalar results.

## Stability commands

After installing the stability dependencies:

```bash
kh-stability-inductionless --re 1000 --ha 100 --delta 0.05 --output runs/stability
kh-stability-inductive --re 1000 --rem 100 --alfven-squared 3 \
  --shear-position 0.5 --current-position 0.5 --output runs/stability
kh-stability-plot runs/stability/*_summary.csv --output runs/stability/growth-rates.png
```

Use `--help` on either command for domain, resolution, wavenumber, and output options.

## Testing

```bash
pytest
```

The default suite tests the Python protocol with a lightweight fake simulator and does not
require BOUT++, MPI, PyTorch, or Dedalus.

## Citation

If this repository contributes to published work, cite the associated paper. Citation
metadata is provided in [`CITATION.cff`](CITATION.cff).
