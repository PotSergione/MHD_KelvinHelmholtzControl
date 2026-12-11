# Kelvin-Helmholtz control examples

These examples implement the two control problems in the accompanying paper. The
inductionless case controls the amplitude of an externally imposed Helmholtz-coil field.
The inductive case controls the position and intensity of a localised current source.

Both environments use the reusable `BoutProcess` interface and create a fresh directory
for every episode. Build products, episode output, logs, and trained policies remain under
ignored local directories.

## Three-seed campaign

From a shell with the RL environment active, build both executables at the paths in the
case READMEs and run `./launch_kh.sh` from the repository root. Set `PYTHON` to select
a specific interpreter. Each launch creates a fresh, ignored `runs/kh-*` directory.
The campaign was checked with a CPU build of BOUT++ `5.1.2.dev73+g9b6ce3ac6` with
FFTW, NetCDF and PVODE enabled, and Boost.Math headers for the inductionless executable.

The launcher trains both policies with seeds 101, 202 and 303. Each inductionless training
episode draws ε uniformly from [0.001, 0.01], shear position uniformly from [0.4, 0.6],
and phase uniformly from [π/2, 3π/2]. Inductive training uses ε = 0.005.
Training copies disable NetCDF histories and restart dumps. Each seed directory contains
its checkpoint, TensorBoard events, monitor logs, episode inputs and training log.

All six policies then run the same 30 initial conditions at ε = 0.005 with deterministic actions.
Each shear position (0.4, 0.5, 0.6) has ten phase draws from the environment's uniform
distribution on [π/2, 3π/2]. The campaign records the test seeds in `cases.tsv` and the
realised phases in the episode records. The inductionless mesh increases from 128 × 64
to 192 × 96 and the inductive mesh from 256 × 128 to 512 × 256. With the fixed RK4 step,
an inductionless verification run on 256 × 128 produced nonfinite values.

Under each seed's `test/case-*/episode-*/`, `evaluation.png` shows the probe amplitude
and final vorticity alongside the usual scalar records. Failed evaluations are listed
in `failed-evaluations.txt` and cause a nonzero exit after the remaining cases finish.

## Paired inductionless test at 512 × 256

Run `./test_inductionless_512.sh PATH/TO/ppo_inductionless.zip` from the repository root.
The launcher alternates deterministic PPO and the repository's tuned PID on 30 matched
cases, sequentially on one MPI rank. Append `--ppo-only` to run just the policy.
Both controllers use the pilot's internal RK4 step of 0.00125 and the original control
interval of 0.1. Case seeds 20001–20030 give independent uniform draws of ε, shear
position and phase over the inductionless training ranges above.

Each launch creates a fresh directory under `runs/` with the checkpoint and a
`cases.tsv` manifest. Each controller has its own episode folder per case containing
the realised input, metadata, trajectory, applied-control trace and plot. The launcher
checks that the two realised inputs in each pair are byte-identical.

At each solver output, `applied_control.csv` includes the instantaneous interaction
parameter `12 * applied_amplitude²` and the spatial L² norm of `curlJB` (the curl of
J × B). The norm uses the physical x-z cells weighted by dx dz. The corresponding term
in the vorticity equation is 12 times this curl. After all pairs finish, the launcher
saves `figure-2.pdf`, `figure-2.png` and `figure-2.csv` in the run root. The two
panels show the interaction parameter (left) and the squared spatial L² norm of the
Lorentz-force curl (right). The plotter squares the recorded norm for each trajectory
before computing the medians and pointwise 90% percentile bootstrap intervals (2,000 paired
case resamples, seed 0). After either controller ends a case, that pair drops out of
subsequent times. The CSV records the contributing pair count at every time.
