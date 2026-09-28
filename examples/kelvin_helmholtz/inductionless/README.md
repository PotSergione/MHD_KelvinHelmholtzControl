# Inductionless Kelvin-Helmholtz control

The BOUT++ model evolves the vorticity equation in the inductionless limit. A scalar
action in `[0,1]` controls the amplitude of the Helmholtz-coil magnetic field. The
environment observes 96 vorticity probes together with the previous action, transverse
velocity amplitude, and estimated growth feature.

```bash
cmake -S examples/kelvin_helmholtz/inductionless -B build/kh-inductionless
cmake --build build/kh-inductionless
python examples/kelvin_helmholtz/inductionless/train.py \
  --executable build/kh-inductionless/BOUT_KH_inductionless
```

Evaluate either a trained PPO policy or the retained PID baseline with `evaluate.py
--help`.
