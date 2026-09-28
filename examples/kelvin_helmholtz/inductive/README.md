# Inductive Kelvin-Helmholtz control

This example evolves two-dimensional incompressible visco-resistive MHD. The action is
`MultiDiscrete([3,2])`: the first component selects a current position from
`{0.4, 0.5, 0.6}` and the second selects off/on intensity. The policy observes a
single-channel `12 x 16` array of vorticity probes.

```bash
cmake -S examples/kelvin_helmholtz/inductive -B build/kh-inductive
cmake --build build/kh-inductive
python examples/kelvin_helmholtz/inductive/train.py \
  --executable build/kh-inductive/BOUT_KH_inductive
```

Use `evaluate.py --help` to run a user-supplied policy checkpoint.
