# Paper-to-code map

| Paper component | Repository location |
|---|---|
| BOUT++–Python control loop | `src/bout_control/` and `include/bout_control/` |
| Inductionless governing model and coil actuation | `examples/kelvin_helmholtz/inductionless/` |
| Inductionless MLP policy and PID baseline | `inductionless/train.py`, `inductionless/pid.py` |
| Inductive visco-resistive model and current actuator | `examples/kelvin_helmholtz/inductive/` |
| Inductive CNN policy | `inductive/train.py` |
| Inductionless modal stability | `bout_control.stability.inductionless` |
| Inductive localised-profile stability | `bout_control.stability.inductive` |

The BOUT++ input files provide the paper case defaults. Command-line options and
environment constructors expose paths, MPI ranks, output locations, and selected physical
parameters for new experiments.
