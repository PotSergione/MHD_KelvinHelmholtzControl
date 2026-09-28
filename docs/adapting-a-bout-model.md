# Adapting a BOUT++ model

Use `examples/minimal` as the template.

1. Add an output monitor at the desired control cadence.
2. Gather only the fields required by the controller.
3. On rank 0, publish those fields with `write_binary_atomic`.
4. Call `announce_ready` after every observation is complete.
5. Read the expected action components with `read_action` and apply suitable bounds.
6. Broadcast any derived control state that must be identical on all ranks.
7. Declare the matching `ObservationSpec` objects in Python.
8. Create a new run directory for every independent process or episode.

Keep physical parameterisation, reward design, observation preprocessing, and termination
logic outside the generic launcher. A Gymnasium environment can subclass `BoutGymEnv` or
use `BoutProcess` directly, as the paper examples do.
