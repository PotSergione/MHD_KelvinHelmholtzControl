# Minimal controlled BOUT++ model

This example evolves a diffusing scalar field with a controller-selected linear damping
coefficient. Every ten output intervals, rank 0 gathers the field, atomically publishes it
as `observation.bin`, announces `BOUT_CONTROL_READY`, reads one scalar action, and
broadcasts that action to all ranks.

Build and run it with the commands in the repository README. The example is intentionally
small so it can also serve as the starting point for a new controlled BOUT++ model.
