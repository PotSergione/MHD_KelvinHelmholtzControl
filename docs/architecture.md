# Architecture

BOUT-Control separates process management from problem-specific control logic.

1. `BoutProcess` launches a BOUT++ executable directly or through `mpiexec`.
2. Each episode receives an isolated run directory containing its own `BOUT.inp`.
3. At a control point, all simulation ranks participate in field gathers and barriers.
4. Rank 0 atomically publishes binary observation files and writes a ready marker.
5. Python reads the declared arrays and supplies the next action through standard input.
6. Rank 0 broadcasts the action to every simulation rank before integration continues.

The Python package does not join the simulation's MPI communicator. This keeps controller
dependencies independent of the MPI implementation linked to BOUT++ while still allowing
the simulation itself to use any requested number of ranks.

The reusable layer knows nothing about Gymnasium, rewards, or the KH equations. Those
concerns belong to the environments under `examples/`.
