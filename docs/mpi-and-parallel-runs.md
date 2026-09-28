# MPI and parallel runs

Set `nproc` on `BoutProcess` or pass `--nproc` to `bout-control-run`. For more than one
rank, the launcher uses the supplied `mpiexec` path or searches for `mpiexec` and
`mpirun` on `PATH`.

Each independently controlled simulation must use its own run directory. This is
particularly important for vectorised reinforcement-learning environments because rank 0
of every simulation writes files with the same protocol filenames.

On clusters, activate the software environment and load the site-provided MPI/BOUT++
modules before starting Python. Avoid mixing an MPI launcher from one distribution with a
BOUT++ executable linked against another. The launcher accepts an explicit `mpiexec` path
when the correct command is not first on `PATH`.
