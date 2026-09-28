# Installation

## System software

The controlled examples require BOUT++ built with MPI support, an MPI launcher, a C++
compiler, and CMake. Ensure that CMake can locate BOUT++ either through its installation
prefix or `bout++_DIR`.

```bash
cmake -S . -B build -Dbout++_DIR=/path/to/bout++/lib/cmake/bout++
cmake --build build
```

The examples can also be configured independently, as shown in their READMEs.

## Python core

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install `.[rl]` for the Gymnasium environments and training commands, `.[stability]`
for Dedalus analysis, and `.[dev]` for tests and linting. Equivalent Conda environment
files are under `environments/`.
