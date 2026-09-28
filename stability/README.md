# Linear-stability utilities

The installed commands `kh-stability-inductionless` and `kh-stability-inductive` solve
the modal eigenvalue problems associated with the paper. Both write a compact CSV with
the dominant phase speed and temporal growth rate at each wavenumber. Pass
`--save-full-spectrum` when the complete dense spectrum is required.

The inductive command implements the paper's localised, zero-net-current profile and
allows the shear-layer and current-deposition positions to be varied independently.
Wavenumber limits supplied with `--k-min` and `--k-max` are expressed as `k*delta`.
Use `kh-stability-plot` with one or more summary CSV files to compare their growth-rate
curves.
