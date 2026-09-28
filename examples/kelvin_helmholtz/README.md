# Kelvin-Helmholtz control examples

These examples implement the two control problems in the accompanying paper. The
inductionless case controls the amplitude of an externally imposed Helmholtz-coil field.
The inductive case controls the position and intensity of a localised current source.

Both environments use the reusable `BoutProcess` interface and create a fresh directory
for every episode. Build products, episode output, logs, and trained policies remain under
ignored local directories.
