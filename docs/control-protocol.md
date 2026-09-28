# Control protocol

A controlled model and `BoutProcess` follow this sequence at every control point:

1. Every BOUT++ rank reaches the output monitor.
2. Distributed fields are gathered and rank 0 writes each observation to a temporary file.
3. Rank 0 closes the file and atomically renames it to its advertised filename.
4. Rank 0 writes `BOUT_CONTROL_READY step=<n> time=<t>` to standard output and flushes.
5. Python reads each file according to its `ObservationSpec`.
6. Python writes one finite floating-point action component per line to standard input.
7. Rank 0 reads the action and broadcasts it to the other ranks.
8. Integration resumes.

For compatibility with the paper models, `BoutProcess` also recognises output lines
containing `INPUT`. New models should use the explicit marker supplied by
`bout_control/control_interface.hxx`.

Observation files use native NumPy-compatible binary values. The dtype and complete array
shape form part of the protocol and are validated before data are returned to a controller.
The controller raises an exception on a missing file, incorrect byte count, timeout, or
unexpected process exit, including the tail of simulator output where relevant.
