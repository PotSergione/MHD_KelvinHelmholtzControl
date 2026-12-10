"""Lifecycle management for an externally controlled BOUT++ process."""

from __future__ import annotations

import os
import queue
import shutil
import signal
import subprocess
import threading
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from .exceptions import ProtocolTimeout, SimulatorExited
from .protocol import ObservationSpec, encode_action


class BoutProcess:
    """Launch and control one BOUT++ process through the stream/file protocol."""

    def __init__(
        self,
        executable: str | Path | Sequence[str | Path],
        run_directory: str | Path,
        observations: Iterable[ObservationSpec],
        *,
        nproc: int = 1,
        mpiexec: str | Path | None = None,
        timeout: float = 120.0,
        ready_tokens: Sequence[str] = ("BOUT_CONTROL_READY", "INPUT"),
        environment: Mapping[str, str] | None = None,
        extra_arguments: Sequence[str] = (),
    ) -> None:
        if nproc < 1:
            raise ValueError("nproc must be at least one")
        if isinstance(executable, (str, Path)):
            self.executable = [str(Path(executable).expanduser().resolve())]
        else:
            self.executable = [str(item) for item in executable]
        self.run_directory = Path(run_directory).expanduser().resolve()
        self.observations = tuple(observations)
        self.nproc = nproc
        self.mpiexec = str(mpiexec) if mpiexec else None
        self.timeout = timeout
        self.ready_tokens = tuple(ready_tokens)
        self.environment = dict(environment or {})
        self.extra_arguments = tuple(extra_arguments)
        self.process: subprocess.Popen[str] | None = None
        self.last_ready_line: str | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._tail: deque[str] = deque(maxlen=50)
        self._reader: threading.Thread | None = None

    def _command(self) -> list[str]:
        command = [*self.executable, *self.extra_arguments, "-d", str(self.run_directory)]
        if self.nproc > 1:
            launcher = self.mpiexec or shutil.which("mpiexec") or shutil.which("mpirun")
            if launcher is None:
                raise FileNotFoundError("nproc > 1 requested but mpiexec/mpirun was not found")
            command = [launcher, "-n", str(self.nproc), *command]
        return command

    def start(self) -> dict[str, np.ndarray]:
        if self.process is not None:
            raise RuntimeError("The simulator has already been started")
        if not self.run_directory.is_dir():
            raise FileNotFoundError(self.run_directory)
        env = os.environ.copy()
        env.update(
            {
                "HDF5_USE_FILE_LOCKING": "FALSE",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                **self.environment,
            }
        )
        self.process = subprocess.Popen(
            self._command(),
            cwd=self.run_directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=env,
        )
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()
        self.wait_until_ready()
        return self.read_observations()

    def _read_output(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            self._tail.append(line.rstrip())
            self._lines.put(line)
        self._lines.put(None)

    def wait_until_ready(self) -> str:
        self.last_ready_line = None
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty as error:
                raise ProtocolTimeout(
                    f"No ready marker after {self.timeout:g} seconds.\n{self.output_tail}"
                ) from error
            if line is None:
                code = self.process.poll() if self.process is not None else None
                raise SimulatorExited(
                    f"Simulator exited with code {code} before the next handshake.\n"
                    f"{self.output_tail}"
                )
            if any(token in line for token in self.ready_tokens):
                self.last_ready_line = line.rstrip()
                return self.last_ready_line

    def read_observations(self) -> dict[str, np.ndarray]:
        return {spec.name: spec.read(self.run_directory) for spec in self.observations}

    def send_action(self, action: float | Iterable[float] | np.ndarray) -> None:
        if self.process is None or self.process.stdin is None or self.process.poll() is not None:
            raise SimulatorExited("Cannot send an action because the simulator is not running")
        try:
            self.process.stdin.write(encode_action(action))
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise SimulatorExited(
                f"Simulator closed its input pipe.\n{self.output_tail}"
            ) from error

    def step(self, action: float | Iterable[float] | np.ndarray) -> dict[str, np.ndarray]:
        self.last_ready_line = None
        self.send_action(action)
        self.wait_until_ready()
        return self.read_observations()

    @property
    def at_final_output(self) -> bool:
        return self.last_ready_line is not None and self.last_ready_line.endswith(" final=1")

    @property
    def output_tail(self) -> str:
        return "\n".join(self._tail)

    def close(self, grace_period: float = 5.0) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except OSError:
                pass
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=grace_period)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        self.process = None

    def __enter__(self) -> BoutProcess:  # noqa: PYI034
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
