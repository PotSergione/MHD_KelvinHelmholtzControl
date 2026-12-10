import sys
from pathlib import Path

import numpy as np

from bout_control import BoutProcess, ObservationSpec


def test_process_handshake_and_steps(tmp_path: Path):
    fake = Path(__file__).with_name("fake_bout_process.py")
    process = BoutProcess(
        [sys.executable, fake],
        tmp_path,
        [ObservationSpec("field", "observation.bin", (2, 2))],
        timeout=5,
    )
    try:
        initial = process.start()["field"]
        first = process.step(0.5)["field"]
        second = process.step([0.25])["field"]
        assert not process.at_final_output
        final = process.step(0.25)["field"]
        assert process.at_final_output
    finally:
        process.close()

    np.testing.assert_array_equal(initial.ravel(), [0, 1, 2, 3])
    np.testing.assert_allclose(first.ravel(), [0.5, 1.5, 2.5, 3.5])
    np.testing.assert_allclose(second.ravel(), [0.75, 1.75, 2.75, 3.75])
    np.testing.assert_allclose(final.ravel(), [1, 2, 3, 4])
