from pathlib import Path

import numpy as np
import pytest

from bout_control.protocol import ObservationSpec, ProtocolError, encode_action


def test_observation_spec_reads_exact_shape(tmp_path: Path):
    np.arange(6, dtype=np.float64).tofile(tmp_path / "values.bin")
    result = ObservationSpec("field", "values.bin", (2, 3)).read(tmp_path)
    assert result.shape == (2, 3)
    assert result[1, 2] == 5


def test_observation_spec_rejects_wrong_size(tmp_path: Path):
    np.arange(5, dtype=np.float64).tofile(tmp_path / "values.bin")
    with pytest.raises(ProtocolError, match="expected 6"):
        ObservationSpec("field", "values.bin", (2, 3)).read(tmp_path)


def test_action_encoding_is_one_value_per_line():
    assert encode_action([0.25, 0.5]) == "0.25\n0.5\n"
    with pytest.raises(ProtocolError):
        encode_action([np.nan])
