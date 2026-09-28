import numpy as np

from bout_control.stability.common import dominant_mode, wavenumbers
from bout_control.stability.inductive import magnetic_profile


def test_localised_magnetic_profile_is_centred_and_symmetric():
    x = np.linspace(0, 1, 1001)
    field, field_xx = magnetic_profile(x, centre=0.5, width=0.05)
    np.testing.assert_allclose(field, field[::-1], atol=1e-12)
    np.testing.assert_allclose(field_xx, field_xx[::-1], atol=1e-10)
    assert np.argmin(field) == 500
    assert np.isclose(field[500], -1.0)


def test_growth_rate_uses_k_times_phase_speed_imaginary_part():
    eigenvalue, growth = dominant_mode(np.array([1 + 0.1j, 2 + 0.4j]), 3.0)
    assert eigenvalue == 2 + 0.4j
    assert np.isclose(growth, 1.2)


def test_wavenumber_arguments_are_k_delta():
    result = wavenumbers(0.1, 0.9, 3, delta=0.05)
    np.testing.assert_allclose(result * 0.05, [0.1, 0.5, 0.9])
