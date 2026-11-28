import numpy as np
import pytest
from analytic_references import free_gaussian_wavefunction

from quantumforge.physics.current import probability_current
from quantumforge.physics.wavefunction import WaveFunction


def test_probability_current_for_plane_wave():
    hbar = 1.0
    mass = 2.0
    momentum = 3.0

    x = np.linspace(-10.0, 10.0, 10001)
    psi = np.exp(1j * momentum * x / hbar)

    wavefunction = WaveFunction(x=x, psi=psi)

    current = probability_current(
        wavefunction,
        mass=mass,
        hbar=hbar,
    )

    expected = np.full_like(x, momentum / mass)

    np.testing.assert_allclose(
        current[1:-1],
        expected[1:-1],
        rtol=1e-5,
        atol=1e-5,
    )


def test_probability_current_for_real_wavefunction():
    x = np.linspace(-5.0, 5.0, 501)
    psi = np.exp(-x**2)

    wavefunction = WaveFunction(x=x, psi=psi)

    current = probability_current(
        wavefunction,
        mass=1.0,
        hbar=1.0,
    )

    np.testing.assert_allclose(current, 0.0, atol=1e-12)


@pytest.mark.parametrize("mass", [0.0, -1.0, np.inf, np.nan])
def test_probability_current_rejects_invalid_mass(mass):
    x = np.linspace(-1.0, 1.0, 10)
    psi = np.ones(10, dtype=complex)

    wavefunction = WaveFunction(x=x, psi=psi)

    with pytest.raises(ValueError):
        probability_current(wavefunction, mass=mass)


@pytest.mark.parametrize("hbar", [0.0, -1.0, np.inf, np.nan])
def test_probability_current_rejects_invalid_hbar(hbar):
    x = np.linspace(-1.0, 1.0, 10)
    psi = np.ones(10, dtype=complex)

    wavefunction = WaveFunction(x=x, psi=psi)

    with pytest.raises(ValueError):
        probability_current(
            wavefunction,
            mass=1.0,
            hbar=hbar,
        )



def test_two_dimensional_plane_wave_current():
    x = np.linspace(-10.0, 10.0, 10001)
    y = np.linspace(-10.0, 10.0, 10001)
    xx, yy = np.meshgrid(x, y)

    kx = 1.5
    ky = 2.0
    mass = 1.0
    hbar = 1.0

    psi = np.exp(1j * (kx * xx + ky * yy))

    wavefunction = WaveFunction(x=x, y=y, psi=psi)

    current_x, current_y = probability_current(
        wavefunction,
        mass=mass,
        hbar=hbar,
    )

    assert np.allclose(current_x, kx, rtol=1e-4)
    assert np.allclose(current_y, ky, rtol=1e-4)


def test_two_dimensional_real_wavefunction_has_zero_current():
    x = np.linspace(-5.0, 5.0, 101)
    y = np.linspace(-5.0, 5.0, 101)
    xx, yy = np.meshgrid(x, y)

    psi = np.exp(-(xx**2 + yy**2))

    wavefunction = WaveFunction(x=x, y=y, psi=psi)

    current_x, current_y = probability_current(
        wavefunction,
        mass=1.0,
        hbar=1.0,
    )

    assert np.allclose(current_x, 0.0)
    assert np.allclose(current_y, 0.0)


def test_two_dimensional_current_arrays_are_read_only():
    x = np.linspace(-1.0, 1.0, 11)
    y = np.linspace(-1.0, 1.0, 11)
    psi = np.ones((11, 11), dtype=complex)

    wavefunction = WaveFunction(x=x, y=y, psi=psi)

    current_x, current_y = probability_current(
        wavefunction,
        mass=1.0,
        hbar=1.0,
    )

    assert not current_x.flags.writeable
    assert not current_y.flags.writeable


def test_four_dimensional_probability_current():
    coordinates = tuple(
        np.linspace(-1.0, 1.0, 5) for _ in range(4)
    )

    grids = np.meshgrid(*reversed(coordinates), indexing="ij")
    psi = np.exp(1j * sum(grids))

    wavefunction = WaveFunction(
        coordinates=coordinates,
        psi=psi,
    )

    current = probability_current(wavefunction, mass=1.0, hbar=1.0)

    assert len(current) == 4

    for component in current:
        np.testing.assert_allclose(
            component,
            np.sinc(0.5 / np.pi) * np.abs(psi) ** 2,
            rtol=1e-12,
            atol=1e-12,
        )


def test_five_dimensional_probability_current():
    coordinates = tuple(
        np.linspace(-1.0, 1.0, 3) for _ in range(5)
    )

    grids = np.meshgrid(*reversed(coordinates), indexing="ij")
    psi = np.exp(1j * sum(grids))

    wavefunction = WaveFunction(
        coordinates=coordinates,
        psi=psi,
    )

    current = probability_current(wavefunction, mass=1.0, hbar=1.0)

    assert len(current) == 5

    for component in current:
        np.testing.assert_allclose(
            component,
            np.sinc(1.0 / np.pi) * np.abs(psi) ** 2,
            rtol=1e-12,
            atol=1e-12,
        )


def test_two_dimensional_gaussian_current_matches_analytical_solution():
    x = np.linspace(-5.0, 5.0, 101)
    y = np.linspace(-5.0, 5.0, 101)

    mass = 1.0
    hbar = 1.0
    sigma = 0.8
    time = 0.5
    x0 = -0.6
    y0 = 0.4

    psi_x = free_gaussian_wavefunction(
        x, time, mass, sigma, hbar, initial_center=x0
    )
    psi_y = free_gaussian_wavefunction(
        y, time, mass, sigma, hbar, initial_center=y0
    )

    psi = np.outer(psi_y.psi, psi_x.psi)
    wavefunction = WaveFunction(
        coordinates=(x, y),
        psi=psi,
    )

    current_x, current_y = probability_current(
        wavefunction,
        mass=mass,
        hbar=hbar,
    )

    Y, X = np.meshgrid(y, x, indexing="ij")
    density = np.abs(psi) ** 2

    tau = 2.0 * mass * sigma**2 / hbar

    expected_x = density * (X - x0) * time / (tau**2 + time**2)
    expected_y = density * (Y - y0) * time / (tau**2 + time**2)

    np.testing.assert_allclose(
        current_x[2:-2, 2:-2],
        expected_x[2:-2, 2:-2],
        rtol=2e-2,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        current_y[2:-2, 2:-2],
        expected_y[2:-2, 2:-2],
        rtol=2e-2,
        atol=1e-5,
    )


def test_three_dimensional_gaussian_current_matches_analytical_solution():
    x = np.linspace(-5.0, 5.0, 81)
    y = np.linspace(-5.0, 5.0, 81)
    z = np.linspace(-5.0, 5.0, 81)

    mass = 1.0
    hbar = 1.0
    sigma = 0.8
    time = 0.5

    x0 = -0.6
    y0 = 0.4
    z0 = 0.2

    psi_x = free_gaussian_wavefunction(
        x, time, mass, sigma, hbar, initial_center=x0
    )
    psi_y = free_gaussian_wavefunction(
        y, time, mass, sigma, hbar, initial_center=y0
    )
    psi_z = free_gaussian_wavefunction(
        z, time, mass, sigma, hbar, initial_center=z0
    )

    psi = np.einsum(
        "k,j,i->kji",
        psi_z.psi,
        psi_y.psi,
        psi_x.psi,
    )

    wavefunction = WaveFunction(
        coordinates=(x, y, z),
        psi=psi,
    )

    current_x, current_y, current_z = probability_current(
        wavefunction,
        mass=mass,
        hbar=hbar,
    )

    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    density = np.abs(psi) ** 2

    tau = 2.0 * mass * sigma**2 / hbar

    expected_x = density * (X - x0) * time / (tau**2 + time**2)
    expected_y = density * (Y - y0) * time / (tau**2 + time**2)
    expected_z = density * (Z - z0) * time / (tau**2 + time**2)

    interior = (slice(2, -2), slice(2, -2), slice(2, -2))

    for numerical, analytical in (
        (current_x, expected_x),
        (current_y, expected_y),
        (current_z, expected_z),
    ):
        np.testing.assert_allclose(
            numerical[interior],
            analytical[interior],
            rtol=2e-2,
            atol=1e-5,
        )
