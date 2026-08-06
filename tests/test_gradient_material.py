"""Tests for the Gradient 3 material."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.materials import BaseMaterial, GradientMaterial
from optiland.propagation import GRINPropagation

from .utils import assert_allclose


def make_material() -> GradientMaterial:
    """Create a profile with both radial and axial terms."""
    return GradientMaterial(
        n0=1.5,
        nr2=0.02,
        nr4=-0.001,
        nr6=0.0001,
        nz1=0.03,
        nz2=-0.004,
        nz3=0.0005,
        z_reference=0.2,
    )


def test_gradient3_index_and_gradient(set_test_backend):
    """Verify the polynomial and its analytic gradient."""
    material = make_material()
    x = be.array([0.2, -0.4])
    y = be.array([0.3, 0.1])
    z = be.array([0.5, -0.1])

    index, gradient_x, gradient_y, gradient_z = (
        material.index_and_gradient_at(x, y, z)
    )
    z_rel = z - 0.2
    radius_squared = x**2 + y**2
    expected_index = (
        1.5
        + 0.02 * radius_squared
        - 0.001 * radius_squared**2
        + 0.0001 * radius_squared**3
        + 0.03 * z_rel
        - 0.004 * z_rel**2
        + 0.0005 * z_rel**3
    )
    radial_gradient = (
        2 * 0.02 - 4 * 0.001 * radius_squared + 6 * 0.0001 * radius_squared**2
    )
    expected_gradient_x = radial_gradient * x
    expected_gradient_y = radial_gradient * y
    expected_gradient_z = 0.03 - 2 * 0.004 * z_rel + 3 * 0.0005 * z_rel**2

    assert_allclose(index, expected_index)
    assert_allclose(gradient_x, expected_gradient_x)
    assert_allclose(gradient_y, expected_gradient_y)
    assert_allclose(gradient_z, expected_gradient_z)


def test_gradient3_gradient_matches_finite_difference(set_test_backend):
    """Check the analytic gradient against central finite differences."""
    material = make_material()
    x = be.array([0.2])
    y = be.array([-0.3])
    z = be.array([0.4])
    delta = 1e-6

    def index_at(x_value, y_value, z_value):
        return material.index_at(0.55, x_value, y_value, z_value)

    _, gradient_x, gradient_y, gradient_z = material.index_and_gradient_at(x, y, z)
    finite_x = (index_at(x + delta, y, z) - index_at(x - delta, y, z)) / (2 * delta)
    finite_y = (index_at(x, y + delta, z) - index_at(x, y - delta, z)) / (2 * delta)
    finite_z = (index_at(x, y, z + delta) - index_at(x, y, z - delta)) / (2 * delta)

    assert_allclose(gradient_x, finite_x, rtol=1e-5, atol=1e-8)
    assert_allclose(gradient_y, finite_y, rtol=1e-5, atol=1e-8)
    assert_allclose(gradient_z, finite_z, rtol=1e-5, atol=1e-8)


def test_gradient3_wavelength_independent_and_zero_absorption(set_test_backend):
    """Verify the MVP's wavelength-independent index and zero absorption."""
    material = make_material()
    wavelengths = be.array([0.45, 0.55, 0.65])
    positions = be.zeros_like(wavelengths)

    assert_allclose(
        material.index_at(wavelengths, positions, positions, positions),
        be.full_like(wavelengths, 1.5 - 0.03 * 0.2 - 0.004 * 0.2**2 - 0.0005 * 0.2**3),
    )
    assert_allclose(material.k(wavelengths), be.zeros_like(wavelengths))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n0": 0.0},
        {"n0": 1.5, "step_size": 0.0},
        {"n0": 1.5, "max_steps": 0},
        {"n0": 1.5, "surface_tolerance": -1.0},
        {"n0": 1.5, "k0": -0.1},
    ],
)
def test_gradient3_rejects_invalid_parameters(kwargs):
    """Invalid construction parameters raise clear errors."""
    with pytest.raises((TypeError, ValueError)):
        GradientMaterial(**kwargs)


def test_gradient3_serialization_round_trip(set_test_backend):
    """Material and propagation model settings survive serialization."""
    material = make_material()
    restored = BaseMaterial.from_dict(material.to_dict())

    assert isinstance(restored, GradientMaterial)
    assert isinstance(restored.propagation_model, GRINPropagation)
    assert restored.to_dict() == material.to_dict()


def test_gradient3_serialization_uses_nested_propagation_settings():
    """Nested propagation settings are authoritative over legacy top-level keys."""
    material = GradientMaterial(
        n0=1.5, step_size=0.02, max_steps=77, surface_tolerance=2e-6
    )
    data = material.to_dict()
    data.update({"step_size": 99.0, "max_steps": 1, "surface_tolerance": 1e-2})

    restored = BaseMaterial.from_dict(data)

    assert restored.step_size == 0.02
    assert restored.max_steps == 77
    assert restored.surface_tolerance == 2e-6
    assert "step_size" not in restored.to_dict()
    assert "max_steps" not in restored.to_dict()
    assert "surface_tolerance" not in restored.to_dict()



def test_gradient_settings_have_one_runtime_source():
    """Material settings are read through the propagation model."""
    material = GradientMaterial(
        n0=1.5, step_size=0.02, max_steps=77, surface_tolerance=2e-6
    )

    assert material.step_size == material.propagation_model.step_size == 0.02
    assert material.max_steps == material.propagation_model.max_steps == 77
    assert (
        material.surface_tolerance
        == material.propagation_model.surface_tolerance
        == 2e-6
    )

    material.propagation_model.step_size = 0.03
    assert material.step_size == 0.03
    with pytest.raises(AttributeError):
        material.step_size = 0.04
