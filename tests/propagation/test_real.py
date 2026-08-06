"""Tests for propagation outside the surface-local trace."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials.gradient import GradientMaterial
from optiland.materials.ideal import IdealMaterial
from optiland.propagation.real import propagate_to_image_plane
from optiland.rays.real_rays import RealRays

from ..utils import assert_allclose


def test_final_image_propagation_preserves_fixed_thickness(set_test_backend):
    """Final propagation uses thickness as a ray parameter, not plane distance."""
    rays = RealRays(
        x=[0.0, 1.0],
        y=[0.0, 0.0],
        z=[0.0, -1.0],
        L=[0.6, 0.0],
        M=[0.0, 0.0],
        N=[0.8, 1.0],
        intensity=[1.0, 1.0],
        wavelength=[0.55, 0.55],
    )
    last_surface = SimpleNamespace(
        thickness=10.0,
        material_post=IdealMaterial(n=1.5),
    )

    propagate_to_image_plane(rays, last_surface)

    assert_allclose(rays.x, [6.0, 1.0])
    assert_allclose(rays.y, [0.0, 0.0])
    assert_allclose(rays.z, [8.0, 9.0])
    assert_allclose(rays.opd, [15.0, 15.0])


def test_final_image_propagation_supports_zero_gradient_grin(set_test_backend):
    """A zero-gradient GRIN model reaches the bounded image target."""
    rays = RealRays(
        x=[0.0, 1.0],
        y=[0.0, 0.0],
        z=[0.0, -1.0],
        L=[0.6, 0.0],
        M=[0.0, 0.0],
        N=[0.8, 1.0],
        intensity=[1.0, 1.0],
        wavelength=[0.55, 0.55],
    )
    last_surface = SimpleNamespace(
        thickness=10.0,
        material_post=GradientMaterial(
            n0=1.5, step_size=0.2, surface_tolerance=1e-8
        ),
    )

    propagate_to_image_plane(rays, last_surface)

    assert_allclose(rays.x, [6.0, 1.0], atol=2e-7)
    assert_allclose(rays.y, [0.0, 0.0], atol=2e-7)
    assert_allclose(rays.z, [8.0, 9.0], atol=2e-7)
    assert_allclose(rays.opd, [15.0, 15.0], atol=2e-7)



def test_final_image_propagation_supports_nonzero_gradient_grin(set_test_backend):
    """A curved GRIN path reaches the private fixed-distance target plane."""
    rays = RealRays(
        x=[0.2],
        y=[0.0],
        z=[0.0],
        L=[0.0],
        M=[0.0],
        N=[1.0],
        intensity=[1.0],
        wavelength=[0.55],
    )
    last_surface = SimpleNamespace(
        thickness=2.0,
        material_post=GradientMaterial(
            n0=1.5, nr2=0.2, step_size=0.05, surface_tolerance=1e-8
        ),
    )

    propagate_to_image_plane(rays, last_surface)

    assert float(be.to_numpy(rays.i)[0]) > 0.0
    assert float(be.to_numpy(rays.L)[0]) > 0.0
    assert_allclose(rays.z, [2.0], atol=2e-7)
    assert_allclose(
        rays.L**2 + rays.M**2 + rays.N**2, [1.0], atol=2e-8
    )
    assert np.isfinite(be.to_numpy(rays.opd)[0])


@pytest.mark.parametrize("thickness", [np.nan, np.inf, -np.inf])
def test_final_image_invalid_thickness_is_atomic(set_test_backend, thickness):
    """Non-finite image-plane thickness fails before changing rays."""
    rays = RealRays(
        x=[0.0],
        y=[0.0],
        z=[0.0],
        L=[0.0],
        M=[0.0],
        N=[1.0],
        intensity=[1.0],
        wavelength=[0.55],
    )
    before = {
        name: be.to_numpy(be.copy(getattr(rays, name)))
        for name in ("x", "y", "z", "L", "M", "N", "i", "w", "opd")
    }
    last_surface = SimpleNamespace(
        thickness=thickness,
        material_post=IdealMaterial(n=1.5),
    )

    with pytest.raises(ValueError, match="finite"):
        propagate_to_image_plane(rays, last_surface)

    for name, expected in before.items():
        np.testing.assert_array_equal(be.to_numpy(getattr(rays, name)), expected)
