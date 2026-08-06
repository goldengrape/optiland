"""Tests for fixed-step Gradient 3 propagation."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.plane import Plane
from optiland.geometries.standard import StandardGeometry
from optiland.materials.gradient import GradientMaterial
from optiland.materials.ideal import IdealMaterial
from optiland.propagation.grin import GRINPropagation
from optiland.rays.real_rays import RealRays
from tests.utils import assert_allclose


def make_rays(z=(-1.0,), x=(0.0,), y=(0.0,), direction=(0.0, 0.0, 1.0)):
    """Create normalized rays in a centered local coordinate system."""
    count = len(z)
    return RealRays(
        x=list(x),
        y=list(y),
        z=list(z),
        L=[direction[0]] * count,
        M=[direction[1]] * count,
        N=[direction[2]] * count,
        intensity=[1.0] * count,
        wavelength=[0.55] * count,
    )


def test_zero_gradient_matches_homogeneous_propagation(set_test_backend):
    """A zero-gradient Gradient 3 material equals homogeneous propagation."""
    grin_rays = make_rays(
        z=(-1.0, -0.7), x=(0.1, -0.2), direction=(0.2, 0.0, 0.9797959)
    )
    homogeneous_rays = make_rays(
        z=(-1.0, -0.7), x=(0.1, -0.2), direction=(0.2, 0.0, 0.9797959)
    )
    geometry = Plane(CoordinateSystem())
    grin = GradientMaterial(n0=1.5, step_size=0.03, surface_tolerance=1e-8)
    grin.propagation_model.propagate(grin_rays, geometry)
    IdealMaterial(n=1.5).propagation_model.propagate(homogeneous_rays, geometry)

    assert_allclose(grin_rays.x, homogeneous_rays.x, atol=2e-7)
    assert_allclose(grin_rays.y, homogeneous_rays.y, atol=2e-7)
    assert_allclose(grin_rays.z, homogeneous_rays.z, atol=2e-7)
    assert_allclose(grin_rays.L, homogeneous_rays.L, atol=2e-7)
    assert_allclose(grin_rays.M, homogeneous_rays.M, atol=2e-7)
    assert_allclose(grin_rays.N, homogeneous_rays.N, atol=2e-7)
    assert_allclose(grin_rays.opd, homogeneous_rays.opd, atol=2e-7)


def test_gradient_propagation_updates_opd_and_normalizes_direction(set_test_backend):
    """Propagation records optical path and returns unit direction cosines."""
    rays = make_rays(z=(-0.5,), direction=(0.0, 0.0, 1.0))
    material = GradientMaterial(n0=1.5, step_size=2.0, surface_tolerance=1e-8)
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    assert_allclose(rays.z, [0.0], atol=1e-8)
    assert_allclose(rays.opd, [0.75], atol=1e-7)
    assert_allclose(rays.L**2 + rays.M**2 + rays.N**2, [1.0], atol=1e-8)
    assert_allclose(rays.i, [1.0])


def test_axial_linear_gradient_has_expected_optical_path(set_test_backend):
    """The on-axis axial-linear case follows the analytic optical path."""
    rays = make_rays(z=(-1.0,), direction=(0.0, 0.0, 1.0))
    material = GradientMaterial(
        n0=1.5,
        nz1=0.1,
        step_size=0.04,
        surface_tolerance=1e-8,
    )
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    expected_opd = 1.5 + 0.1 * (0.0**2 - (-1.0) ** 2) / 2.0
    assert_allclose(rays.z, [0.0], atol=2e-7)
    assert_allclose(rays.opd, [expected_opd], atol=2e-7)
    assert_allclose(rays.x, [0.0], atol=2e-7)


def test_radial_gradient_changes_direction(set_test_backend):
    """A nonzero radial gradient changes a ray's transverse direction."""
    rays = make_rays(z=(-1.0,), x=(0.2,), direction=(0.0, 0.0, 1.0))
    material = GradientMaterial(n0=1.5, nr2=0.2, step_size=0.02)
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    assert np.asarray(be.to_numpy(rays.L))[0] > 0.0
    assert_allclose(rays.L**2 + rays.M**2 + rays.N**2, [1.0], atol=1e-8)


def test_spherical_exit_geometry_is_refined(set_test_backend):
    """A ray terminates on a spherical exit geometry."""
    rays = make_rays(z=(-1.0,), x=(0.2,), direction=(0.0, 0.0, 1.0))
    material = GradientMaterial(n0=1.5, step_size=0.3, surface_tolerance=1e-7)
    geometry = StandardGeometry(CoordinateSystem(), radius=10.0)
    material.propagation_model.propagate(rays, geometry)

    sag = 0.2**2 / (10.0 * (1.0 + np.sqrt(1.0 - 0.2**2 / 10.0**2)))
    assert_allclose(rays.x, [0.2], atol=2e-6)
    assert_allclose(rays.z, [sag], atol=2e-6)
    assert_allclose(rays.opd, [1.5 * (1.0 + sag)], atol=2e-6)


def test_invalid_rays_fail_independently(set_test_backend):
    """Invalid index values zero only the affected ray intensity."""
    rays = make_rays(z=(-1.0, -0.1), x=(0.0, 0.0))
    material = GradientMaterial(n0=1.0, nz1=2.0, step_size=0.03)
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    values = be.to_numpy(rays.i)
    assert values[0] == 0.0
    assert values[1] == 1.0
    assert np.isnan(be.to_numpy(rays.x)[0])
    assert np.isfinite(be.to_numpy(rays.x)[1])
    assert_allclose(rays.z[1], [0.0], atol=2e-6)


def test_max_steps_marks_unfinished_rays_as_failed(set_test_backend):
    """Rays that do not reach the exit within max_steps are failed."""
    rays = make_rays(z=(-1.0,))
    material = GradientMaterial(n0=1.5, step_size=0.1, max_steps=2)
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    assert_allclose(rays.i, [0.0])
    assert np.isnan(be.to_numpy(rays.z)[0])
    assert np.isnan(be.to_numpy(rays.opd)[0])


def test_reverse_trace_and_unsupported_frame_raise(set_test_backend):
    """Reverse rays and non-centered GRIN frames are rejected explicitly."""
    reverse_rays = make_rays(direction=(0.0, 0.0, -1.0))
    material = GradientMaterial(n0=1.5)
    with pytest.raises(ValueError, match="forward tracing"):
        material.propagation_model.propagate(reverse_rays, Plane(CoordinateSystem()))

    frame_rays = make_rays()
    shifted_geometry = Plane(CoordinateSystem(x=1.0))
    with pytest.raises(ValueError, match="centered"):
        material.propagation_model.propagate(frame_rays, shifted_geometry)


def test_grin_model_does_not_support_paraxial_propagation():
    """The propagation model advertises that paraxial tracing is unsupported."""
    assert GRINPropagation.supports_paraxial is False
