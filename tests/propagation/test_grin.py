"""Tests for fixed-step Gradient 3 propagation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.plane import Plane
from optiland.geometries.standard import StandardGeometry
from optiland.materials.gradient import GradientMaterial
from optiland.materials.ideal import IdealMaterial
from optiland.propagation.grin import GRINPropagation
from optiland.rays.paraxial_rays import ParaxialRays
from optiland.rays.real_rays import RealRays
from optiland.surfaces.standard_surface import Surface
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


def test_plane_exit_at_start_is_a_successful_noop(set_test_backend):
    """A ray already on a plane exit is not forced through a zero step."""
    rays = make_rays(z=(0.0,), x=(0.2,), direction=(0.2, 0.0, 0.9797959))
    rays.opd = be.array([3.25])
    rays.i = be.array([0.75])
    material = GradientMaterial(n0=1.5, k0=0.001, step_size=0.1)

    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    assert_allclose(rays.x, [0.2])
    assert_allclose(rays.z, [0.0])
    assert_allclose(rays.opd, [3.25])
    assert_allclose(rays.i, [0.75])
    assert_allclose(rays.L**2 + rays.M**2 + rays.N**2, [1.0])


def test_spherical_exit_at_start_is_a_successful_noop(set_test_backend):
    """A ray already on a centered sphere exit is a successful no-op."""
    sag = 0.2**2 / (10.0 * (1.0 + np.sqrt(1.0 - 0.2**2 / 10.0**2)))
    rays = make_rays(z=(sag,), x=(0.2,), direction=(0.0, 0.0, 1.0))
    rays.opd = be.array([1.25])
    material = GradientMaterial(n0=1.5, step_size=0.1)

    material.propagation_model.propagate(
        rays, StandardGeometry(CoordinateSystem(), radius=10.0)
    )

    assert_allclose(rays.x, [0.2], atol=1e-8)
    assert_allclose(rays.z, [sag], atol=1e-8)
    assert_allclose(rays.opd, [1.25])
    assert_allclose(rays.i, [1.0])


def test_invalid_rays_fail_independently(set_test_backend):
    """Invalid index values zero only the affected ray intensity."""
    rays = make_rays(z=(-1.0, -0.1), x=(0.0, 0.0))
    material = GradientMaterial(n0=1.0, nz1=2.0, step_size=0.03)
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    values = be.to_numpy(rays.i)
    assert values[0] == 0.0
    assert values[1] == 1.0
    for field in ("x", "y", "z", "L", "M", "N", "opd"):
        assert np.isnan(be.to_numpy(getattr(rays, field))[0])
        assert np.isfinite(be.to_numpy(getattr(rays, field))[1])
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


def test_effective_transform_rejects_referenced_rotation(set_test_backend):
    """Inherited effective rotation is outside the Gradient 3 MVP contract."""
    geometry = Plane(CoordinateSystem(reference_cs=CoordinateSystem(rx=0.1)))

    with pytest.raises(ValueError, match="effective rotation"):
        GradientMaterial(n0=1.5).propagation_model.propagate(make_rays(), geometry)


def test_effective_transform_restrictions_ignore_surface_tolerance(
    set_test_backend,
):
    """Frame restrictions remain strict when exit tolerance is coarse."""
    material = GradientMaterial(n0=1.5, surface_tolerance=1.0)
    cases = (
        (Plane(CoordinateSystem(x=1.0)), "effective x/y translation"),
        (
            Plane(CoordinateSystem(reference_cs=CoordinateSystem(rx=0.1))),
            "effective rotation",
        ),
    )

    for geometry, message in cases:
        with pytest.raises(ValueError, match=message):
            material.propagation_model.propagate(make_rays(), geometry)


def test_gradient_absorption_uses_geometric_path(set_test_backend):
    """Constant extinction attenuates intensity over the ray path."""
    rays = make_rays(z=(-0.5,), direction=(0.0, 0.0, 1.0))
    material = GradientMaterial(
        n0=1.5,
        k0=0.001,
        step_size=2.0,
        surface_tolerance=1e-8,
    )
    material.propagation_model.propagate(rays, Plane(CoordinateSystem()))

    expected = np.exp(-4.0 * np.pi * 0.001 * 0.5 * 1e3 / 0.55)
    assert_allclose(rays.i, [expected], rtol=1e-6, atol=1e-12)


def test_gradient_step_size_converges(set_test_backend):
    """A smaller fixed step moves the result toward a finer same-model result."""
    coarse = make_rays(z=(-1.0,), x=(0.2,))
    fine = make_rays(z=(-1.0,), x=(0.2,))
    reference = make_rays(z=(-1.0,), x=(0.2,))
    coarse_material = GradientMaterial(n0=1.5, nr2=0.2, step_size=0.04)
    fine_material = GradientMaterial(n0=1.5, nr2=0.2, step_size=0.01)
    reference_material = GradientMaterial(n0=1.5, nr2=0.2, step_size=0.0025)
    geometry = Plane(CoordinateSystem())
    coarse_material.propagation_model.propagate(coarse, geometry)
    fine_material.propagation_model.propagate(fine, geometry)
    reference_material.propagation_model.propagate(reference, geometry)

    for field in ("x", "L", "opd"):
        coarse_error = np.max(
            np.abs(be.to_numpy(getattr(coarse, field) - getattr(reference, field)))
        )
        fine_error = np.max(
            np.abs(be.to_numpy(getattr(fine, field) - getattr(reference, field)))
        )
        assert fine_error < coarse_error


def test_gradient_index_is_used_at_refractive_boundary(set_test_backend):
    """A Gradient 3 post-material supplies its local boundary index."""
    previous = Surface(
        previous_surface=None,
        geometry=Plane(CoordinateSystem()),
        material_post=IdealMaterial(n=1.0),
    )
    surface = Surface(
        previous_surface=previous,
        geometry=Plane(CoordinateSystem(z=10.0)),
        material_post=GradientMaterial(n0=1.5, nr2=0.2),
    )
    rays = make_rays(z=(0.0, 0.0), x=(0.0, 0.5), direction=(0.2, 0.0, 0.9797959))
    surface.trace(rays)

    assert abs(float(be.to_numpy(rays.L[0] - rays.L[1]))) > 1e-6
    assert_allclose(rays.z, [10.0, 10.0], atol=1e-8)


def test_gradient_axial_profile_uses_one_global_coordinate_frame(
    set_test_backend,
):
    """Axial index terms remain continuous across translated surface frames."""
    previous = Surface(
        previous_surface=None,
        geometry=Plane(CoordinateSystem(z=0.0)),
        material_post=IdealMaterial(n=1.0),
    )
    entry = Surface(
        previous_surface=previous,
        geometry=Plane(CoordinateSystem(z=0.0)),
        material_post=GradientMaterial(
            n0=1.5, nz1=0.1, step_size=0.1, surface_tolerance=1e-8
        ),
    )
    exit_surface = Surface(
        previous_surface=entry,
        geometry=Plane(CoordinateSystem(z=10.0)),
        material_post=IdealMaterial(n=1.0),
    )
    rays = make_rays(z=(-1.0,))

    entry.trace(rays)
    exit_surface.trace(rays)

    assert_allclose(rays.z, [10.0], atol=2e-7)
    assert_allclose(rays.opd, [21.0], atol=2e-6)
    assert_allclose(rays.L, [0.0], atol=2e-7)
    assert_allclose(rays.M, [0.0], atol=2e-7)
    assert_allclose(rays.N, [1.0], atol=2e-7)


def test_surface_paraxial_trace_rejects_gradient_material():
    """A surface whose pre-material is GRIN rejects paraxial tracing."""
    surface = Surface(
        previous_surface=None,
        geometry=Plane(CoordinateSystem()),
        material_post=GradientMaterial(n0=1.5),
    )
    rays = ParaxialRays(y=[0.0], u=[0.0], z=[-1.0], wavelength=[0.55])

    with pytest.raises(NotImplementedError, match="Paraxial tracing"):
        surface._trace_paraxial(rays)


def test_grin_model_does_not_support_paraxial_propagation():
    """The propagation model advertises that paraxial tracing is unsupported."""
    assert GRINPropagation.supports_paraxial is False


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("w", (0.0, 0.55)),
        ("w", (-0.55, 0.55)),
        ("w", (np.nan, 0.55)),
        ("opd", (np.nan, 0.0)),
    ],
)
def test_invalid_wavelength_or_opd_fails_only_that_ray(set_test_backend, field, values):
    """Invalid wavelength and OPD values follow the per-ray failure contract."""
    rays = make_rays(z=(-1.0, -1.0), x=(0.0, 0.0))
    setattr(rays, field, be.array(values))

    GradientMaterial(n0=1.5).propagation_model.propagate(
        rays, Plane(CoordinateSystem())
    )

    intensity = be.to_numpy(rays.i)
    positions = be.to_numpy(rays.x)
    opd = be.to_numpy(rays.opd)
    assert intensity[0] == 0.0
    assert intensity[1] == 1.0
    assert np.isnan(positions[0])
    assert np.isfinite(positions[1])
    assert np.isnan(opd[0])
    assert np.isfinite(opd[1])


def test_reverse_batch_failure_is_atomic(set_test_backend):
    """Unsupported mixed-direction batches fail before modifying ray state."""
    rays = make_rays(z=(-1.0, -1.0), x=(0.0, 0.0))
    rays.N = be.array([-1.0, 1.0])
    before = {
        name: be.to_numpy(be.copy(getattr(rays, name)))
        for name in ("x", "y", "z", "L", "M", "N", "i", "w", "opd")
    }
    normalized_before = rays.is_normalized

    with pytest.raises(ValueError, match="forward tracing"):
        GradientMaterial(n0=1.5).propagation_model.propagate(
            rays, Plane(CoordinateSystem())
        )

    for name, expected in before.items():
        np.testing.assert_array_equal(be.to_numpy(getattr(rays, name)), expected)
    assert rays.is_normalized is normalized_before


def test_unreachable_exit_event_fails(set_test_backend):
    """An unreachable exit marks the ray as failed without affecting others."""
    rays = make_rays(z=(-1.0,))
    geometry = SimpleNamespace(
        cs=CoordinateSystem(),
        distance=lambda probe: be.full_like(probe.x, be.nan),
    )

    GradientMaterial(n0=1.5, step_size=0.1, max_steps=2).propagation_model.propagate(
        rays, geometry
    )

    assert_allclose(rays.i, [0.0])
    assert np.isnan(be.to_numpy(rays.x)[0])
    assert np.isnan(be.to_numpy(rays.opd)[0])
