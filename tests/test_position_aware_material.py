"""Tests for position-aware material lookup."""

from __future__ import annotations

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import Plane
from optiland.materials import IdealMaterial
from optiland.rays import RealRays
from optiland.surfaces.standard_surface import Surface

from .utils import assert_allclose


class PositionAwareMaterial(IdealMaterial):
    """Ideal material with a simple x-dependent boundary index."""

    def index_at(self, wavelength, x, y, z):
        """Return the base index plus a position-dependent term."""
        return self.n(wavelength) + 0.1 * x


def test_homogeneous_index_at_matches_n(set_test_backend):
    """The default spatial lookup must preserve homogeneous material behavior."""
    material = IdealMaterial(n=1.5)
    wavelength = be.array([0.5, 0.6])
    positions = be.array([1.0, -2.0])

    assert_allclose(
        material.index_at(wavelength, positions, positions, positions),
        material.n(wavelength),
    )


def test_index_cache_is_unchanged_by_index_at(set_test_backend):
    """Spatial lookup must not alter the wavelength-index cache."""
    material = IdealMaterial(n=1.5)
    first = material.n(0.55)
    cached_size = len(material._n_cache)

    second = material.n(0.55)
    lookup = material.index_at(0.55, 1.0, 2.0, 3.0)

    assert len(material._n_cache) == cached_size
    assert_allclose(first, second)
    assert_allclose(lookup, first)


def test_position_aware_boundary_index_changes_refraction(set_test_backend):
    """A position-dependent post-material index changes the refracted direction."""
    material_pre = IdealMaterial(n=1.0)
    previous_surface = Surface(
        previous_surface=None,
        geometry=Plane(CoordinateSystem()),
        material_post=material_pre,
    )
    surface = Surface(
        previous_surface=previous_surface,
        geometry=Plane(CoordinateSystem(z=10.0)),
        material_post=PositionAwareMaterial(n=1.5),
    )
    direction_n = be.sqrt(be.array(1.0 - 0.2**2))
    rays = RealRays(
        x=be.array([0.0, 1.0]),
        y=be.array([0.0, 0.0]),
        z=be.array([0.0, 0.0]),
        L=be.array([0.2, 0.2]),
        M=be.array([0.0, 0.0]),
        N=be.full((2,), direction_n),
        intensity=be.ones((2,)),
        wavelength=be.full((2,), 0.55),
    )

    traced = surface.trace(rays)

    assert abs(float(be.to_numpy(traced.L[0] - traced.L[1]))) > 1e-6



def test_default_geometry_lookup_preserves_supplied_material_coordinates(
    set_test_backend,
):
    """Base lookup does not silently transform a custom material's coordinates."""
    material = PositionAwareMaterial(n=1.5)
    geometry = Plane(CoordinateSystem(x=3.0))
    value = material.index_at_geometry(
        be.array([0.55]), be.array([0.0]), be.array([0.0]), be.array([0.0]), geometry
    )

    assert_allclose(value, [1.5])
