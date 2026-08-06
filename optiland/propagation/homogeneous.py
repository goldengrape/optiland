"""Homogeneous, straight-line propagation model.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland import backend as be
from optiland.propagation.base import BasePropagationModel

if TYPE_CHECKING:
    from optiland.geometries.base import BaseGeometry
    from optiland.materials.base import BaseMaterial
    from optiland.rays.real_rays import RealRays


class HomogeneousPropagation(BasePropagationModel):
    """Propagates rays in a straight line through a homogeneous medium."""

    def __init__(self, material: BaseMaterial):
        """Initializes the HomogeneousPropagation model.

        Args:
            material: A reference to the parent material instance, used to
                query for properties like the extinction coefficient k.
        """
        self.material = material

    def propagate(self, rays: RealRays, exit_geometry: BaseGeometry) -> None:
        """Propagate the rays in a straight line to exit_geometry.

        This implements straight-line propagation and accounts for material
        absorption (attenuation). The ray's state is modified in-place.

        Args:
            rays: The rays object to be propagated.
            exit_geometry: The geometry at which propagation terminates.
        """
        t = exit_geometry.distance(rays)
        direction_norm = be.sqrt(rays.L**2 + rays.M**2 + rays.N**2)
        safe_t = be.where(be.isfinite(t), t, be.zeros_like(t))
        safe_direction_norm = be.where(
            be.isfinite(direction_norm) & (direction_norm > 0),
            direction_norm,
            be.zeros_like(direction_norm),
        )
        geometric_path = be.abs(safe_t) * safe_direction_norm
        index = self.material.n(rays.w)
        extinction = self.material.k(rays.w)
        valid = (
            be.isfinite(t)
            & be.isfinite(rays.x)
            & be.isfinite(rays.y)
            & be.isfinite(rays.z)
            & be.isfinite(direction_norm)
            & (direction_norm > 0)
            & be.isfinite(geometric_path)
            & be.isfinite(index)
            & (index > 0)
            & be.isfinite(extinction)
            & (extinction >= 0)
            & be.isfinite(rays.w)
            & (rays.w > 0)
            & be.isfinite(rays.opd)
        )
        safe_index = be.where(valid, index, be.ones_like(index))
        safe_extinction = be.where(valid, extinction, be.zeros_like(extinction))
        safe_wavelength = be.where(valid, rays.w, be.ones_like(rays.w))
        attenuation = be.exp(
            -4 * be.pi * safe_extinction * geometric_path * 1e3 / safe_wavelength
        )
        nan_values = be.full_like(rays.x, be.nan)
        safe_l = be.where(be.isfinite(rays.L), rays.L, be.zeros_like(rays.L))
        safe_m = be.where(be.isfinite(rays.M), rays.M, be.zeros_like(rays.M))
        safe_n = be.where(be.isfinite(rays.N), rays.N, be.zeros_like(rays.N))
        rays.x = be.where(valid, rays.x + safe_t * safe_l, nan_values)
        rays.y = be.where(valid, rays.y + safe_t * safe_m, nan_values)
        rays.z = be.where(valid, rays.z + safe_t * safe_n, nan_values)
        rays.opd = be.where(valid, rays.opd + safe_index * geometric_path, nan_values)
        rays.i = be.where(valid, rays.i * attenuation, be.zeros_like(rays.i))

        safe_direction_norm = be.where(
            direction_norm > 0, direction_norm, be.ones_like(direction_norm)
        )
        normalized_l = rays.L / safe_direction_norm
        normalized_m = rays.M / safe_direction_norm
        normalized_n = rays.N / safe_direction_norm
        rays.L = be.where(valid, normalized_l, nan_values)
        rays.M = be.where(valid, normalized_m, nan_values)
        rays.N = be.where(valid, normalized_n, nan_values)
        rays.is_normalized = True

    @classmethod
    def from_dict(cls, d: dict, material: BaseMaterial) -> HomogeneousPropagation:
        """Creates a HomogeneousPropagation model from a dictionary.

        This method is called by the parent material during its own
        deserialization process to resolve dependencies.

        Args:
            d: The dictionary representation of the model.
            material: The parent material instance.

        Returns:
            An instance of the HomogeneousPropagation model.
        """
        return cls(material=material)
