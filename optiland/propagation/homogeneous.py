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
        geometric_path = be.abs(t) * direction_norm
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
        rays.x = be.where(valid, rays.x + t * rays.L, nan_values)
        rays.y = be.where(valid, rays.y + t * rays.M, nan_values)
        rays.z = be.where(valid, rays.z + t * rays.N, nan_values)
        rays.opd = be.where(valid, rays.opd + safe_index * geometric_path, nan_values)
        rays.i = be.where(valid, rays.i * attenuation, be.zeros_like(rays.i))

        if not rays.is_normalized:
            rays.normalize()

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
