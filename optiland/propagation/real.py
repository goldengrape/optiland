"""Helpers for real-ray propagation outside a surface trace."""

from __future__ import annotations

import optiland.backend as be


class _FixedDistanceGeometry:
    """Plane through historical endpoints for final image propagation."""

    def __init__(self, rays, distance: float) -> None:
        """Store a per-ray target plane at the historical endpoint."""
        from optiland.coordinate_system import CoordinateSystem

        self.cs = CoordinateSystem()
        self.distance_value = be.full_like(rays.x, distance)
        self.normal_x = be.copy(rays.L)
        self.normal_y = be.copy(rays.M)
        self.normal_z = be.copy(rays.N)
        self.target_x = rays.x + self.distance_value * self.normal_x
        self.target_y = rays.y + self.distance_value * self.normal_y
        self.target_z = rays.z + self.distance_value * self.normal_z

    def distance(self, rays):
        """Return the remaining ray parameter to the target plane."""
        delta_x = self.target_x - rays.x
        delta_y = self.target_y - rays.y
        delta_z = self.target_z - rays.z
        numerator = (
            delta_x * self.normal_x + delta_y * self.normal_y + delta_z * self.normal_z
        )
        denominator = (
            rays.L * self.normal_x + rays.M * self.normal_y + rays.N * self.normal_z
        )
        safe_denominator = be.where(
            be.abs(denominator) > 0, denominator, be.ones_like(denominator)
        )
        return be.where(
            be.abs(denominator) > 0,
            numerator / safe_denominator,
            be.full_like(numerator, be.nan),
        )


def propagate_to_image_plane(rays, last_surface) -> None:
    """Propagate rays by the final surface's configured thickness.

    Surface tracing has already globalized the rays when this helper is called.
    The target plane is constructed through the endpoint obtained by applying
    last_surface.thickness to each ray with its current direction. This
    preserves the historical result for homogeneous propagation while giving
    position-dependent propagation a bounded geometry to intersect.

    Args:
        rays: The real rays to propagate in-place.
        last_surface: The final surface whose thickness defines the target
            distance.

    Raises:
        ValueError: If the image-plane thickness is not finite.
    """
    thickness = float(be.to_numpy(last_surface.thickness))
    if not be.all(be.isfinite(be.array(thickness))):
        raise ValueError("Image-plane thickness must be finite.")

    target_geometry = _FixedDistanceGeometry(rays, thickness)
    last_surface.material_post.propagation_model.propagate(rays, target_geometry)
