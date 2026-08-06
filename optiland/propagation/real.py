"""Helpers for real-ray propagation outside a surface trace."""

from __future__ import annotations

import optiland.backend as be


class _FixedDistanceGeometry:
    """Compatibility target that returns one fixed distance per ray."""

    def __init__(self, distance: float) -> None:
        """Store the signed propagation distance."""
        self.distance_value = be.array(distance)

    def distance(self, rays):
        """Return the stored distance for every input ray."""
        return be.ones_like(rays.x) * self.distance_value


def propagate_to_image_plane(rays, last_surface) -> None:
    """Propagate rays by the final surface's configured thickness.

    Surface tracing has already globalized the rays when this helper is called.
    The historical final-image call passed ``last_surface.thickness`` as a
    scalar ray parameter, so the compatibility target deliberately returns
    that same signed value for every ray. It is not a physical axial-plane
    intersection and performs no coordinate transform.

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

    target_geometry = _FixedDistanceGeometry(thickness)
    last_surface.material_post.propagation_model.propagate(rays, target_geometry)
