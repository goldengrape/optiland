"""Helpers for real-ray propagation outside a surface trace."""

from __future__ import annotations

import optiland.backend as be


def propagate_to_image_plane(rays, last_surface) -> None:
    """Propagate rays to the image plane represented by last_surface.

    Surface tracing uses local coordinates, while the final image-plane
    propagation is called after the rays have been globalized. This helper
    constructs an explicit global plane, localizes the rays to that plane,
    delegates propagation to the material model, and restores global
    coordinates.

    The target position preserves the existing convention:
    last_surface.geometry.cs.z + last_surface.thickness.

    Args:
        rays: The real rays to propagate in-place.
        last_surface: The final surface whose thickness defines the target
            plane position.

    Raises:
        ValueError: If the image-plane thickness is not finite.
    """
    from optiland.coordinate_system import CoordinateSystem
    from optiland.geometries import Plane

    surface_z = float(be.to_numpy(last_surface.geometry.cs.z))
    thickness = float(be.to_numpy(last_surface.thickness))
    if not be.all(be.isfinite(be.array(thickness))):
        raise ValueError("Image-plane thickness must be finite.")

    target_geometry = Plane(CoordinateSystem(z=surface_z + thickness))
    target_geometry.localize(rays)
    last_surface.material_post.propagation_model.propagate(rays, target_geometry)
    target_geometry.globalize(rays)
