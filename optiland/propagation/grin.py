"""Gradient-index propagation model configuration."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from optiland.propagation.base import BasePropagationModel

if TYPE_CHECKING:
    from optiland.geometries.base import BaseGeometry
    from optiland.materials.base import BaseMaterial
    from optiland.rays.real_rays import RealRays


class GRINPropagation(BasePropagationModel):
    """Configuration for fixed-step Gradient 3 propagation."""

    supports_paraxial = False

    def __init__(
        self,
        material: BaseMaterial,
        step_size: float = 0.01,
        max_steps: int = 10000,
        surface_tolerance: float = 1e-6,
    ) -> None:
        """Initialize the GRIN propagation configuration."""
        self.material = material
        self.step_size = self._positive_float("step_size", step_size)
        self.surface_tolerance = self._positive_float(
            "surface_tolerance", surface_tolerance
        )
        if max_steps <= 0 or isinstance(max_steps, bool):
            raise ValueError("max_steps must be a positive integer.")
        if int(max_steps) != max_steps:
            raise ValueError("max_steps must be a positive integer.")
        self.max_steps = int(max_steps)

    @staticmethod
    def _positive_float(name: str, value: float) -> float:
        """Validate a finite positive scalar."""
        try:
            value_float = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a finite positive number.") from exc
        if not math.isfinite(value_float) or value_float <= 0:
            raise ValueError(f"{name} must be finite and positive.")
        return value_float

    def propagate(self, rays: RealRays, exit_geometry: BaseGeometry) -> None:
        """Propagate rays through the Gradient 3 material."""
        del rays, exit_geometry
        raise NotImplementedError("GRIN RK4 propagation is not implemented yet.")

    def to_dict(self) -> dict:
        """Serialize propagation parameters."""
        return {
            "class": self.__class__.__name__,
            "step_size": self.step_size,
            "max_steps": self.max_steps,
            "surface_tolerance": self.surface_tolerance,
        }

    @classmethod
    def from_dict(cls, data: dict, material: BaseMaterial) -> GRINPropagation:
        """Deserialize propagation parameters and rebind the material."""
        return cls(
            material=material,
            step_size=data.get("step_size", 0.01),
            max_steps=data.get("max_steps", 10000),
            surface_tolerance=data.get("surface_tolerance", 1e-6),
        )
