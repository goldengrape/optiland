"""Gradient-index material models."""

from __future__ import annotations

import math

import optiland.backend as be
from optiland.materials.base import BaseMaterial
from optiland.propagation.grin import GRINPropagation


class GradientMaterial(BaseMaterial):
    """Gradient 3 polynomial material.

    The refractive-index profile is expressed in the global
    millimeter coordinate system as

    n(x, y, z) = n0 + nr2*r2 + nr4*r4 + nr6*r6
                 + nz1*z + nz2*z2 + nz3*z3,

    where r2 = x2 + y2 and z is measured relative to z_reference.

    Args:
        n0: Base refractive index.
        nr2: Radial quadratic coefficient in mm^-2.
        nr4: Radial quartic coefficient in mm^-4.
        nr6: Radial sextic coefficient in mm^-6.
        nz1: Axial linear coefficient in mm^-1.
        nz2: Axial quadratic coefficient in mm^-2.
        nz3: Axial cubic coefficient in mm^-3.
        k0: Constant extinction coefficient. Defaults to zero.
        step_size: Fixed RK4 arc-length step in mm.
        max_steps: Maximum number of RK4 steps per ray.
        surface_tolerance: Exit-surface tolerance in mm.
        z_reference: Axial profile reference in mm.
    """

    def __init__(
        self,
        n0: float,
        nr2: float = 0.0,
        nr4: float = 0.0,
        nr6: float = 0.0,
        nz1: float = 0.0,
        nz2: float = 0.0,
        nz3: float = 0.0,
        k0: float = 0.0,
        step_size: float = 0.01,
        max_steps: int = 10000,
        surface_tolerance: float = 1e-6,
        z_reference: float = 0.0,
    ) -> None:
        """Initialize a Gradient 3 material."""
        coefficients = {
            "n0": n0,
            "nr2": nr2,
            "nr4": nr4,
            "nr6": nr6,
            "nz1": nz1,
            "nz2": nz2,
            "nz3": nz3,
            "k0": k0,
            "step_size": step_size,
            "surface_tolerance": surface_tolerance,
            "z_reference": z_reference,
        }
        for name, value in coefficients.items():
            value_float = self._finite_float(name, value)
            setattr(self, name, value_float)

        if self.n0 <= 0:
            raise ValueError("n0 must be positive.")
        if self.k0 < 0:
            raise ValueError("k0 must be non-negative.")
        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")
        if max_steps <= 0 or isinstance(max_steps, bool):
            raise ValueError("max_steps must be a positive integer.")
        if int(max_steps) != max_steps:
            raise ValueError("max_steps must be a positive integer.")
        if self.surface_tolerance <= 0:
            raise ValueError("surface_tolerance must be positive.")

        self.max_steps = int(max_steps)
        super().__init__(
            propagation_model=GRINPropagation(
                material=self,
                step_size=self.step_size,
                max_steps=self.max_steps,
                surface_tolerance=self.surface_tolerance,
            )
        )

    @staticmethod
    def _finite_float(name: str, value: float) -> float:
        """Convert and validate a scalar material parameter."""
        try:
            value_float = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a finite real number.") from exc
        if not math.isfinite(value_float):
            raise ValueError(f"{name} must be finite.")
        return value_float

    def _calculate_n(self, wavelength, **kwargs):
        """Return the wavelength-independent base index."""
        if be.is_array_like(wavelength):
            return be.full_like(wavelength, self.n0)
        return be.array(self.n0)

    def _calculate_k(self, wavelength, **kwargs):
        """Return the wavelength-independent extinction coefficient."""
        if be.is_array_like(wavelength):
            return be.full_like(wavelength, self.k0)
        return be.array(self.k0)

    def index_at(self, wavelength, x, y, z):
        """Return the Gradient 3 index at global coordinates."""
        del wavelength
        index, _, _, _ = self.index_and_gradient_at(x, y, z)
        return index

    @staticmethod
    def _global_coordinates(x, y, z, geometry):
        """Transform geometry-local coordinates into global coordinates."""
        translation, rotation = geometry.cs.get_effective_transform()
        return (
            translation[0]
            + rotation[0, 0] * x
            + rotation[0, 1] * y
            + rotation[0, 2] * z,
            translation[1]
            + rotation[1, 0] * x
            + rotation[1, 1] * y
            + rotation[1, 2] * z,
            translation[2]
            + rotation[2, 0] * x
            + rotation[2, 1] * y
            + rotation[2, 2] * z,
        )

    def index_at_geometry(self, wavelength, x, y, z, geometry):
        """Return the profile index after transforming to global coordinates."""
        del wavelength
        index, _, _, _ = self.index_and_gradient_at_geometry(x, y, z, geometry)
        return index

    def index_and_gradient_at_geometry(self, x, y, z, geometry):
        """Return the profile and gradient at a geometry-local position."""
        global_x, global_y, global_z = self._global_coordinates(x, y, z, geometry)
        return self.index_and_gradient_at(global_x, global_y, global_z)

    def index_and_gradient_at(self, x, y, z):
        """Return the index and analytic spatial gradient.

        Args:
            x: Global x-coordinate in millimeters.
            y: Global y-coordinate in millimeters.
            z: Global z-coordinate in millimeters.

        Returns:
            A tuple containing n, dn/dx, dn/dy, and dn/dz.
        """
        radial_squared = x**2 + y**2
        z_relative = z - self.z_reference
        radial_fourth = radial_squared**2
        radial_sixth = radial_squared**3

        index = (
            self.n0
            + self.nr2 * radial_squared
            + self.nr4 * radial_fourth
            + self.nr6 * radial_sixth
            + self.nz1 * z_relative
            + self.nz2 * z_relative**2
            + self.nz3 * z_relative**3
        )
        radial_gradient = (
            2 * self.nr2 + 4 * self.nr4 * radial_squared + 6 * self.nr6 * radial_fourth
        )
        gradient_x = radial_gradient * x
        gradient_y = radial_gradient * y
        gradient_z = self.nz1 + 2 * self.nz2 * z_relative + 3 * self.nz3 * z_relative**2
        return index, gradient_x, gradient_y, gradient_z

    def to_dict(self):
        """Serialize the material and nested propagation configuration."""
        data = super().to_dict()
        data.update(
            {
                "n0": self.n0,
                "nr2": self.nr2,
                "nr4": self.nr4,
                "nr6": self.nr6,
                "nz1": self.nz1,
                "nz2": self.nz2,
                "nz3": self.nz3,
                "k0": self.k0,
                "z_reference": self.z_reference,
            }
        )
        return data

    @classmethod
    def from_dict(cls, data):
        """Deserialize a Gradient 3 material."""
        propagation_data = data.get("propagation_model") or {}
        return cls(
            n0=data["n0"],
            nr2=data.get("nr2", 0.0),
            nr4=data.get("nr4", 0.0),
            nr6=data.get("nr6", 0.0),
            nz1=data.get("nz1", 0.0),
            nz2=data.get("nz2", 0.0),
            nz3=data.get("nz3", 0.0),
            k0=data.get("k0", 0.0),
            step_size=propagation_data.get("step_size", data.get("step_size", 0.01)),
            max_steps=propagation_data.get("max_steps", data.get("max_steps", 10000)),
            surface_tolerance=propagation_data.get(
                "surface_tolerance", data.get("surface_tolerance", 1e-6)
            ),
            z_reference=data.get("z_reference", 0.0),
        )
