"""Fixed-step RK4 propagation for Gradient 3 materials."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.propagation.base import BasePropagationModel

if TYPE_CHECKING:
    from optiland.geometries.base import BaseGeometry
    from optiland.materials.base import BaseMaterial
    from optiland.rays.real_rays import RealRays


class _GeometryProbe:
    """Minimal ray-shaped object used for geometry intersection queries."""

    def __init__(self, x, y, z, L, M, N) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.L = L
        self.M = M
        self.N = N


class GRINPropagation(BasePropagationModel):
    """Propagate rays through a Gradient 3 material with fixed-step RK4."""

    supports_paraxial = False
    _FRAME_TRANSLATION_TOLERANCE = 1e-12
    _FRAME_ROTATION_TOLERANCE = 1e-12

    def __init__(
        self,
        material: BaseMaterial,
        step_size: float = 0.01,
        max_steps: int = 10000,
        surface_tolerance: float = 1e-6,
    ) -> None:
        """Initialize the GRIN propagation model."""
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
        """Propagate rays in-place until they intersect exit_geometry.

        The state uses arc length s, position r, momentum p = n * direction,
        and optical path length. A fixed-step vectorized RK4 update is used.
        The final step is shortened by vectorized bisection when its chord
        intersects the exit geometry.

        Args:
            rays: Real rays to propagate in-place.
            exit_geometry: Geometry at which each ray must terminate.

        Raises:
            ValueError: If the trace is reverse-directed or the GRIN frame is
                decentered or tilted.
        """
        self._validate_exit_geometry(exit_geometry)
        if be.any(rays.N <= 0):
            raise ValueError("GRIN propagation only supports forward tracing.")

        x, y, z = be.copy(rays.x), be.copy(rays.y), be.copy(rays.z)
        norm = be.sqrt(rays.L**2 + rays.M**2 + rays.N**2)
        initial_valid = (
            be.isfinite(x)
            & be.isfinite(y)
            & be.isfinite(z)
            & be.isfinite(rays.L)
            & be.isfinite(rays.M)
            & be.isfinite(rays.N)
            & be.isfinite(norm)
            & (norm > 0)
            & be.isfinite(rays.w)
            & (rays.w > 0)
            & be.isfinite(rays.opd)
        )
        direction_x = rays.L / be.where(norm > 0, norm, be.ones_like(norm))
        direction_y = rays.M / be.where(norm > 0, norm, be.ones_like(norm))
        direction_z = rays.N / be.where(norm > 0, norm, be.ones_like(norm))

        index, gradient_x, gradient_y, gradient_z = (
            self.material.index_and_gradient_at_geometry(x, y, z, exit_geometry)
        )
        index_valid = self._valid_index_and_gradient(
            index, gradient_x, gradient_y, gradient_z
        )
        valid = initial_valid & index_valid
        safe_index = be.where(valid, index, be.ones_like(index))
        px = safe_index * direction_x
        py = safe_index * direction_y
        pz = safe_index * direction_z

        failed = be.logical_not(valid)
        at_exit = valid & self._at_exit(
            exit_geometry,
            x,
            y,
            z,
            direction_x,
            direction_y,
            direction_z,
        )
        active = valid & ~at_exit
        optical_path = be.copy(rays.opd)
        geometric_path = be.zeros_like(optical_path)

        for _ in range(self.max_steps):
            if not be.any(active):
                break

            candidate = self._rk4_step(
                x, y, z, px, py, pz, self.step_size, exit_geometry
            )
            (
                candidate_x,
                candidate_y,
                candidate_z,
                candidate_px,
                candidate_py,
                candidate_pz,
                candidate_opl,
                candidate_valid,
            ) = candidate
            crossing = active & self._segment_hits(
                exit_geometry,
                x,
                y,
                z,
                candidate_x,
                candidate_y,
                candidate_z,
            )
            invalid_without_exit = active & ~crossing & ~candidate_valid
            failed = failed | invalid_without_exit

            if be.any(crossing):
                event = self._refine_exit(
                    exit_geometry,
                    x,
                    y,
                    z,
                    px,
                    py,
                    pz,
                    crossing,
                )
                (
                    event_x,
                    event_y,
                    event_z,
                    event_px,
                    event_py,
                    event_pz,
                    event_opl,
                    event_length,
                    event_failed,
                ) = event
                update_event = crossing & ~event_failed
                failed = failed | (crossing & event_failed)
                x = be.where(update_event, event_x, x)
                y = be.where(update_event, event_y, y)
                z = be.where(update_event, event_z, z)
                px = be.where(update_event, event_px, px)
                py = be.where(update_event, event_py, py)
                pz = be.where(update_event, event_pz, pz)
                optical_path = be.where(
                    update_event, optical_path + event_opl, optical_path
                )
                geometric_path = be.where(
                    update_event, geometric_path + event_length, geometric_path
                )
                active = active & ~crossing

            update_regular = active & ~invalid_without_exit
            x = be.where(update_regular, candidate_x, x)
            y = be.where(update_regular, candidate_y, y)
            z = be.where(update_regular, candidate_z, z)
            px = be.where(update_regular, candidate_px, px)
            py = be.where(update_regular, candidate_py, py)
            pz = be.where(update_regular, candidate_pz, pz)
            optical_path = be.where(
                update_regular, optical_path + candidate_opl, optical_path
            )
            geometric_path = be.where(
                update_regular, geometric_path + self.step_size, geometric_path
            )
            active = update_regular

        failed = failed | active
        final_index = self.material.index_at_geometry(rays.w, x, y, z, exit_geometry)
        final_valid = (
            be.isfinite(final_index)
            & (final_index > 0)
            & be.isfinite(optical_path)
            & be.isfinite(rays.w)
            & (rays.w > 0)
        )
        failed = failed | (~failed & ~final_valid)
        safe_final_index = be.where(final_valid, final_index, be.ones_like(final_index))
        direction_l = px / safe_final_index
        direction_m = py / safe_final_index
        direction_n = pz / safe_final_index
        direction_norm = be.sqrt(direction_l**2 + direction_m**2 + direction_n**2)
        direction_valid = be.isfinite(direction_norm) & (direction_norm > 0)
        safe_direction_norm = be.where(
            direction_valid, direction_norm, be.ones_like(direction_norm)
        )
        wavelength_valid = be.isfinite(rays.w) & (rays.w > 0)
        safe_wavelength = be.where(wavelength_valid, rays.w, be.ones_like(rays.w))
        extinction = self.material.k(rays.w)
        extinction_valid = be.isfinite(extinction) & (extinction >= 0)
        safe_extinction = be.where(
            extinction_valid, extinction, be.zeros_like(extinction)
        )
        attenuation = be.exp(
            -4 * be.pi * safe_extinction * geometric_path * 1e3 / safe_wavelength
        )
        final_valid = (
            final_valid
            & direction_valid
            & wavelength_valid
            & extinction_valid
            & be.isfinite(attenuation)
        )
        failed = failed | be.logical_not(final_valid)
        final_l = direction_l / safe_direction_norm
        final_m = direction_m / safe_direction_norm
        final_n = direction_n / safe_direction_norm

        nan_x = be.full_like(rays.x, be.nan)
        rays.x = be.where(failed, nan_x, x)
        rays.y = be.where(failed, nan_x, y)
        rays.z = be.where(failed, nan_x, z)
        rays.L = be.where(failed, nan_x, final_l)
        rays.M = be.where(failed, nan_x, final_m)
        rays.N = be.where(failed, nan_x, final_n)
        rays.opd = be.where(failed, nan_x, optical_path)
        rays.i = be.where(failed, be.zeros_like(rays.i), rays.i * attenuation)
        rays.is_normalized = True

    def _validate_exit_geometry(self, exit_geometry: BaseGeometry) -> None:
        """Reject unsupported effective decentered and tilted GRIN frames."""
        coordinate_system = getattr(exit_geometry, "cs", None)
        if coordinate_system is None:
            raise TypeError("exit_geometry must provide a coordinate system.")

        try:
            translation, rotation = coordinate_system.get_effective_transform()
        except AttributeError as exc:
            raise TypeError(
                "exit_geometry.cs must provide get_effective_transform()."
            ) from exc

        translation = be.to_numpy(translation)
        rotation = be.to_numpy(rotation)
        if (
            max(abs(float(translation[0])), abs(float(translation[1])))
            > self._FRAME_TRANSLATION_TOLERANCE
        ):
            raise ValueError(
                "GRIN propagation requires a centered, untilted effective frame; "
                f"effective x/y translation={translation[:2]} is unsupported."
            )

        rotation_error = max(
            abs(float(rotation[row, column]) - float(row == column))
            for row in range(3)
            for column in range(3)
        )
        if rotation_error > self._FRAME_ROTATION_TOLERANCE:
            raise ValueError(
                "GRIN propagation requires a centered, untilted effective frame; "
                f"effective rotation error={rotation_error} is unsupported."
            )

    @staticmethod
    def _valid_index_and_gradient(index, gradient_x, gradient_y, gradient_z):
        """Return the per-ray validity mask for material evaluation."""
        return (
            be.isfinite(index)
            & (index > 0)
            & be.isfinite(gradient_x)
            & be.isfinite(gradient_y)
            & be.isfinite(gradient_z)
        )

    def _derivatives(self, x, y, z, px, py, pz, geometry):
        """Evaluate the arc-length differential equations."""
        index, gradient_x, gradient_y, gradient_z = (
            self.material.index_and_gradient_at_geometry(x, y, z, geometry)
        )
        valid = self._valid_index_and_gradient(
            index, gradient_x, gradient_y, gradient_z
        )
        valid = (
            valid
            & be.isfinite(x)
            & be.isfinite(y)
            & be.isfinite(z)
            & be.isfinite(px)
            & be.isfinite(py)
            & be.isfinite(pz)
        )
        safe_index = be.where(valid, index, be.ones_like(index))
        safe_gradient_x = be.where(valid, gradient_x, be.zeros_like(gradient_x))
        safe_gradient_y = be.where(valid, gradient_y, be.zeros_like(gradient_y))
        safe_gradient_z = be.where(valid, gradient_z, be.zeros_like(gradient_z))
        return (
            px / safe_index,
            py / safe_index,
            pz / safe_index,
            safe_gradient_x,
            safe_gradient_y,
            safe_gradient_z,
            safe_index,
            valid,
        )

    def _rk4_step(self, x, y, z, px, py, pz, step, geometry):
        """Perform one vectorized RK4 step."""
        k1 = self._derivatives(x, y, z, px, py, pz, geometry)
        k2 = self._derivatives(
            x + 0.5 * step * k1[0],
            y + 0.5 * step * k1[1],
            z + 0.5 * step * k1[2],
            px + 0.5 * step * k1[3],
            py + 0.5 * step * k1[4],
            pz + 0.5 * step * k1[5],
            geometry,
        )
        k3 = self._derivatives(
            x + 0.5 * step * k2[0],
            y + 0.5 * step * k2[1],
            z + 0.5 * step * k2[2],
            px + 0.5 * step * k2[3],
            py + 0.5 * step * k2[4],
            pz + 0.5 * step * k2[5],
            geometry,
        )
        k4 = self._derivatives(
            x + step * k3[0],
            y + step * k3[1],
            z + step * k3[2],
            px + step * k3[3],
            py + step * k3[4],
            pz + step * k3[5],
            geometry,
        )

        factor = step / 6.0
        new_x = x + factor * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        new_y = y + factor * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        new_z = z + factor * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        new_px = px + factor * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        new_py = py + factor * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4])
        new_pz = pz + factor * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5])
        optical_path = factor * (k1[6] + 2 * k2[6] + 2 * k3[6] + k4[6])
        valid = k1[7] & k2[7] & k3[7] & k4[7]
        valid = valid & be.isfinite(optical_path)
        return (
            new_x,
            new_y,
            new_z,
            new_px,
            new_py,
            new_pz,
            optical_path,
            valid,
        )

    def _segment_hits(self, geometry, x0, y0, z0, x1, y1, z1):
        """Check whether each chord intersects the exit geometry."""
        chord_x = x1 - x0
        chord_y = y1 - y0
        chord_z = z1 - z0
        chord_length = be.sqrt(chord_x**2 + chord_y**2 + chord_z**2)
        safe_length = be.where(
            chord_length > 0, chord_length, be.ones_like(chord_length)
        )
        probe = _GeometryProbe(
            x0,
            y0,
            z0,
            chord_x / safe_length,
            chord_y / safe_length,
            chord_z / safe_length,
        )
        distance = geometry.distance(probe)
        return (
            be.isfinite(distance)
            & (distance >= -self.surface_tolerance)
            & (distance <= chord_length + self.surface_tolerance)
        )

    def _at_exit(self, geometry, x, y, z, direction_x, direction_y, direction_z):
        """Return the rays whose current position is already on the exit."""
        probe = _GeometryProbe(x, y, z, direction_x, direction_y, direction_z)
        distance = geometry.distance(probe)
        return be.isfinite(distance) & (be.abs(distance) <= self.surface_tolerance)

    def _refine_exit(self, geometry, x, y, z, px, py, pz, crossing):
        """Bisect and re-integrate the final RK4 step at the exit."""
        iterations = max(
            4,
            int(math.ceil(math.log2(self.step_size / self.surface_tolerance))) + 2,
        )
        low = be.zeros_like(x)
        high = be.ones_like(x)

        for _ in range(iterations):
            middle = 0.5 * (low + high)
            candidate = self._rk4_step(
                x, y, z, px, py, pz, self.step_size * middle, geometry
            )
            candidate_hit = self._segment_hits(
                geometry, x, y, z, candidate[0], candidate[1], candidate[2]
            )
            candidate_invalid = ~candidate[7]
            high_update = candidate_hit | candidate_invalid
            low = be.where(crossing & ~high_update, middle, low)
            high = be.where(crossing & high_update, middle, high)

        event = None
        distance = be.full_like(x, be.nan)
        for _ in range(2):
            event = self._rk4_step(x, y, z, px, py, pz, self.step_size * high, geometry)
            chord_x = event[0] - x
            chord_y = event[1] - y
            chord_z = event[2] - z
            chord_length = be.sqrt(chord_x**2 + chord_y**2 + chord_z**2)
            safe_length = be.where(
                chord_length > 0, chord_length, be.ones_like(chord_length)
            )
            probe = _GeometryProbe(
                x,
                y,
                z,
                chord_x / safe_length,
                chord_y / safe_length,
                chord_z / safe_length,
            )
            distance = geometry.distance(probe)
            valid_event = be.isfinite(distance) & event[7]
            fraction = be.clip(
                distance / safe_length,
                be.zeros_like(distance),
                be.ones_like(distance),
            )
            high = be.where(crossing & valid_event, high * fraction, high)

        event = self._rk4_step(x, y, z, px, py, pz, self.step_size * high, geometry)
        chord_x = event[0] - x
        chord_y = event[1] - y
        chord_z = event[2] - z
        chord_length = be.sqrt(chord_x**2 + chord_y**2 + chord_z**2)
        safe_length = be.where(
            chord_length > 0, chord_length, be.ones_like(chord_length)
        )
        probe = _GeometryProbe(
            x,
            y,
            z,
            chord_x / safe_length,
            chord_y / safe_length,
            chord_z / safe_length,
        )
        distance = geometry.distance(probe)
        residual = be.abs(distance - chord_length)
        event_valid = (
            be.isfinite(distance)
            & be.isfinite(chord_length)
            & (chord_length > 0)
            & (distance >= -self.surface_tolerance)
            & (distance <= chord_length + self.surface_tolerance)
            & (residual <= self.surface_tolerance)
            & event[7]
        )
        event_failed = crossing & ~event_valid
        return (
            event[0],
            event[1],
            event[2],
            event[3],
            event[4],
            event[5],
            event[6],
            self.step_size * high,
            event_failed,
        )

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
