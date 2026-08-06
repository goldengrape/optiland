"""Simple performance baseline for Gradient 3 propagation."""

from __future__ import annotations

import argparse
import time

import numpy as np

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import Plane
from optiland.materials import GradientMaterial
from optiland.rays import RealRays


def benchmark(ray_count: int, repeats: int) -> tuple[float, float]:
    """Return mean and minimum propagation time for a ray count."""
    material = GradientMaterial(n0=1.52, nr2=-0.015, step_size=0.01)
    exit_geometry = Plane(CoordinateSystem())
    elapsed = []
    for _ in range(repeats):
        rays = RealRays(
            x=np.linspace(-0.2, 0.2, ray_count),
            y=np.zeros(ray_count),
            z=np.full(ray_count, -1.0),
            L=np.zeros(ray_count),
            M=np.zeros(ray_count),
            N=np.ones(ray_count),
            intensity=np.ones(ray_count),
            wavelength=np.full(ray_count, 0.55),
        )
        start = time.perf_counter()
        material.propagation_model.propagate(rays, exit_geometry)
        elapsed.append(time.perf_counter() - start)
    return float(np.mean(elapsed)), float(np.min(elapsed))


def main() -> None:
    """Run the 1/100/1000-ray baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive.")

    be.set_backend("numpy")
    print("backend=numpy model=GradientMaterial(n0=1.52,nr2=-0.015,step=0.01)")
    for ray_count in (1, 100, 1000):
        mean_seconds, minimum_seconds = benchmark(ray_count, args.repeats)
        print(
            f"rays={ray_count:4d} mean={mean_seconds:.6f}s min={minimum_seconds:.6f}s"
        )


if __name__ == "__main__":
    main()
