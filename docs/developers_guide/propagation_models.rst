.. _propagation_models:

Propagation Models
==================

A propagation model owns the distance calculation, optical path accumulation,
absorption, and direction normalization for a material. A surface only orders
propagation, aperture clipping, and the surface interaction.

Common interface
----------------

Every model implements::

    propagate(rays, exit_geometry) -> None

The method changes ``RealRays`` in place and stops each ray at
``exit_geometry``. ``exit_geometry`` is expressed in the local coordinate
system used during the surface trace. A model must not be called with the old
numeric-distance interface.

Direct final-image propagation constructs a target plane through the historical
endpoint obtained from ``last_surface.thickness``. Homogeneous propagation
therefore preserves the historical update ``position += thickness * direction``,
while position-dependent propagation can decrease its remaining distance to a
bounded exit geometry. The fixed-distance target is a private compatibility
adapter, not a general public image-surface geometry. Non-finite thickness is
rejected before the ray state is changed.

For a transmissive last surface, the helper uses ``material_post``. For a
reflective last surface, it uses the incident ``material_pre``; a reflective
surface without that material is rejected before the ray state is changed.
Homogeneous propagation keeps the historical signed-thickness behavior and uses
absolute geometric path for OPD and absorption. The Gradient 3 image-plane
adapter supports finite non-negative thickness only: zero thickness is a
successful no-op, and non-positive global ``N`` is rejected before propagation.

``HomogeneousPropagation`` follows the straight ray to the exit geometry. It
adds the refractive index multiplied by physical geometric path length to
``rays.opd`` and applies the material extinction coefficient with

.. math::

   I = I_0 \exp\left(-\frac{4\pi k}{\lambda} \, |t|\,||direction||\,10^3\right),

where ``t`` is the signed ray parameter, direction need not be unit length,
and wavelength is in micrometers.

Position-aware material indices
--------------------------------

``BaseMaterial.index_at(wavelength, x, y, z)`` is the boundary-index lookup.
The default implementation returns ``n(wavelength)``, so ordinary materials
keep their existing behavior. A spatial material overrides this method and
may also provide an analytic gradient for its propagation model. The coordinate
meaning of a direct ``index_at`` call is defined by the material; the base
implementation does not perform a coordinate transform. Surface interactions
use ``index_at_geometry`` when a material needs to map surface-local positions
into its profile frame. ``GradientMaterial`` defines that profile frame as the
global millimeter coordinate system.

Gradient 3 material
-------------------

``GradientMaterial`` implements the Gradient 3 polynomial

.. math::

   n(x,y,z) = n_0 + n_{r2}\rho^2 + n_{r4}\rho^4 + n_{r6}\rho^6
              + n_{z1}\zeta + n_{z2}\zeta^2 + n_{z3}\zeta^3,

where ``rho2 = x**2 + y**2`` and
``zeta = z - z_reference``. The refractive index is dimensionless. The
coefficient units are:

* ``nr2``: mm^-2; ``nr4``: mm^-4; ``nr6``: mm^-6;
* ``nz1``: mm^-1; ``nz2``: mm^-2; ``nz3``: mm^-3;
* ``z_reference``: mm; ``step_size`` and ``surface_tolerance``: mm.

A simple rod-like axial system can be traced as follows::

    from optiland.coordinate_system import CoordinateSystem
    from optiland.geometries import Plane
    from optiland.materials import GradientMaterial
    from optiland.rays import RealRays

    rod = GradientMaterial(
        n0=1.52,
        nr2=-0.015,
        nz1=0.0,
        step_size=0.01,
        max_steps=10000,
        surface_tolerance=1e-6,
    )
    rays = RealRays(
        x=[0.2, -0.2], y=[0.0, 0.0], z=[-10.0, -10.0],
        L=[0.0, 0.0], M=[0.0, 0.0], N=[1.0, 1.0],
        intensity=[1.0, 1.0], wavelength=[0.55, 0.55],
    )
    rod.propagation_model.propagate(rays, Plane(CoordinateSystem()))

The solver uses arc length ``s`` and momentum ``p = n * direction``:

.. math::

   \frac{d\mathbf r}{ds} = \frac{\mathbf p}{n},\qquad
   \frac{d\mathbf p}{ds} = \nabla n,\qquad
   \frac{d\mathrm{OPL}}{ds} = n.

It applies vectorized fixed-step RK4 updates. The last step is shortened by
bisection when its chord crosses a plane or a centered, untilted spherical
exit surface. Each ray can finish at a different step; rays that fail do not
stop the other rays in the batch.

The default ``k0`` is zero. If a nonzero constant ``k0`` is supplied, the
solver applies the same extinction law over the geometric arc length of the
ray. The optical path is still integrated separately through ``n``. The
propagation model is the single runtime owner of ``step_size``, ``max_steps``,
and ``surface_tolerance``; the material exposes read-only views of those
values. Nested propagation settings are authoritative during deserialization,
while legacy top-level settings are read only as a compatibility fallback.

Coordinate and validity constraints
-----------------------------------

The Gradient 3 profile uses one global ``x``, ``y``, and ``z`` coordinate frame. It
does not create a separate material coordinate system. Surface-local ray
coordinates are transformed into this frame for boundary and propagation
queries. In the MVP, the effective GRIN exit transform must have zero ``x`` and ``y``
translation and an identity rotation. The check includes all referenced
coordinate systems through ``get_effective_transform()``. An effective axial
``z`` translation is allowed; effective decenter or rotation is rejected. Rays must
travel in the forward direction (positive local ``N``), and the index must
remain finite and positive at all RK4 evaluation points.
The frame restriction uses fixed strict translation and rotation tolerances;
changing ``surface_tolerance`` only changes exit-event refinement and cannot
relax the coordinate-frame restriction.

Torch execution currently supports forward evaluation; material coefficients,
step settings, and image-plane thickness are converted to scalar control
values and are not differentiable parameters.

Gradient 3 propagation does not support paraxial tracing. Batches containing
a non-positive local ``N`` are rejected before ray state is modified. An exit that
cannot be reached within ``max_steps`` is a per-ray failure. A successful exit
must satisfy the declared geometric residual tolerance; an unresolved event is
also a per-ray failure. A failed ray has zero intensity and ``NaN`` position,
direction, and OPD; other rays continue. Homogeneous propagation uses the
same failed-ray state.
Invalid wavelengths, initial OPD,
local index, gradients, extinction, final direction, or attenuation cannot
produce a successful ray. Invalid constructor parameters raise ``TypeError`` or
``ValueError`` with the parameter name in the message.

Performance baseline
--------------------

Run the small NumPy benchmark from the repository root with::

    .venv\Scripts\\python.exe docs\developers_guide\\grin_performance.py

It reports the mean time for 1, 100, and 1000 rays. The script is a repeatable
smoke baseline, not a cross-machine performance claim; record Python, NumPy,
backend, CPU, and the model parameters with any comparison.