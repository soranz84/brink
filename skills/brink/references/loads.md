# Loads, seismic loading, failure direction, tension cracks, cohesion with depth

Keys: `brink schema loads`, `seismic`, `analysis`, `tension_crack`, `materials`.

## Surface loads, Hu, seismic loading and the failure direction (formats 0.3 to 0.6)

```yaml
brink: "0.6"
loads:                           # force per metre of slope width
  - {type: distributed, points: [[23, 27.75], [43, 27.75]], intensity: [20, 20]}   # kPa at each end
  - {type: distributed, points: [[80, 40], [70, 40]], intensity: [20, 40], direction: 270}
  - {type: point, point: [12, 8], magnitude: 13.2}              # kN/m, e.g. a line load (format 0.6)
  - {type: point, point: [30, 15], magnitude: 334, direction: 180}   # horizontal, toward -x
analysis:
  failure_direction: left_to_right   # or right_to_left; default auto (format 0.6)
water:
  water_table: [[0, 8], [50, 14]]
  hu: parallel_seepage           # or a number 0..1; default 1 (hydrostatic)
seismic:
  kh: 0.15                       # pseudo-static, horizontal (format 0.4)
  kv: 0.05                       # vertical, POSITIVE DOWNWARD (format 0.6); optional
```

Both ends of a load lie on the ground surface, on one straight piece of it
(split a load at the ground's vertices). The intensity varies linearly from
the first end to the second; `direction` is the direction the load acts, in
degrees counter-clockwise from +x (270, downwards, is the default). A
distributed load's intensity is per horizontal metre, also on sloping ground:
a pressure p normal to ground inclined at angle a is `intensity` p / cos(a)
with the normal as `direction`. A point load lies on the ground surface (or
on a vertical face); it acts on a slip surface only if it lies over the
sliding mass or on a face above the exit point (a wall): one beyond the
surface's ends is left out. Ask the user whether a load is characteristic or
design (factored) and say which; brink has no partial factors.

`failure_direction` states which way the mass moves (`left_to_right`: toward
+x). Without it brink takes it from the steepest ground segment, downhill;
give it whenever the ground is not one plain slope (a ditch, a step, a level
ground: brink then warns) and for a mass pushed uphill (passive earth
pressure). Every result reports `settings.failure_direction` (the direction
used and whether it came from the model or the geometry).
`hu: parallel_seepage` (format 0.3 called it `auto`) reduces the pore
pressure below a sloping water table to u = gamma_w h cos²(a), a the water
table's inclination; ask before using it (it assumes steady seepage parallel
to the water table).

`seismic.kh` puts a horizontal force kh x W at each slice's centroid, in the
direction of sliding, in every method. Ask the user for kh and where it comes
from (e.g. a design code's formula); report it with the result
(`settings.seismic_kh`). `seismic.kv` adds a vertical force kv x W at the
centroid, positive downward (negative: upward); the horizontal force stays
kh x W. Programs and codes differ in the sign convention of a vertical
coefficient: confirm the direction with the user. If the code asks for
both (e.g. upward and downward), run both and report the lower F.

## Tension cracks (format 0.6)

```yaml
tension_crack:
  depth: 2.5                 # m below the ground; or line: [[x, y], ...] = bottom of the crack zone
  water: dry                 # dry | full | pore_pressure | {fraction: 0.5} | {depth: 1.0} | {level: [[x, y], ...]}
  # unit_weight_water: 10    # optional; default water.unit_weight_water, else 9.81
```

A slip surface that reaches the bottom of the crack zone on its upper side
ends there in a vertical crack up to the ground; water in the crack pushes
with gamma_w h^2 / 2 at h/3 above its bottom. `water` is required: ask the
user (a crack full of water can lower F a lot). A surface lying wholly inside the zone gets the status
`inside_crack_zone`. Each critical surface reports `tension_crack` (x,
depth, water force); pass it on.

## Cohesion varying with depth (format 0.6)

```yaml
materials:
  soft_clay:
    unit_weight: 17
    cohesion: 12               # kPa at the top of the layer (or at the datum)
    friction_angle: 0          # undrained: s_u = cohesion + rate x depth
    cohesion_profile: {rate: 1.5}            # kPa per m of depth below the top of the layer
    # cohesion_profile: {rate: 1.5, datum: 10}   # depth below the elevation 10 m instead
```

c = cohesion + rate x depth at each slice base, the depth measured
vertically: below the top of the material's own layer above the base or
below `datum` (above the datum, c = cohesion). A negative rate (c falling
with depth) is allowed as long as c stays >= 0 in the material. Ask the user
where the depth is measured from; the two references differ wherever the top
of the layer is not level. Not with `anisotropic_linear`, weak layers, an
undrained rapid-drawdown material or a random cohesion in `reliability`.
