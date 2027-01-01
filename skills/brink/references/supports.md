# Soil nails, anchors, geotextiles and piles

Keys: `brink schema supports`.

## Soil nails (format 0.2)

One entry per row, heads on the ground surface:

```yaml
supports:
  - {type: soil_nail, name: upper, head: [12.5, 11.25], inclination: 15, length: 8,
     spacing: 1.5, tensile_capacity: 349.7, bond_strength: 31.4}   # optional: plate_capacity
```

A nail is passive and pulls along its axis with min(tensile_capacity,
plate_capacity, bond_strength x its length beyond the slip surface) divided by
the spacing. `inclination` is in degrees below the horizontal, pointing into the
slope; capacities are per nail (kN, kN per m). Ask the user whether the
capacities are characteristic or design (factored) values and say which they
are in the report.

## Anchors (format 0.6)

```yaml
supports:
  - {type: anchor, name: row 1, head: [20, 12], inclination: 20, length: 8, spacing: 2,
     tensile_capacity: 1000, bond_strength: 200, bond_length: 3,   # kN, kN/m, m from the tip
     application: active}       # or passive (required); force_direction: parallel (default) | tangent | bisector
```

The head lies on the ground surface (or a wall face); the anchor points into
the slope. Without `bond_strength`/`bond_length` it is end-anchored
(min(tensile, plate)). `application` is required and matters: `active`
applies the force to the mass (prestressed anchors), `passive` adds it to the
shear resistance, divided by F. Ask the user which; give design (factored)
capacities if they ask for a design check. Results list the force of every
anchor and nail crossing the critical surface and which capacity governed
(`support_forces`); report them.

## Geotextiles (format 0.6)

```yaml
supports:
  - {type: geotextile, name: layer 1, points: [[8.7, 14.7], [15, 14.7]],   # face end first
     tensile_strength: 10, anchorage: face, connection_strength: 40,       # kN/m; none | face | embedded | both
     interface_friction_angle: 28, adhesion: 0, coverage: 100,             # deg, kPa, %
     application: passive}                                                  # or active (required)
```

The force is the smallest of the tensile strength, the pull-out resistance
beyond the slip surface (none if that end is anchored) and the stripping
resistance inside the mass (plus the connection strength at an anchored face
end), from the interface shear a + sigma_v' tan(delta) on both faces. Ask
the user for the anchorage, the interface properties and active or passive;
never assume them. Results report each layer's force and what governed it.

## Piles (format 0.6)

```yaml
supports:
  - {type: pile, name: row A, points: [[9, 4], [9, -2]], spacing: 1.0,   # top first, m
     failure_mode: shear, shear_capacity: 10.7,                           # kN per pile
     application: passive}                                                 # or active (required)
  # failure_mode: efw        -> equivalent_fluid_unit_weight (kN/m3), top_pressure (kPa), force_location
  # failure_mode: ito_matsui -> diameter (m, < spacing), force_location (intersection | centroid)
```

The force acts along the slip surface at the crossing, against sliding.
Shear is verified against Slide; Ito & Matsui agrees with Slide within about
2% in force (0.4% in F) on one problem; EFW is checked against its formula
only: say so when reporting a result that depends on a pile.
