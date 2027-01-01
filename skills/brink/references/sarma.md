# Sarma's method with non-vertical slices

Format 0.6. Keys: `brink schema analysis`.

```yaml
analysis:
  methods: [sarma]                 # may be listed with spencer etc. on the same surface
  surface: {type: polyline, points: [[14, 2], [24, 3.5], [40, 10]]}   # ends on the ground
  sarma:
    boundary_angles: bisector      # vertical; or per interior vertex an angle (deg from +x) or null
    optimize_angles: false         # true: search the angles giving the lowest F (given numbers stay fixed)
    interslice_strength: average   # {cohesion: 10, friction_angle: 30}; or [[c, phi], ...] per point
```

The mass is cut into wedges by straight boundaries from each interior
vertex up to the ground; bases and boundaries are all at limiting
equilibrium with the same F (force equilibrium only). Only on a given
polyline (no search), dry or with a water table (Hu = 1, ponded water
included); not with loads, seismic, tension cracks, supports, weak layers,
r_u or seepage. Each result has `sarma_wedges` (boundaries, wedge weights,
forces, the critical acceleration at F = 1). A warning about a negative
normal or a tensile interslice force means the wedge system is not
admissible: say so and try other angles or `optimize_angles`. Optimised
angles come from a local search. On Slide2's Sarma problems #1 to #7 the
format gives Slide's F within 0.09%.
