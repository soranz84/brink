# Methods

[README](https://github.com/soranz84/brink/blob/main/README.md) · [Using brink](https://github.com/soranz84/brink/blob/main/docs/usage.md) · [Methods](https://github.com/soranz84/brink/blob/main/docs/methods.md) · [Verification](https://github.com/soranz84/brink/blob/main/docs/verification.md) · [Development](https://github.com/soranz84/brink/blob/main/docs/development.md)

## Methods implemented

| Method | Status | Notes |
|---|---|---|
| Fellenius (ordinary method of slices) | implemented | diagnostic only |
| Bishop simplified | implemented, verified | fixed-point, tol 1e-12 |
| Spencer (Morgenstern–Price, constant λ) | implemented, verified | |
| GLE / Morgenstern–Price (half-sine λ) | implemented, verified | |
| Janbu simplified + corrected (f₀) | implemented, verified | d = arc-to-chord perpendicular, L = chord length |
| Sarma (1979), non-vertical slices (`sarma.py`) | implemented, verified on Slide's Sarma models; in the input format since 0.6 (given polyline) | #1–#7 on Slide's wedges within 0.025%, own angle optimisation within 0.09%; vertical slices (Sarma 1973, #8, #9) within 0.4%, not in the format |
| Tension crack (depth or polyline, dry or water-filled) | implemented, verified; in the input format since 0.6 | VP2 / #2, #56; GeoStudio SLOPE/W crack line dry and full −0.01% |
| Reinforcement (tieback, nail, geosynthetic, pile) | implemented; active/passive verified against the block closed form; nails (0.2), anchors, geotextiles and piles (0.6) in the input format | #54 pile 1.1932 vs 1.193 (force along the slip surface, as Slide's solved #049 shows); #106 Ito & Matsui within 0.62% |
| Planar wedge sweep / specified planes for reinforced walls | implemented | Janbu only; #47 0.8871 vs 0.890 (−0.3%); #48 0.8869 vs Slide 0.922 (−3.8%) but vs the original reference (Sheahan 2003) 0.887 |
| External point / distributed surface loads | implemented; in the input format since 0.3 (distributed) and 0.6 (point) | `loads.py`; Slide #47/#48; GeoStudio SLOPE/W surcharges, point loads, active/passive wedge within 0.1% |
| Water surfaces per material (water table, piezometric lines, Hu, Auto Hu = cos²α) | implemented, verified | Slide2 help, Water Parameters; #57 −0.3%, #27 +0.3% |
| Water-pressure grid (thin plate spline; TIN with local-TPS fallback) | implemented, verified | #10, #12, #13 pass; #12 Bishop 1.0664 vs 1.069, Spencer 1.0766 vs 1.079, GLE 1.0745 vs 1.077 (all −0.2%; slices in tension) |
| Finite-element seepage, steady (rift), from Slide's decks or brink's own input (format 0.5) | implemented; solver verified on Slide's meshes, own-format meshes checked | Groundwater manual: 14 of 18 comparable steady files on Slide's meshes; #002/#007 in format 0.5, mean head difference 6e-4 / 2.4e-3 of the range; #007 with strength added: F within 0.3% of Slide2 |
| Finite-element seepage, transient (rift.transient), on Slide's decks or brink's own input (format 0.6) | solver implemented and verified on Slide's meshes; own-format meshes checked against limits only | Terzaghi, Ferris and erfc analytical solutions; Groundwater manual #15–#21: 8 of 10 transient files pass at every stage end (#15, #16: 5 match Slide to 1e-4; #20, #21_1, #21_2 within 0.5%); format 0.6: unchanged boundaries keep the steady state, a long stage reaches the new one, F lies between the two steady states; no factor-of-safety benchmark |
| Power-curve strength τ = a(σn+d)^b + c | implemented, verified | iteration on base normal stress; #44/#45/#61 power-curve files within 0.2% |
| Non-circular surfaces: Spencer/GLE (any moment point), block search, path search, Monte-Carlo optimisation | implemented, verified on Slide's solved models | #7, #9, #18, #19, #46, #63 pass; Bishop only with a model axis |
| Composite surfaces (circle conforming to the lower boundary) | implemented, verified | general moment equilibrium about the circle centre; #22, #33 pass, #57 +0.27% |
| Pseudo-static seismic (k_h) | implemented, verified | VP4: 1.0156/0.9911/0.9867 vs 1.016/0.991/0.989 |
| Non-circular surfaces (specified polyline) | implemented, validated | all methods (Bishop and Ordinary about an axis); see below |
| Undrained strength increasing with depth (below the layer top or below a datum) | implemented, verified; in the input format since 0.6 (`cohesion_profile`; #23, #31, #73, #83, #84 converted equal the batch) | #23 1.1944 vs 1.192; #84 cz-5/10/15; #83 profile I; φ = 0 quadrature test |
| Rapid drawdown: Army Corps 2-stage, Duncan–Wright–Wong 3-stage, Lowe–Karafiath (`drawdown.py`) | implemented, verified on Slide's solved models; in the input format since 0.6 (circles; Bishop, Spencer, GLE; #95–#101 converted equal the batch) | #95, #96, #97, #98 pass; on Slide's circles −0.25…−0.0%; #99_3 (Corps #2 under ponded water) 1.5407 vs 1.534 (+0.44%); a Corps #1 angle given in the model (`corpeng_val`) is used; B-bar (#101 pass, #100 −0.7%) |
| Force-equilibrium methods Corps of Engineers #1/#2, Lowe–Karafiath | implemented (drawdown models); shear strength floored at zero, τ = max(0, c′ + σ′ tan φ′), as for Bishop, Janbu and Ordinary | #99_1/#99_2 inclinations equal Slide's; #51 Corps #2 1.4244 vs 1.422 (without the floor 1.3988), Lowe–Karafiath 1.2897 vs 1.288; of the other 28 force-method files only #59 (Lowe–Karafiath +0.3%, no published value) and #99_2 (+0.03%) change |
| Saturated unit weight below the water table | implemented, verified | Slide2 help, Unit Weight; #27 1.3960 vs 1.396 |
| Discrete strength functions, SHANSEP, Hoek–Brown | **not implemented** | models using them are refused |
| Ponded water / reservoir load on the slope | implemented, verified | equals buoyant-weight analysis (Bishop/Janbu 1e-4, Spencer/GLE 0.2%) |
| Mirror symmetry of horizontal forces | verified | seismic, point load, ponded water; all methods |
| Infinite-strength (slip-surface exclusion) zones | implemented | surfaces through them are not candidates |
| Search focus (point / tangent line) | implemented | #028 Example 1: 1.1275 vs 1.128 |
| Probabilistic sampling (Latin hypercube or random; uniform, truncated normal/lognormal, correlated c–φ; critical surface searched again per sample), format 0.6 | implemented; checked on Rocscience's Response Surface Examples 1 and 5 | 1000 samples, Bishop, circles: P_f 9.4% / 22.8% / 19.6% vs Slide's 100-sample 9% / 25% / 21% (inside their 95% intervals); mean F within two standard errors. Examples 2, 3, 4 and 6: no model published (`verification/response_surface.py`) |
| Probabilistic sampling and Taylor series against the literature (`verification/probabilistic_literature.py`) | checked on four Chowdhury & Xu (1995) surfaces and the Li & Lumb slope (Hassan & Wolff 1999) | 10000 samples, Bishop, fixed surfaces: P_f of all four within ±2 points of the paper (example 1 rebuilt from Ireland 1954: 1a 26.5% vs 26.6%, 1b 27.9% vs 27.4%); Li & Lumb β 2.330 vs 2.336 (±0.03) |

## Non-circular slip surfaces

`brink.geometry.PolylineSurface` is a general slip surface: slices are cut
vertically and each base is the chord between the surface's two points at the
slice edges, exactly as for a circle, so the slice machinery is shared.

Validated by two anchors that need no other software:

* **Closed form for a plane.** On a straight surface every method reduces to
  `F = [cL + W cos(alpha) tan(phi)] / [W sin(alpha)]`.  Bishop, Fellenius and
  Janbu (f0 = 1 for a plane) all return the analytic value to 1e-9 at 5, 10, 40,
  200 and 300 slices.
* **A circle described as a polyline.** Sampling the verified ACADS 1(a) circle
  and analysing it as non-circular returns the circular results to 1.4e-8.

Since 29 Nov 2026 **Spencer and GLE** solve a general surface with the
moment equation about any point (base-force moment arms of the general
formulation) and **Bishop and Ordinary** take moments about an axis point
(the model's axis, else the chord-midpoint rule observed in Slide's output;
see the overview report).  Until then only Janbu was available on a general
surface.

Non-circular searches (`brink/ncsearch.py`, used by the verification batch on
Slide's model files and, since input format 0.3, by brink's own input): block search (including multiple block
groups and downward projections), path search, a particle swarm
(`brink/pso.py`, free vertex spacing), Monte-Carlo surface optimisation with
vertex refinement and a BOBYQA polish (`brink/bobyqa.py`, brink's own
implementation of Powell 2009).  Weak layers (`brink/weaklayer.py`) and the
Anisotropic Linear strength model are supported in these searches. In
brink's own input the local optimisation runs one process per method
(`BRINK_WORKERS` caps the number); the methods are independent, so the result
does not depend on it.
