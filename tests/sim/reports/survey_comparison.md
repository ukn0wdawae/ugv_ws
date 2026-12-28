# Four-world short survey checks

See the [full survey comparison](full_survey_comparison.md) for the Hill descent,
Lake water exposure and per-world return outcomes.

The paired runs used seed 42, fixed frog and rover positions, LiDAR localization and
30 simulated seconds of search. The rover could finish an active hunt and return home
after that budget expired. The [graded runs](paired_short_s42.json) record actual elapsed
time, including these maneuvers. The analytical and semantic modes used the same camera,
world files, geometry code and navigation settings.

Both modes matched one of six frogs in each world, made no unmatched records and
returned home in all eight runs. These short trials cover startup, perception,
navigation, recording and homing. They cannot show a recall advantage, establish
full-route safety or demonstrate that the rover reached the Hill ridge.

| World | Mode | Map update (ms) | Masks fused | Mission (s) | Home error (m) |
|---|---|---:|---:|---:|---:|
| forest | analytical | 38.62 | 0 | 111.9 | 0.26 |
| forest | semantic | 42.80 | 483 | 125.1 | 0.25 |
| hill | analytical | 38.43 | 0 | 105.4 | 0.27 |
| hill | semantic | 42.58 | 385 | 101.9 | 0.24 |
| lake | analytical | 37.84 | 0 | 76.8 | 0.39 |
| lake | semantic | 43.56 | 288 | 77.5 | 0.28 |
| park | analytical | 34.28 | 0 | 81.1 | 0.27 |
| park | semantic | 37.83 | 464 | 117.3 | 0.26 |

Map time is the publication-count-weighted mean reported by the terrain node.
It excludes camera inference, projection callbacks, and any final partial reporting
window. Individual windows can exceed 45 ms. The mask count is measured at the
fusion node. The semantic Lake run logged a collision-monitor crash on teardown
after the grade had been written. The trial script now requests Nav2 lifecycle
shutdown before sending the launch-wide signal.

To repeat inside the simulation container with the [FP16 engine](../../../offroad_traversability_ml/README.md)
installed, run from the workspace root.

```bash
python3 tests/sim/run_semantic_surveys.py --seconds 30 --seed 42 \
  --worlds lake park forest hill --modes semantic analytical
```
