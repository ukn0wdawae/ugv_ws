# Four full surveys with and without semantic terrain costs

With semantic fusion the rover matched **24 of 24 frogs** and returned within
**0.28 m of home in all four worlds**. Geometry alone matched 23 of 24 and
returned home in Forest and Park. The largest difference was in mission completion
on Hill and Lake. These results describe one fixed layout per world.

| World | Mode | Matched | Visual | Mean XY error (m) | Mission (s) | Home distance (m) | Map update (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Forest | analytical | 6/6 | 4 | 0.20 | 1127.5 | 0.25 | 37.49 |
| Forest | semantic | 6/6 | 4 | 0.15 | 953.3 | 0.28 | 39.16 |
| Hill | analytical | 5/6 | 4 | 0.77 | 2262.2 | 38.18 | 34.96 |
| Hill | semantic | 6/6 | 4 | 0.80 | 2395.5 | 0.25 | 39.60 |
| Lake | analytical | 6/6 | 4 | 0.59 | 814.9 | Aborted | 36.68 |
| Lake | semantic | 6/6 | 6 | 0.66 | 1825.2 | 0.28 | 39.24 |
| Park | analytical | 6/6 | 5 | 0.24 | 944.2 | 0.26 | 34.46 |
| Park | semantic | 6/6 | 4 | 0.35 | 1277.9 | 0.25 | 36.18 |

Across the four worlds, semantic runs produced 18 visual confirmations and
analytical runs produced 17. The terrain node received 25,236 masks. Mean map
update time rose from 35.69 to 38.76 ms when pooling all reported updates by mode.
See the [LaTeX subsection](semantic_ablation.tex) for a compact paper summary.

## What happened on the route

- **Forest.** Both runs matched all six frogs and returned home. With semantic fusion the
  rover spent 1.3 s in tall grass and finished 174.2 s earlier. The analytical run logged
  no grass contact. A single pair cannot establish that the grass crossing saved time.
- **Hill.** Both rovers climbed from 2.45 m to above 13 m. The analytical run recorded six
  frogs, but one estimate was 2.06 m from the nearest true position, just beyond the
  grading radius. During descent the rover recovered from a slope stall, logged repeated
  LiDAR matching failures and ended 38.18 m from home. With fusion it returned within
  0.25 m. The controller still reported an unresolved acoustic lead, but the independent
  grader matched six distinct targets.
- **Lake.** Both runs matched six frogs. The analytical rover spent 37.9 s in mud,
  entered the water zone and triggered a capsize abort at 112.4° of tilt. The last
  telemetry report counted 1.5 s in water. The semantic rover spent 10.8 s in mud,
  logged no water entry and returned within 0.28 m.
- **Park.** Both runs matched all six frogs and returned home. The analytical rover
  finished 333.7 s earlier and visually confirmed one more frog. Nav2's
  `smoother_server` exited with signal 11 during analytical teardown after the
  grade was saved, despite a successful lifecycle shutdown response. The run
  completed and the grade reproduced from the saved survey.

## How to read the results

The [paired grades](paired_full_s42.json) cover one run per mode and world at seed 42.
All runs used the same fixed spawn and frog positions within each world, GPS-denied
LiDAR localization, the same camera and geometry pipeline, and a 3,600 s simulated
search budget. Each world had six frogs. In semantic mode the terrain node also used
projected SegFormer-B0 masks and confidence from the [Gazebo FP16 model](../../../offroad_traversability_ml/reports/sim_adaptation/sim_adaptation_report.md).
The semantic batch ran first. Scheduling, sensor noise and differences in the route
can affect the result even with a fixed seed.

The [offline grader](../../../src/ugv_main/ugv_coqui_behavior/ugv_coqui_behavior/eval_survey.py)
pairs each record with the nearest unmatched true frog within 2 m horizontally. Visual
confirmations are a subset of matches. Mean position error excludes missed frogs.
Home distance comes from onboard localization. Mission time includes the return
attempt. The Lake abort has no reported home distance or mission duration, so its
elapsed time comes from the START and DONE event timestamps. A shorter aborted
mission does not indicate a faster survey.

Map time is the terrain node's mean update time weighted by published maps across
complete logging windows. It excludes inference and projection callbacks. Terrain
exposure and peak elevation come from the last periodic simulator report and can
omit the final partial window.

## Reproduce

Build the [simulation engine and workspace](../../../offroad_traversability_ml/README.md)
and run these commands from the workspace root inside the GPU simulation container.
Use new prefixes if these runs already exist. Raw logs, images and grades stay under
`coqui_surveys/`. The final command checks the saved summaries against the logs and
exports portable per-frog results.

```bash
python3 tests/sim/run_semantic_surveys.py --seconds 3600 --seed 42 \
  --prefix vision_full_s42 --modes semantic --worlds hill lake forest park
python3 tests/sim/run_semantic_surveys.py --seconds 3600 --seed 42 \
  --prefix geometry_full_s42 --modes analytical --worlds hill lake forest park
python3 tests/sim/compare_semantic_surveys.py coqui_surveys/vision_full_s42.json \
  coqui_surveys/geometry_full_s42.json > paired_full_s42.json
```

The [30-second runs](survey_comparison.md) check startup, recording and homing
separately. They are excluded from the full survey results.
