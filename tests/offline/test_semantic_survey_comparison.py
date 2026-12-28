"""Exercise the paired survey report without a ROS installation."""

import json
from pathlib import Path

import pytest


def test_compare_survey_batches(ws_root, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(ws_root) / 'tests/sim'))
    from compare_semantic_surveys import MODES, WORLDS, compare, summarize

    batches = []
    for mode in MODES:
        trials = []
        for world in WORLDS:
            folder = tmp_path / f'{world}_{mode}'
            folder.mkdir()
            aborted = world == 'lake' and mode == 'analytical'
            grade = dict(matched=1, frogs_true=1, frogs_recorded=1, precision=1, recall=1,
                         visually_confirmed=0, mean_err_xy_m=0.3, max_err_xy_m=0.3,
                         unmatched_records=[], per_frog=[dict(true_id='frog', photo='/local/path')],
                         mission={} if aborted else dict(duration_s=10, returned_home=True))
            (folder / 'grade.json').write_text(json.dumps(grade))
            if aborted:
                (folder / 'events.jsonl').write_text(
                    '{"state":"START","t":20}\n{"state":"DONE","t":28.5}\n')
            masks = 3 if mode == 'semantic' else 0
            (folder / 'launch.log').write_text(
                f'terrain_traversability maps 3 (40 ms) sem_masks {masks}\n'
                'terrain_traversability maps 1 (20 ms)\n')
            trials.append(summarize(folder, world, mode))
        batch = tmp_path / f'{mode}.json'
        batch.write_text(json.dumps(dict(seed=42, search_seconds=60, trials=trials)))
        batches.append(batch)

    rows = compare(batches)['trials']
    assert len(rows) == 8
    assert all(r['mean_map_ms'] == 35 and 'photo' not in r['per_frog'][0] for r in rows)
    abort, = [r for r in rows if r['returned_home'] is None]
    assert abort['duration_s'] is None and abort['event_elapsed_s'] == 8.5

    with pytest.raises(ValueError, match='Missing trials'):
        compare(batches[:1])
    with pytest.raises(ValueError, match='Duplicate'):
        compare(batches * 2)
    changed = json.loads(batch.read_text())
    batch.write_text(json.dumps(dict(changed, seed=99)))
    with pytest.raises(ValueError, match='seed'):
        compare(batches)
    batch.write_text(json.dumps(changed))
    (folder / 'launch.log').write_text('')
    with pytest.raises(ValueError, match='telemetry changed'):
        compare(batches)
