#!/usr/bin/env python3
"""Combine one or more run_semantic_surveys.py batches into paired, portable grades."""

import argparse
import json
from pathlib import Path

from run_semantic_surveys import MODES, WORLDS, summarize


def compare(paths):
    pairs = {}
    settings = None
    for path in paths:
        batch = json.loads(path.read_text())
        config = {key: batch[key] for key in ('seed', 'search_seconds')}
        if settings is not None and settings != config:
            raise ValueError(f'{path} has different seed or search budget')
        settings = config
        for trial in batch['trials']:
            world, mode = trial['world'], trial['mode']
            if (world, mode) in pairs or world not in WORLDS or mode not in MODES:
                raise ValueError(f'Duplicate or unknown trial for {world} {mode}')
            folder = path.parent / trial['run']
            row = summarize(folder, world, mode)
            # Early runs predate the terrain counters. Check every field they recorded.
            if any(row[key] != value for key, value in trial.items()):
                raise ValueError(f'Grade or telemetry changed since {folder} finished')
            if not trial['maps'] or bool(trial['masks']) != (mode == 'semantic'):
                raise ValueError(f'Unexpected map or mask counts for {folder}')
            grade = json.loads((folder / 'grade.json').read_text())
            # A safety abort can skip the normal mission summary.
            if row['duration_s'] is None:
                with (folder / 'events.jsonl').open() as events:
                    times = {e['state']: e['t'] for e in map(json.loads, events)
                             if e.get('state') in ('START', 'DONE')}
                if 'START' in times and 'DONE' in times:
                    row['event_elapsed_s'] = round(times['DONE'] - times['START'], 1)
            for key in ('frogs_recorded', 'visually_confirmed', 'mean_err_xy_m',
                        'max_err_xy_m', 'unmatched_records'):
                row[key] = grade[key]
            row['per_frog'] = [
                {k: v for k, v in frog.items() if k in
                 ('true_id', 'found_as', 'err_xy_m', 'visual', 'mission_time_s')}
                for frog in grade['per_frog']
            ]
            pairs[world, mode] = row
    missing = [(w, m) for w in WORLDS for m in MODES if (w, m) not in pairs]
    if missing:
        raise ValueError(f'Missing trials: {missing}')
    return {**settings, 'trials': [pairs[key] for key in sorted(pairs)]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batches', type=Path, nargs='+')
    print(json.dumps(compare(parser.parse_args().batches), indent=2))
