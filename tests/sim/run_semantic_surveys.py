#!/usr/bin/env python3
"""Run matched GPS-denied survey trials sequentially inside ugv-gazebo."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORLDS = ('forest', 'hill', 'park', 'lake')
MODES = ('analytical', 'semantic')


def summarize(folder, world, mode):
    grade = json.loads((folder / 'grade.json').read_text())
    mission = grade['mission']
    masks = maps = 0
    total_ms = 0.
    terrain = {}
    with (folder / 'launch.log').open(errors='replace') as log:
        for line in log:
            if '[terrain_summary] ' in line:
                fields = dict(item.split('=') for item in line.split('[terrain_summary] ')[1].split())
                for key in ('max_z', 'grass_s', 'mud_s', 'water_s'):
                    terrain[key] = float(fields[key])
                terrain['drowned'] = fields['drowned'] == 'True'
            if 'terrain_traversability' not in line:
                continue
            sem = re.search(r'sem_masks (\d+)', line)
            if sem:
                masks += int(sem[1])
            cycle = re.search(r'maps (\d+) \(([\d.]+) ms\)', line)
            if cycle:
                maps += int(cycle[1])
                total_ms += int(cycle[1]) * float(cycle[2])
    return dict(world=world, mode=mode, run=folder.name, matched=grade['matched'],
                frogs=grade['frogs_true'], precision=grade['precision'], recall=grade['recall'],
                result=mission.get('result'), duration_s=mission.get('duration_s'),
                heard_pct=mission.get('heard_pct'), home_dist_m=mission.get('home_dist_m'),
                returned_home=mission.get('returned_home'), masks=masks, maps=maps, terrain=terrain,
                mean_map_ms=round(total_ms / maps, 2) if maps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=60, help='Simulated search time before homing')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--worlds', nargs='+', choices=WORLDS, default=WORLDS)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--prefix', default=time.strftime('ab_%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if args.seconds <= 0 or not re.fullmatch(r'[A-Za-z0-9_-]+', args.prefix):
        parser.error('Provide positive seconds and an alphanumeric run prefix (hyphens and underscores allowed).')
    results = []
    runs = ROOT / 'coqui_surveys'
    runs.mkdir(exist_ok=True)
    output = runs / f'{args.prefix}.json'
    if output.exists():
        parser.error(f'{output} already exists. Choose a fresh prefix.')
    for world in args.worlds:
        for mode in args.modes:
            run = f'{args.prefix}_{world}_{mode}'
            folder = runs / run
            if folder.exists():
                parser.error(f'{folder} already exists. Choose a fresh prefix.')
            command = ['bash', 'docker/run_coqui_survey_trial.sh', run, str(args.seed),
                       str(args.seconds), 'lidar', world, 'false']
            if mode == 'semantic':
                command.append('--semantic')
            subprocess.run(command, check=True, cwd=ROOT)
            row = summarize(folder, world, mode)
            results.append(row)
            print(json.dumps(row), flush=True)
            output.write_text(json.dumps({'seed': args.seed, 'search_seconds': args.seconds,
                                          'trials': results}, indent=2) + '\n')
            if not row['maps'] or (mode == 'semantic' and not row['masks']):
                raise SystemExit(f'No live map or semantic observations in {run}. Check launch.log.')


if __name__ == '__main__':
    main()
