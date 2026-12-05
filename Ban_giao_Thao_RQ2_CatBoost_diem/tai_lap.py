"""Verify the saved RQ2 scores or retrain into a separate output directory."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parent
LOCATION = ROOT / '01_CatBoost_diem_ma_dia_diem'
WEATHER = ROOT / '02_CatBoost_diem_ERA5_ca_ngay'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == '.gz':
        with gzip.open(source, 'rb') as packed, destination.open('wb') as unpacked:
            shutil.copyfileobj(packed, unpacked)
    else:
        shutil.copyfile(source, destination)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def restore_project(project, specs):
    origin = PureWindowsPath(specs['manifest']['path']).parents[1]
    restored = {}
    for key, spec in specs.items():
        relative = PureWindowsPath(spec['path']).relative_to(origin)
        target = project.joinpath(*relative.parts)
        source = LOCATION / ('code' if target.suffix == '.py' else 'inputs') / target.name
        if not source.is_file():
            source = source.with_suffix(source.suffix + '.gz')
        copy(source, target)
        if digest(target) != spec['sha256']:
            raise ValueError(f'Input SHA-256 mismatch: {target}')
        restored[key] = str(target)
    return restored


def python(*args, cwd):
    subprocess.run([sys.executable, '-B', *map(str, args)], cwd=cwd, check=True)


def check_location(project, restored, train):
    output = project / 'location_output'
    output.mkdir()
    if not train:
        shutil.copytree(LOCATION / 'predictions', output / 'predictions')

    source = Path(restored['runner']).read_text(encoding='utf-8')
    # Keep the original fit and score code while selecting its CatBoost pair.
    replacements = {
        "for method in ('F2','F3','Hier','LR_name','OLS'):": "for method in ('F2','F3'):",
        "[('F3','F2','main'),('Hier','LR_name','control'),('Hier','OLS','control')]": "[('F3','F2','main')]",
        "assert len(results)==24 and len(controls)==48": "assert len(results)==24 and not failures",
    }
    for original, replacement in replacements.items():
        if source.count(original) != 1:
            raise ValueError(f'Unexpected location runner source: {original}')
        source = source.replace(original, replacement)
    script = Path(restored['runner']).with_name('run_catboost_only.py')
    script.write_text(source, encoding='utf-8')
    python(script, project, output, cwd=project)

    with (LOCATION / 'rq2_location_final.csv').open(encoding='utf-8-sig', newline='') as file:
        expected = list(csv.DictReader(file))
    with (output / 'rq2_location_final.csv').open(encoding='utf-8-sig', newline='') as file:
        actual = list(csv.DictReader(file))
    assert len(expected) == len(actual) == 24
    for old, new in zip(expected, actual, strict=True):
        for key in ('evaluation', 'checkpoint', 'tier', 'rows', 'races', 'scored_rows', 'status'):
            assert old[key] == new[key], (key, old, new)
        if old['status'] == 'scored':
            for key in ('mae_f2_minutes', 'mae_f3_minutes', 'delta_mae_minutes', 'lo95', 'hi95'):
                assert math.isclose(float(old[key]), float(new[key]), abs_tol=1e-8, rel_tol=0), (key, old, new)
    print('PASS: location, 24 result rows and all scored intervals.')


def check_weather(project, restored, lock, train):
    supplement = Path('RQ2_ERA5_bo_sung_91_ky')
    source = Path('RQ2_Saucaithien_cach2/Do_doc_chang_dap')
    paths = {
        'weather_summaries_fit_642.csv': supplement / 'bo_sung_4_ky',
        'verified_race_ids.csv': supplement,
        'weather_full_day_summaries.csv': source / 'run_ascent_followup',
        'race_profiles.csv': source / 'run_ascent_followup',
        'field_sources.csv': source / 'run_ascent_followup',
        'weather_status_ii.csv': source,
        'coverage_by_edition.csv': source / 'inputs',
        'comparison_protocol.json': source,
        'rq2_config_run.json': source / 'inputs',
    }
    for path, expected in lock['tables'].items():
        name = PureWindowsPath(path).name
        target = project / paths[name] / name
        copy(WEATHER / 'inputs' / name, target)
        if digest(target) != expected:
            raise ValueError(f'Input SHA-256 mismatch: {target}')
    copy(WEATHER / 'inputs/mae_luot_cu.csv', project / source / 'evaluation/mae.csv')
    copy(WEATHER / 'code/run_rq2_comparison.py', project / source / 'run_rq2_comparison.py')
    output = project / supplement / 'catboost_full_day_ky_II'
    for name in ('run.py', 'verify.py'):
        copy(WEATHER / 'code' / name, output / name)
    if not train:
        for name in ('mae.csv', 'mae_by_seed.csv', 'paired_clusters_C0.csv', 'paired_clusters_C1.csv', 'paired_clusters_C2.csv'):
            copy(WEATHER / name, output / name)
    runner = '''
import json
import sys
from pathlib import Path

import run

paths, train = json.loads(sys.argv[1]), sys.argv[2] == 'train'
for key, spec in run.CONFIG['inputs'].items():
    spec['path'] = paths[key]
sys.argv = ['run.py', '--check-only']
run.main()
if train:
    sys.argv = ['run.py']
    run.main()
import verify
verify.main()
'''
    python('-c', runner, json.dumps(restored), 'train' if train else 'verify', cwd=output)
    if train:
        with (WEATHER / 'mae.csv').open(encoding='utf-8-sig', newline='') as file:
            expected = list(csv.DictReader(file))
        with (output / 'mae.csv').open(encoding='utf-8-sig', newline='') as file:
            actual = list(csv.DictReader(file))
        assert len(expected) == len(actual) == 3
        for old, new in zip(expected, actual, strict=True):
            assert old['checkpoint'] == new['checkpoint']
            for key in ('mae_f2_minutes', 'mae_augmented_minutes', 'delta_mae_minutes', 'lo95', 'hi95'):
                assert math.isclose(float(old[key]), float(new[key]), abs_tol=1e-8, rel_tol=0), (key, old, new)
    print('PASS: ERA5, three checkpoints and paired intervals.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch', choices=('location', 'era5', 'all'))
    parser.add_argument('--output', required=True, type=Path, help='A new directory for restored inputs and results')
    parser.add_argument('--train', action='store_true', help='Retrain all seeds instead of checking saved scores')
    args = parser.parse_args()
    project = args.output.resolve()
    project.mkdir(parents=True, exist_ok=False)
    lock = read_json(WEATHER / 'locked_inputs.json')
    restored = restore_project(project, lock['original_inputs'])
    if args.branch in ('location', 'all'):
        check_location(project, restored, args.train)
    if args.branch in ('era5', 'all'):
        check_weather(project, restored, lock, args.train)


if __name__ == '__main__':
    main()
