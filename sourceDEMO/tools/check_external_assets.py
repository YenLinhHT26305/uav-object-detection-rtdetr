"""Check restored local assets without loading a checkpoint or starting a server."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    'baseline': 'outputs/rt_detr_sahi_optuna/results/baseline_sahi_full_optuna/full',
    'soep': 'outputs/rtdetr_soep_sahi_optuna/results/soep_a1_sahi_full_optuna/full',
}
WEIGHTS = {
    'baseline': 'outputs/rt_detr_l/results/runs/rtdetr-l-baseline-no-mosaic/weights/best.pt',
    'soep': 'outputs/rt_detr_soep/results/runs/rtdetr-l-proposed-A1-SOEP-noSPD-noNWD-noMosaic/weights/best.pt',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['explorer', 'local', 'all'], default='explorer')
    parser.add_argument('--hash', action='store_true', help='Verify SHA-256 of both checkpoint copies.')
    args = parser.parse_args()
    errors = []
    checked = 0

    def need(name, folder=False):
        nonlocal checked
        path = ROOT / name
        checked += 1
        ok = (path.is_dir() and any(path.iterdir())) if folder else path.is_file()
        if not ok:
            errors.append('MISSING ' + name)
        return path if ok else None

    def read(name):
        path = need(name)
        if path is None:
            return None
        try:
            return json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError, OSError):
            errors.append('INVALID JSON ' + name)
            return None

    def check_weight(name, selection):
        path = need(name)
        if path and args.hash and selection:
            expected = selection.get('checkpoint_sha256')
            if not expected:
                errors.append('MISSING checkpoint_sha256 for ' + name)
                return
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                errors.append('HASH MISMATCH ' + name)

    # Every profile checks the full inputs bundle used by the explorer/Space.
    read('sourceDEMO/huggingface_demo/inputs/experiment_summary.json')
    read('sourceDEMO/huggingface_demo/inputs/examples/predictions.json')
    need('sourceDEMO/huggingface_demo/inputs/examples/images', folder=True)
    read('sourceDEMO/huggingface_demo/inputs/sahi_optuna/reports.json')
    need('sourceDEMO/huggingface_demo/inputs/sahi_optuna/inference_speed.csv')
    need('sourceDEMO/huggingface_demo/inputs/challenge/images', folder=True)
    need('sourceDEMO/huggingface_demo/inputs/challenge/labels', folder=True)
    read('sourceDEMO/huggingface_demo/inputs/challenge/metadata.json')
    for key, run in RUNS.items():
        sub = 'sahi_optuna' if key == 'baseline' else 'soep'
        selection = read(f'sourceDEMO/huggingface_demo/inputs/{sub}/selected_sahi.json')
        original = read(run + '/selected_sahi.json')
        check_weight(f'sourceDEMO/huggingface_demo/inputs/{key}/best.pt', selection)
        need(run + '/optuna_trials.csv')
        need(run + '/validation_comparison.csv')
        if selection and original:
            if selection.get('checkpoint_sha256') != original.get('checkpoint_sha256') or selection.get('config') != original.get('config'):
                errors.append('SELECTION MISMATCH ' + key)
            if selection.get('settings', {}).get('sahi_add_full_image') is not True:
                errors.append('FI must be enabled: ' + key)
        if args.profile in ('local', 'all'):
            check_weight(WEIGHTS[key], original)
            need(run + '/inference_speed.csv')
            config = (original or {}).get('config', {}).get('name')
            if not config:
                errors.append('MISSING selected configuration name: ' + key)
            else:
                for split in ['val', 'test']:
                    for method in ['full', config]:
                        for name in ['predictions.jsonl', 'metrics.json', 'per_class.csv']:
                            need(f'{run}/{split}/{method}/{name}')
    if args.profile in ('local', 'all'):
        for folder in ['images', 'labels']:
            need('dataset/visdrone/VisDrone2019-DET-val/' + folder, folder=True)
            need('outputs/roboflow_independent_10/' + folder, folder=True)
        read('outputs/roboflow_independent_10/metadata.json')
    print(f'Profile: {args.profile}; checked {checked} paths; checkpoint hashes: {args.hash}')
    for error in errors:
        print(error)
    if errors:
        print('Restore the matching packages from README.md.')
        return 1
    print('PASS: required paths and requested checkpoint hashes are consistent.')
    print('This checks availability/integrity, not complete dataset quality or inference.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
