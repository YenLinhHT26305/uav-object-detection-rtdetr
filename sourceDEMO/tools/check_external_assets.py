"""Check the Hugging Face inputs bundle without requiring datasets or research outputs."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hash', action='store_true', help='Verify SHA-256 of the two application checkpoints.')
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

    # The application is self-contained in inputs/.
    read('sourceDEMO/huggingface_demo/inputs/experiment_summary.json')
    read('sourceDEMO/huggingface_demo/inputs/examples/predictions.json')
    need('sourceDEMO/huggingface_demo/inputs/examples/images', folder=True)
    read('sourceDEMO/huggingface_demo/inputs/sahi_optuna/reports.json')
    need('sourceDEMO/huggingface_demo/inputs/sahi_optuna/inference_speed.csv')
    need('sourceDEMO/huggingface_demo/inputs/challenge/images', folder=True)
    need('sourceDEMO/huggingface_demo/inputs/challenge/labels', folder=True)
    read('sourceDEMO/huggingface_demo/inputs/challenge/metadata.json')
    need('sourceDEMO/huggingface_demo/inputs/sahi_optuna/plots', folder=True)
    for key in ['baseline', 'soep']:
        sub = 'sahi_optuna' if key == 'baseline' else 'soep'
        selection = read(f'sourceDEMO/huggingface_demo/inputs/{sub}/selected_sahi.json')
        check_weight(f'sourceDEMO/huggingface_demo/inputs/{key}/best.pt', selection)
        if selection and selection.get('settings', {}).get('sahi_add_full_image') is not True:
            errors.append('FI must be enabled: ' + key)
        if key == 'soep':
            metadata = read('sourceDEMO/huggingface_demo/inputs/soep/metadata.json')
            if metadata and selection and metadata.get('checkpoint_sha256') != selection.get('checkpoint_sha256'):
                errors.append('SOEP metadata does not match selected_sahi.json')
    print(f'Hugging Face inputs: checked {checked} paths; checkpoint hashes: {args.hash}')
    for error in errors:
        print(error)
    if errors:
        print('Restore package A using outputs/README.md.')
        return 1
    print('PASS: required paths and requested checkpoint hashes are consistent.')
    print('This checks app assets, not ZeroGPU execution or model accuracy.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
