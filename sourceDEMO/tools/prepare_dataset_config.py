"""Resolve the portable YAML template to an ignored, absolute local config."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    template = ROOT / 'configs/visdrone.yaml'
    data = yaml.safe_load(template.read_text(encoding='utf-8'))
    data['path'] = (ROOT / data['path']).resolve().as_posix()
    target = ROOT / 'configs/visdrone.local.yaml'
    target.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print(target.relative_to(ROOT).as_posix())
    for split in ['train', 'val', 'test']:
        path = Path(data['path']) / data[split]
        print(('OK ' if path.is_dir() else 'MISSING ') + str(path))


if __name__ == '__main__':
    main()
