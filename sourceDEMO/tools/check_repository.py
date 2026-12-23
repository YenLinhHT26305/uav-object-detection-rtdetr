"""Inspect files Git would publish; does not stage, commit, delete, or upload."""
import ast
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]


def main():
    proc = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], capture_output=True, check=True)
    names = sorted(set(proc.stdout.decode('utf-8').split('\0')) - {''})
    errors, warnings = [], []
    total = 0
    notebooks = 0
    forbidden = { '.tmp', 'tmp', '.local', '.venv', 'venv', 'node_modules', '__pycache__', 'Ultralytics'}
    # Known credential shapes. Only report type/path; never print matching values.
    patterns = {
        'Hugging Face token': re.compile(r'\bhf_[A-Za-z0-9]{25,}\b'),
        'GitHub token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
        'private key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
        'AWS access key': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    }
    expected_dirs = {'docs', 'dataset', 'configs', 'notebook', 'outputs', 'sourceDEMO'}
    output_docs = {'outputs/README.md', 'outputs/experiment_summary.json', 'outputs/readme/demo.jpg', 'outputs/readme/architecture.png'}
    published_dirs = {name.split('/')[0] for name in names if '/' in name}
    if published_dirs != expected_dirs:
        errors.append('Unexpected publication directories: ' + repr(sorted(published_dirs ^ expected_dirs)))
    for name in names:
        path = ROOT / name
        if not path.is_file():
            errors.append('Missing tracked file: ' + name)
            continue
        parts = Path(name).parts
        if name.startswith('docs/') and name not in {'docs/Tiểu luận chuyên ngành.docx', 'docs/Tiểu luận chuyên ngành.pdf'}:
            errors.append('Only the final Word/PDF belong in docs: ' + name)
        if any(p in forbidden for p in parts) or name.startswith(('sourceDEMO/huggingface_demo/inputs/', 'REPORT/', 'local_demo/', 'notebooks/')) or (name.startswith('dataset/') and name!='dataset/README.md') or (name.startswith('outputs/') and name not in output_docs):
            errors.append('Local-only content included: ' + name)
        size = path.stat().st_size
        total += size
        if size > 50 * 1024 ** 2:
            errors.append('File exceeds repo preparation budget (50 MiB): ' + name)
        elif size > 10 * 1024 ** 2:
            warnings.append('Final report included as requested: ' + name) if name=='docs/Tiểu luận chuyên ngành.docx' else warnings.append('Large file, review before commit: ' + name)
        if path.suffix.lower() in {'.py', '.md', '.html', '.js', '.json', '.ipynb', '.txt', '.yml', '.yaml', '.bat', '.css', '.cjs'}:
            try:
                text = path.read_text(encoding='utf-8-sig')
            except UnicodeError:
                errors.append('Invalid UTF-8 text: ' + name)
                continue
            for kind, pattern in patterns.items():
                if pattern.search(text):
                    errors.append('Possible ' + kind + ': ' + name)
            if path.suffix == '.py':
                try:
                    ast.parse(text, filename=name)
                except SyntaxError as error:
                    errors.append(f'Python syntax: {name}:{error.lineno}')
            if path.suffix == '.ipynb':
                notebooks += 1
                try:
                    nb = json.loads(text)
                    if any(c.get('outputs') or c.get('execution_count') is not None for c in nb['cells'] if c['cell_type'] == 'code'):
                        errors.append('Notebook still contains output/execution count: ' + name)
                except (ValueError, KeyError):
                    errors.append('Invalid notebook: ' + name)
            if path.suffix == '.md':
                for href in re.findall(r'\]\(([^)]+)\)', text):
                    href = href.strip('<>')
                    if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', href) or href.startswith('#'):
                        continue
                    target = unquote(href.split('#')[0])
                    if target and not (path.parent / target).exists():
                        errors.append('Broken local Markdown link: ' + name + ' -> ' + target)
    resource_text = '\n'.join((ROOT / path).read_text(encoding='utf-8') for path in ['README.md', 'outputs/README.md'])
    placeholders = re.findall(r'CHUA_DIEN_LINK_[A-Z_]+', resource_text)
    if placeholders:
        warnings.append(f'{len(set(placeholders))} Google Drive link slots have not been filled.')
    print(f'Git publication candidate: {len(names)} files, {total / 1024**2:.2f} MiB, {notebooks} notebooks.')
    for x in warnings:
        print('WARN ' + x)
    for x in errors:
        print('ERROR ' + x)
    print(f'{len(errors)} errors; {len(warnings)} warnings.')
    print('Credential patterns are a basic check, not a guarantee that every secret is detected.')
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
