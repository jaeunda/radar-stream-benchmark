"""Execute the standalone notebook's Python cells for a CPU/GPU smoke check.

This runner is optional: the notebook itself requires no repository checkout.
Use --source-repo with a local repository in CI to exercise bootstrap without a network.
The optional repository must contain the notebook's pinned source commit.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, default=Path(__file__).resolve().parents[1] / 'notebooks/radar_stream_benchmark.ipynb')
    parser.add_argument('--source-repo', type=Path)
    parser.add_argument('--cuda-mode', choices=('cpu', 'auto', 'cuda'), default='cpu')
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text())
    namespace = {'__name__': '__notebook__'}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        print(f"Executing {cell['id']}", flush=True)
        exec(compile(''.join(cell['source']), f"{args.notebook.name}:{cell['id']}", 'exec'), namespace)
        if cell['id'] == 'settings':
            namespace['CUDA_MODE'] = args.cuda_mode
            namespace['DOWNLOAD_RESULTS'] = False
            if args.source_repo:
                namespace['REPO_URL'] = str(args.source_repo.resolve())
                namespace['SOURCE_MODE'] = 'git'
    print('Notebook completed:', namespace['BUNDLE'])


if __name__ == '__main__':
    main()
