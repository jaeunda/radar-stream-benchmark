"""Test whether archived/current CUDA test drivers reject deliberately faulty host doubles.

No GPU is used or validated. Correct training sums isolate flag/list coverage.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ('tests/test_cuda.cpp', 'src/reference.cpp', 'include/rsb/types.hpp',
         'include/rsb/detection_rule.hpp')
STUB = r'''
#include "rsb/types.hpp"
#include <algorithm>
namespace rsb {
Detection cuda_direct(const std::vector<std::uint16_t>& p, const Config& c) {
    auto d = reference(p,c);
    if (MODE == 1) {
        std::fill(d.flags.begin(),d.flags.end(),0);
        d.indices.clear();
    } else if (MODE == 2) {
        d.indices.clear();
        for (int y=c.radius(); y<c.height-c.radius(); ++y)
            for (int x=c.radius(); x<c.width-c.radius(); ++x) {
                auto i=y*c.width+x;
                d.flags[i]=(std::uint64_t(p[i])<<32) >= c.coefficient*std::uint64_t(d.sums[i]);
                if(d.flags[i]) d.indices.push_back(i);
            }
    } else if (MODE == 3) {
        std::reverse(d.indices.begin(),d.indices.end());
    }
    return d;
}
}
'''


def audit(archive):
    report = {'scope': 'Host test doubles only; no CUDA execution or timing',
              'compiler': subprocess.check_output(['c++','--version'], text=True).splitlines()[0],
              'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'runs': []}
    with tempfile.TemporaryDirectory(prefix='rsb-coverage-') as tmp:
        for revision in ('v1', 'v2'):
            root = Path(tmp)/revision
            with zipfile.ZipFile(archive) as z, tarfile.open(fileobj=io.BytesIO(z.read('source.tar.gz'))) as tar:
                for name in FILES + (('tests/detection_cases.hpp',) if revision == 'v2' else ()):
                    dest = root/name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tar.extractfile(name).read() if revision == 'v1' else (ROOT/name).read_bytes())
            test = root/'tests/test_cuda.cpp'
            original = test.read_text()
            source_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(root.rglob('*')) if p.is_file()}
            # Observe the expected counts while preserving the original assertions.
            anchor = 'if (cpu.sums != gpu.sums ||'
            original = original.replace(anchor, 'std::cout << "legacy_expected=" << cpu.indices.size() << "\\n";\n                    '+anchor)
            test.write_text(original)
            (root/'stub.cpp').write_text(STUB)
            for mode, name in enumerate(('reference_double', 'always_zero_flags', 'inclusive_threshold', 'reversed_indices')):
                if revision == 'v1' and mode not in (0,1):
                    continue
                command = ['c++','-std=c++17','-O2',f'-DMODE={mode}', '-I'+str(root/'include'),
                           str(test), str(root/'src/reference.cpp'), str(root/'stub.cpp'), '-o', str(root/'audit')]
                subprocess.run(command, check=True, capture_output=True, text=True)
                run = subprocess.run([str(root/'audit')], capture_output=True, text=True)
                counts = [int(line.split('=')[1]) for line in run.stdout.splitlines() if line.startswith('legacy_expected=')]
                expected_exit_success = mode == 0 or (revision == 'v1' and mode == 1)
                if (run.returncode == 0) != expected_exit_success:
                    raise RuntimeError(f'Unexpected audit outcome: {revision}/{name}: {run.stdout}{run.stderr}')
                report['runs'].append({'revision': revision, 'double': name, 'exit_code': run.returncode,
                                       'legacy_case_count': len(counts), 'legacy_positive_case_count': sum(n>0 for n in counts),
                                       'stdout': run.stdout, 'stderr': run.stderr, 'source_sha256': source_hashes})
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    for run in result['runs']:
        print(run['revision'], run['double'], 'accepted' if run['exit_code'] == 0 else 'rejected')
