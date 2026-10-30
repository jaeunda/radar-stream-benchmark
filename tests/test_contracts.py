import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from config import load, validate


class Contracts(unittest.TestCase):
    def test_configurations(self):
        for name in ('base','smoke','pilot'):
            load(ROOT/f'configs/{name}.json')
        with self.assertRaisesRegex(ValueError, 'not frozen'):
            load(ROOT/'configs/confirm.json')

    def test_invalid_contracts(self):
        base = load(ROOT/'configs/base.json')
        for section, key, value in [('cfar','coefficient',1),('cfar','pfa',float('nan')),
                                    ('input','height',12),('input','width',1025),
                                    ('cfar','training_width',17),('cfar','guard_radius',True)]:
            c = copy.deepcopy(base)
            c[section][key] = value
            with self.assertRaises(ValueError):
                validate(c)

    def test_notebook(self):
        nb = json.loads((ROOT/'notebooks/radar_stream_benchmark.ipynb').read_text())
        self.assertEqual(nb['nbformat'],4)
        ids = set()
        for cell in nb['cells']:
            self.assertNotIn(cell['id'],ids)
            ids.add(cell['id'])
            if cell['cell_type'] == 'code':
                self.assertEqual(cell['outputs'],[])
                self.assertIsNone(cell['execution_count'])
                compile(''.join(cell['source']), '<notebook>', 'exec')


    def test_v2_overlay_is_self_consistent(self):
        import hashlib
        import ast
        nb = json.loads((ROOT/'notebooks/radar_stream_validation_v2.ipynb').read_text())
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<v2-notebook>', 'exec')
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
        overlay = next(c for c in nb['cells'] if c['id']=='validation-v2-overlay')
        tree = ast.parse(''.join(overlay['source']))
        patches, hashes = [ast.literal_eval(node.value) for node in tree.body[:2]]
        self.assertEqual(set(patches),set(hashes))
        for name in patches:
            self.assertEqual(hashes[name],hashlib.sha256(patches[name].encode()).hexdigest(),name)

    def test_v4_notebook_embeds_this_source(self):
        import make_validation_v4_notebook as generator
        saved = json.loads((ROOT/'notebooks/radar_stream_validation_v4.ipynb').read_text())
        self.assertEqual(saved,generator.build())
        for cell in saved['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                self.assertEqual(cell['outputs'],[])


class NotebookBootstrap(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((ROOT/'notebooks/radar_stream_benchmark.ipynb').read_text())
        self.cells = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
        self.ns = {}
        exec(compile(self.cells['settings'], '<settings>', 'exec'), self.ns)
        exec(compile(self.cells['source-payload'], '<source-payload>', 'exec'), self.ns)
        self.ns['run'] = lambda *args, **kwargs: 'cmake version 3.28.3' if args[0] == 'cmake' else 'test tool version'

    def tearDown(self):
        shutil.rmtree(self.ns['WORKDIR'])

    def execute(self, cell):
        exec(compile(self.cells[cell], f'<{cell}>', 'exec'), self.ns)

    def test_embedded_source_checksum(self):
        import base64
        import hashlib
        data = base64.b64decode(self.ns['EMBEDDED_SOURCE'], validate=True)
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.ns['EMBEDDED_SHA256'])
        self.assertEqual(self.ns['EMBEDDED_COMMIT'], self.ns['SOURCE_COMMIT'])

    def test_corrupted_source_is_rejected_before_clone(self):
        self.ns['EMBEDDED_SHA256'] = '0' * 64
        with self.assertRaisesRegex(RuntimeError, 'checksum failed'):
            self.execute('source')

    def test_embedded_commit_cannot_silently_change(self):
        self.ns['SOURCE_COMMIT'] = '0' * 40
        with self.assertRaisesRegex(RuntimeError, 'differs from the embedded'):
            self.execute('source')

    def test_auto_without_gpu_is_explicit_cpu(self):
        with patch('shutil.which', side_effect=lambda tool: None if tool == 'nvidia-smi' else '/mock/' + tool):
            self.execute('prerequisites')
        self.assertFalse(self.ns['USE_CUDA'])
        self.assertIsNone(self.ns['ENVIRONMENT']['gpu'])

    def test_required_cuda_rejects_missing_gpu(self):
        self.ns['CUDA_MODE'] = 'cuda'
        with patch('shutil.which', side_effect=lambda tool: None if tool == 'nvidia-smi' else '/mock/' + tool):
            with self.assertRaisesRegex(RuntimeError, 'visible NVIDIA GPU'):
                self.execute('prerequisites')

    def test_visible_gpu_requires_toolkit(self):
        gpu = subprocess.CompletedProcess([], 0, 'Test GPU, test driver, 4096 MiB\n')
        with patch('shutil.which', side_effect=lambda tool: None if tool == 'nvcc' else '/mock/' + tool), patch('subprocess.run', return_value=gpu):
            with self.assertRaisesRegex(RuntimeError, 'nvcc'):
                self.execute('prerequisites')

    def test_cuda_selection_when_gpu_and_toolkit_exist(self):
        gpu = subprocess.CompletedProcess([], 0, 'Test GPU, test driver, 4096 MiB\n')
        with patch('shutil.which', return_value='/mock/tool'), patch('subprocess.run', return_value=gpu):
            self.execute('prerequisites')
        self.assertTrue(self.ns['USE_CUDA'])
        self.assertTrue(self.ns['ENVIRONMENT']['cuda_selected'])

    def test_wrong_source_commit_is_rejected(self):
        self.ns['SOURCE_MODE'] = 'git'
        self.ns['run'] = lambda *args, **kwargs: '0' * 40 if args[:2] == ('git', 'rev-parse') else ''
        with self.assertRaisesRegex(RuntimeError, 'Source identity'):
            self.execute('source')

    def test_failed_cuda_test_blocks_scene_and_export(self):
        self.ns.update(SOURCE=self.ns['WORKDIR'], USE_CUDA=True)
        def fail_ctest(*args, **kwargs):
            if args[0] == 'ctest':
                raise subprocess.CalledProcessError(1, args)
            return ''
        self.ns['run'] = fail_ctest
        with self.assertRaises(subprocess.CalledProcessError):
            self.execute('build')
        self.assertFalse(self.ns['BUILD_VALIDATED'])
        with self.assertRaisesRegex(RuntimeError, 'CTest must pass'):
            self.execute('validation')
        with self.assertRaisesRegex(RuntimeError, 'before validation'):
            self.execute('export')


if __name__ == '__main__':
    unittest.main()
