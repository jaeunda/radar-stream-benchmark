import copy
import json
from pathlib import Path
import sys
import unittest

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


if __name__ == '__main__':
    unittest.main()
