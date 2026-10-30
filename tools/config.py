"""Validate the executable subset of the experiment contract without dependencies."""
import json
import math
from pathlib import Path


def validate(config):
    c = config
    if c['schema_version'] != 1 or c['profile'] not in ('smoke', 'pilot', 'confirm'):
        raise ValueError('Unsupported schema or profile')
    i, f = c['input'], c['cfar']
    for value in (i['height'], i['width'], f['guard_radius'], f['training_width']):
        if type(value) is not int:
            raise ValueError('Dimensions and radii must be integers')
    h, w, g, t = i['height'], i['width'], f['guard_radius'], f['training_width']
    if not (0 <= g <= 2 and 1 <= t <= 16 and 2*(g+t) < min(h,w) and max(h,w) <= 1024):
        raise ValueError('Unsupported shape or window')
    if (i['dtype'], i['scale'], i['mean_power']) != ('uint16', 128, 1.0):
        raise ValueError('Unsupported quantization')
    if (f['coefficient_bits'], f['comparison'], f['border']) != (32, 'strict_gt', 'valid_only'):
        raise ValueError('Unsupported detection rule')
    pfa = f['pfa']
    if not math.isfinite(pfa) or pfa not in (0.001, 0.0001):
        raise ValueError('Unsupported Pfa')
    n = (2*(g+t)+1)**2 - (2*g+1)**2
    a = math.floor(math.expm1(-math.log(pfa)/n)*2**32 + 0.5)
    if f['coefficient'] != a or type(f['coefficient']) is not int:
        raise ValueError('Stored coefficient disagrees with Pfa and window')
    if a*n*65535 >= 2**64:
        raise ValueError('Threshold multiplication may overflow')
    if c['profile'] == 'confirm' and not c['frozen']:
        raise ValueError('Confirm configuration is not frozen')
    return c


def load(path):
    return validate(json.loads(Path(path).read_text()))
