"""Plan a chronological timeline from saved simulation states."""
from bisect import bisect_right
import json
import math
from pathlib import Path


def load_exports(root):
    root = Path(root).resolve()
    sequence = root / 'sequence.json'
    if sequence.exists():
        entries = json.loads(sequence.read_text())['snapshots']
        exports = []
        for e in entries:
            path = (root / e['directory']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Sequence export must be inside the selected directory')
            meta = json.loads((path / 'manifest.json').read_text())
            if meta['id'] != e['id'] or meta['time_code'] != e['time_code']:
                raise ValueError('Sequence provenance does not match exported snapshot')
            exports.append((path, meta))
    else:
        exports = [(root, json.loads((root / 'manifest.json').read_text()))]
    if not exports:
        raise ValueError('Empty snapshot sequence')
    reference = exports[0][1]
    for _, meta in exports:
        for key in ['run', 'grid', 'origin_kpc', 'spacing_kpc', 'units', 'config_hash', 'halpha_table_sha256']:
            if meta[key] != reference[key]:
                raise ValueError(f'Sequence {key} differs between snapshots')
    times = [m['time_code'] for _, m in exports]
    if not all(math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Snapshot times must be finite and strictly increasing')
    return exports


def temporal_weights(frame, frames, times, mode='dissolve'):
    """Uniform physical-time cadence; rendered-image interpolation, not field interpolation."""
    if mode not in ('hold', 'dissolve'):
        raise ValueError('Unknown temporal mode')
    if len(times) == 1:
        return 0, 0, 0., times[0]
    time = times[0] + (times[-1] - times[0]) * frame / (frames - 1)
    left = min(len(times) - 1, max(0, bisect_right(times, time) - 1))
    right = min(left + 1, len(times) - 1)
    fraction = 0. if left == right or mode == 'hold' else (time - times[left]) / (times[right] - times[left])
    if mode == 'hold':
        time = times[left]
    return left, right, fraction, time


def frame_plan(exports, frames, mode, field_weights):
    times = [meta['time_code'] for _, meta in exports]
    result = []
    for i in range(frames):
        left, right, fraction, time = temporal_weights(i, frames, times, mode)
        first, second, blend = field_weights(i, frames)
        a, b = exports[left][1], exports[right][1]
        result.append(dict(frame=i, angle_deg=360*i/frames, left=left, right=right,
            temporal_weight=fraction, time_code=time,
            time_eddy=(1-fraction)*a['time_eddy']+fraction*b['time_eddy'],
            left_snapshot=a['snapshot'], right_snapshot=b['snapshot'],
            source_time_eddy=[a['time_eddy'], b['time_eddy']],
            first=first, second=second, field_weight=blend))
    return result
