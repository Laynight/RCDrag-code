"""Convert one point drag into two ordinary RCDrag rectangle mappings.

No custom image warp or position-ID patch: the caller uses the upstream pipeline.
The outer rectangle's extent stays fixed; material along its side edges can move.
"""
from __future__ import annotations

import math


def make_split_regions(payload, image_size):
    """Combine one point pair per outer rectangle in editor order."""
    if 'regions' not in payload:
        return make_split_mappings(payload, image_size)
    if payload.get('dragging'):
        raise ValueError('Finish the current drag before generating.')
    regions = payload['regions']
    if not isinstance(regions, list) or not regions:
        raise ValueError('Complete at least one rectangle point drag first.')
    mappings, records, seen = [], [], set()
    for index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ValueError('Each region must contain one rectangle and one point pair.')
        identity = str(region.get('id', index))
        if identity in seen:
            raise ValueError('Duplicate rectangle ID: ' + identity)
        seen.add(identity)
        try:
            parts, record = make_split_mappings(region, image_size)
        except ValueError as exc:
            raise ValueError(f'Rectangle #{identity}: {exc}') from exc
        record['id'] = region.get('id', index)
        mappings.extend(parts)
        records.append(record)
    return mappings, {'edit_mode': 'multi_rectangle_single_split_v1', 'regions': records,
                      'mappings': mappings, 'overlap_order': 'editor_order_later_wins'}


def make_split_mappings(payload, image_size):
    """Return (native mappings, reproducible drag record), in image pixels.

    Axis selection uses the larger absolute displacement in rectangle-local
    coordinates (ties select x). The orthogonal displacement is discarded.
    Both raw points must be inside the rectangle, with a one-pixel margin.
    """
    try:
        raw = payload['rect']
        rect = {key: float(raw[key]) for key in ('cx', 'cy', 'w', 'h')}
        rect['angle'] = float(raw.get('angle', 0))
        source, target = [float(v) for v in payload['source']], [float(v) for v in payload['target']]
        if len(source) != 2 or len(target) != 2:
            raise ValueError
        if not all(math.isfinite(v) for v in [*rect.values(), *source, *target]):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Select a rectangle and complete one source-to-target drag with finite coordinates.') from exc
    if min(rect['w'], rect['h']) <= 2:
        raise ValueError('The source rectangle width and height must exceed 2 image pixels.')
    c, s = math.cos(math.radians(rect['angle'])), math.sin(math.radians(rect['angle']))

    def local(point):
        dx, dy = point[0] - rect['cx'], point[1] - rect['cy']
        return [c * dx + s * dy, -s * dx + c * dy]

    def world(point):
        return [rect['cx'] + c * point[0] - s * point[1], rect['cy'] + s * point[0] + c * point[1]]

    half = [rect['w'] / 2, rect['h'] / 2]
    width, height = image_size
    for x in (-half[0], half[0]):
        for y in (-half[1], half[1]):
            px, py = world([x, y])
            if not (-1e-6 <= px <= width + 1e-6 and -1e-6 <= py <= height + 1e-6):
                raise ValueError('The entire rotated rectangle must be inside the image.')
    start, end = local(source), local(target)
    if any(half[i] - abs(p[i]) < 1 - 1e-8 for p in (start, end) for i in (0, 1)):
        raise ValueError('Source and target must be inside the rectangle, at least 1 image pixel from each edge.')
    delta = [end[i] - start[i] for i in (0, 1)]
    # A small tolerance makes exact diagonal ties stable under rotation.
    axis = 0 if abs(delta[0]) + 1e-9 >= abs(delta[1]) else 1
    if any(half[axis] - abs(p[axis]) <= 1 + 1e-8 for p in (start, end)):
        raise ValueError('Each split subrectangle must be wider / taller than 1 image pixel. Move the cut away from the edge.')
    if abs(delta[axis]) < 1 - 1e-8:
        raise ValueError('The displacement along the selected axis must be at least 1 image pixel.')

    def split(cut):
        result = []
        for lo, hi in ((-half[axis], cut), (cut, half[axis])):
            center = [0., 0.]
            center[axis] = (lo + hi) / 2
            cx, cy = world(center)
            item = dict(rect, cx=cx, cy=cy)
            item['w' if axis == 0 else 'h'] = hi - lo
            result.append(item)
        return result

    origins, destinations = split(start[axis]), split(end[axis])
    mappings = [{'rect': a, 'target': b} for a, b in zip(origins, destinations)]
    effective = start.copy()
    effective[axis] = end[axis]
    record = {'edit_mode': 'split_rectangle_point_v1', 'rect': rect,
              'source': source, 'target': target, 'effective_target': world(effective),
              'axis': 'x' if axis == 0 else 'y',
              'axis_space': 'rectangle_local', 'mappings': mappings}
    return mappings, record
