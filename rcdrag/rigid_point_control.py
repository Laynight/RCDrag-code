"""Point-driven translation and in-plane rotation using native rectangle maps."""
import math

from .point_drag_control import normalized_rect, rect_corners, edge_margin
from .split_point_control import make_split_regions


def make_rigid_mapping(payload, image_size, method):
    if method not in ('move', 'rotate'):
        raise ValueError('Unknown rigid point mode.')
    try:
        rect = normalized_rect(payload['rect'])
        source = [float(v) for v in payload['source']]
        target = [float(v) for v in payload['target']]
        if len(source) != 2 or len(target) != 2 or not all(map(math.isfinite, source+target)):
            raise ValueError
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError('Select a rectangle and complete a valid source / target drag.') from exc
    width, height = image_size
    if edge_margin(source, rect) < 1-1e-8:
        raise ValueError('Start at least 1 pixel inside the source rectangle.')
    if not (0 <= target[0] <= width and 0 <= target[1] <= height):
        raise ValueError('The mouse target must be inside the image.')
    dest = rect.copy()
    angle_delta = 0.
    if method == 'move':
        dx, dy = target[0]-source[0], target[1]-source[1]
        if math.hypot(dx, dy) < 1:
            raise ValueError('Move at least 1 image pixel.')
        dest['cx'] += dx
        dest['cy'] += dy
        effective = target.copy()
    else:
        try:
            pivot = [float(v) for v in payload.get('pivot', [rect['cx'], rect['cy']])]
            if len(pivot) != 2 or not all(map(math.isfinite, pivot)):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError('Rotation center must be a finite image coordinate.') from exc
        if not (0 <= pivot[0] <= width and 0 <= pivot[1] <= height):
            raise ValueError('Rotation center must be inside the image.')
        sx, sy = source[0]-pivot[0], source[1]-pivot[1]
        tx, ty = target[0]-pivot[0], target[1]-pivot[1]
        if min(math.hypot(sx, sy), math.hypot(tx, ty)) < 1:
            raise ValueError('For rotation, source and target must be at least 1 pixel from the selected rotation center.')
        angle_delta = (math.degrees(math.atan2(ty, tx)-math.atan2(sy, sx))+180) % 360-180
        if abs(angle_delta) < 1e-6:
            raise ValueError('Change the direction around the center to rotate; radial movement alone does not rotate.')
        dest['angle'] = (rect['angle']+angle_delta) % 360
        a = math.radians(angle_delta)
        def rotate(x, y):
            return [pivot[0]+math.cos(a)*x-math.sin(a)*y,
                    pivot[1]+math.sin(a)*x+math.cos(a)*y]
        effective = rotate(sx, sy)
        dest['cx'], dest['cy'] = rotate(rect['cx']-pivot[0], rect['cy']-pivot[1])
    for label, box in (('Source', rect), ('Target', dest)):
        if any(x < -1e-6 or y < -1e-6 or x > width+1e-6 or y > height+1e-6 for x,y in rect_corners(box)):
            raise ValueError(label+' rectangle must stay entirely inside the image.')
    mapping = {'rect': rect, 'target': dest}
    record = {'rect': rect, 'source': source, 'target': target,
              'effective_target': effective, 'angle_delta': angle_delta, 'mapping': mapping}
    if method == 'rotate':
        record['pivot'] = pivot
    return mapping, record


def make_native_point_regions(payload, image_size):
    method = payload.get('method')
    if method == 'split':
        return make_split_regions(payload, image_size)
    if payload.get('dragging'):
        raise ValueError('Finish the current drag before generating.')
    regions = payload.get('regions', [payload])
    if not isinstance(regions, list) or not regions:
        raise ValueError('Complete at least one rectangle point drag first.')
    mappings, records, seen = [], [], set()
    for index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ValueError('Invalid rectangle drag record.')
        identity = str(region.get('id', index))
        if identity in seen:
            raise ValueError('Duplicate rectangle ID: '+identity)
        seen.add(identity)
        try:
            mapping, record = make_rigid_mapping(region, image_size, method)
        except ValueError as exc:
            raise ValueError(f'Rectangle #{identity}: {exc}') from exc
        mappings.append(mapping)
        records.append(dict(record, id=region.get('id', index)))
    return mappings, {'edit_mode': method+'_rectangle_point_v1', 'regions': records,
                      'mappings': mappings, 'overlap_order': 'editor_order_later_wins'}
