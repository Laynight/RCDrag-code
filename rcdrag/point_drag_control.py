"""Fixed-mask single-point deformation adapter for RCDrag Kontext.

Keep this file beside examples/drag_point_app.py.

This is a demo extension, not the official paper's rectangle transform.
Four triangles connect the handle point to the fixed rectangle corners.
Moving the handle to an interior target produces an invertible piecewise
affine deformation. Boundary and exterior coordinates stay unchanged.
Only the early LIC position control is replaced; Kontext denoising and
RCDrag's recover_step logic remain in the original pipeline.
"""
from __future__ import annotations

import copy
import importlib
import json
import math
from contextlib import contextmanager
from threading import RLock

import numpy as np

_LOCK = RLock()


def normalized_rect(rect):
    w, h = float(rect['w']), float(rect['h'])
    cx = float(rect['cx']) if 'cx' in rect else float(rect.get('x', 0)) + w / 2
    cy = float(rect['cy']) if 'cy' in rect else float(rect.get('y', 0)) + h / 2
    angle = float(rect.get('angle', 0))
    if not all(math.isfinite(v) for v in (cx, cy, w, h, angle)) or min(w, h) <= 1:
        raise ValueError('掩码宽高必须大于 1，且所有参数必须为有限数值。')
    return dict(cx=cx, cy=cy, w=w, h=h, angle=angle)


def rect_corners(rect):
    r = normalized_rect(rect)
    theta = math.radians(r['angle'])
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    return (local * [r['w']/2, r['h']/2]) @ rotation.T + [r['cx'], r['cy']]


def edge_margin(point, rect):
    r = normalized_rect(rect)
    theta = math.radians(r['angle'])
    dx, dy = np.asarray(point) - [r['cx'], r['cy']]
    u = dx*math.cos(theta) + dy*math.sin(theta)
    v = -dx*math.sin(theta) + dy*math.cos(theta)
    return min(r['w']/2-abs(u), r['h']/2-abs(v))


def make_mapping(original, payload, image_size):
    try:
        data = json.loads(payload) if isinstance(payload, str) else payload
        rect = normalized_rect(data.get('rect') or (original or {})['rect'])
        source, target = np.asarray(data['source'], dtype=float), np.asarray(data['target'], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('请先框选掩码，再完成一次掩码内部的点拖拽。') from exc
    if source.shape != (2,) or target.shape != (2,) or not np.isfinite([source, target]).all():
        raise ValueError('源点和目标点必须是有效的二维坐标。')
    width, height = image_size
    corners = rect_corners(rect)
    if np.any(corners < -1e-6) or np.any(corners > np.array([width, height]) + 1e-6):
        raise ValueError('固定掩码不能超出图像边界，请重新框选。')
    # A strict interior constraint avoids collapsed or flipped triangles.
    if min(edge_margin(source, rect), edge_margin(target, rect)) < 1:
        raise ValueError('源点和目标点都必须位于固定掩码内，距边界至少 1 像素；请扩大掩码。')
    if np.linalg.norm(target-source) < 1:
        raise ValueError('拖拽距离至少需要 1 个原图像素。')
    return {
        'rect': rect, 'target': copy.deepcopy(rect),
        'point_drag': {'version': 1, 'source': source.tolist(), 'target': target.tolist()},
    }


def deformation_warning(mapping):
    control = mapping['point_drag']
    margin = edge_margin(control['target'], mapping['rect'])
    distance = float(np.linalg.norm(np.subtract(control['target'], control['source'])))
    if margin < max(8, distance * .2):
        return (f'目标点距固定边界仅 {margin:.1f} 像素，可能强烈压缩边缘内容。'
                '建议把掩码向目标方向扩大，或缩短拖拽距离。')
    return ''


def deform_coordinates(points, mapping, *, forward=True):
    """Evaluate F(source)=target, or inverse F(target)=source, in pixel space."""
    values = np.asarray(points, dtype=np.float64)
    if values.shape[-1] != 2:
        raise ValueError('Coordinates must have shape (..., 2).')
    flat = values.reshape(-1, 2)
    control = mapping['point_drag']
    center_from = np.asarray(control['source' if forward else 'target'], dtype=float)
    center_to = np.asarray(control['target' if forward else 'source'], dtype=float)
    boundary = rect_corners(mapping['rect'])
    output = flat.copy()
    assigned = np.zeros(len(flat), dtype=bool)
    for i in range(4):
        a, b = boundary[i], boundary[(i+1) % 4]
        basis = np.column_stack((a-center_from, b-center_from))
        if abs(np.linalg.det(basis)) < 1e-8:
            raise ValueError('点与掩码边界重合，无法建立局部变形。')
        uv = (flat-center_from) @ np.linalg.inv(basis).T
        weight = 1-uv[:, 0]-uv[:, 1]
        inside = (~assigned & (uv[:, 0] >= -1e-10) & (uv[:, 1] >= -1e-10) & (weight >= -1e-10))
        # Only the center vertex moves. Every boundary segment is fixed.
        output[inside] += np.maximum(weight[inside], 0)[:, None] * (center_to-center_from)
        assigned[inside] = True
    return output.reshape(values.shape)


def warp_preview(image, mapping):
    """Geometric diagnostic only; this does not invoke the diffusion model."""
    import cv2
    from PIL import Image

    width, height = image.size
    yy, xx = np.mgrid[:height, :width]
    coordinates = np.stack((xx, yy), axis=-1)
    sample = deform_coordinates(coordinates, mapping, forward=False).astype(np.float32)
    result = cv2.remap(np.asarray(image.convert('RGB')), sample[..., 0], sample[..., 1],
                       interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(result)


def warp_point_position_ids(position_ids, mapping, *, grid_height, grid_width,
                            image_height, image_width, forward, spatial_axes=(1, 2)):
    """Apply F to reference IDs or inverse F to target IDs, as in RCDrag LIC.

    Official Kontext spatial axes are (row, column), in grid-cell units.
    Evaluate the displacement analytically instead of rounding it to pixels.
    """
    import torch

    if position_ids.ndim not in (2, 3) or position_ids.shape[-2] != grid_height*grid_width:
        raise ValueError('Unexpected Kontext position-ID grid shape.')
    if min(grid_height, grid_width, image_height, image_width) <= 0:
        raise ValueError('Invalid grid/image size.')
    yy, xx = np.mgrid[:grid_height, :grid_width]
    pixels = np.stack((xx*image_width/grid_width, yy*image_height/grid_height), axis=-1)
    delta = deform_coordinates(pixels, mapping, forward=forward) - pixels
    offset = np.stack((delta[..., 1]*grid_height/image_height,
                       delta[..., 0]*grid_width/image_width), axis=-1).reshape(-1, 2)
    offset = torch.as_tensor(offset, device=position_ids.device, dtype=torch.float32)
    result = position_ids.clone()
    for index, axis in enumerate(spatial_axes):
        result[..., axis] = (position_ids[..., axis].float() + offset[:, index]).to(position_ids.dtype)
    return result


@contextmanager
def point_control():
    """Temporarily adapt the original pipeline's position helper, restoring on exit.

    Serialized by the app and this lock. No repository pipeline file is edited.
    The audit rejects a silently ignored point-control payload.
    """
    module = importlib.import_module('RCdrag_kontext_pipeline')
    with _LOCK:
        previous = module.warp_position_ids
        audit = {'position_control_calls': 0}

        def dispatch(position_ids, mappings, **kwargs):
            if not any('point_drag' in item for item in mappings):
                return previous(position_ids, mappings, **kwargs)
            if len(mappings) != 1:
                raise ValueError('此 demo 仅支持一个固定掩码和一对拖拽点。')
            audit['position_control_calls'] += 1
            return warp_point_position_ids(position_ids, mappings[0], **kwargs)

        module.warp_position_ids = dispatch
        try:
            yield audit
        finally:
            module.warp_position_ids = previous
