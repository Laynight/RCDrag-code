"""Route rectangle/split editing upstream; retain the rollback point control."""
import json
from pathlib import Path

from rcdrag.geometry import decode_editor_payload, warp_reference_image, save_mappings
from rcdrag.runtime import create_run_dir, run_edit as original_run_edit, build_preview as original_build_preview
from .point_drag_control import make_mapping, warp_preview, point_control, deformation_warning
from .rigid_point_control import make_native_point_regions


def prepare_current(payload):
    data = json.loads(payload) if isinstance(payload, str) else payload
    image, mappings = decode_editor_payload(data)
    point = data.get('point_edit')
    if point and point.get('enabled'):
        try:
            if point.get('method') in ('split', 'move', 'rotate'):
                mappings, _ = make_native_point_regions(point, image.size)
                return image, mappings, warp_reference_image(image, mappings)
            mapping = make_mapping(None, point, image.size)
        except ValueError as exc:
            import gradio as gr
            raise gr.Error(str(exc)) from exc
        warning = deformation_warning(mapping)
        if warning:
            import gradio as gr
            gr.Warning(warning)
        return image, [mapping], warp_preview(image, mapping)
    return image, mappings, warp_reference_image(image, mappings)


def build_preview(payload, output_root, dataset_dir=None):
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not (data.get('point_edit') or {}).get('enabled'):
        return original_build_preview(payload, output_root, dataset_dir=dataset_dir)
    image, mappings, preview = prepare_current(payload)
    directory = create_run_dir(output_root, dataset_dir)
    save_mappings(mappings, directory)
    if data['point_edit'].get('method') in ('split', 'move', 'rotate'):
        _, record = make_native_point_regions(data['point_edit'], image.size)
        (directory / (data['point_edit']['method'] + '_point_drag.json')).write_text(json.dumps(record, indent=2), encoding='utf-8')
    image.save(directory / 'input.png')
    preview.save(directory / 'reference_preview.png')
    if dataset_dir:
        preview.save(directory / 'refer_image.png')
    return preview, json.dumps(mappings), str(directory)


def run_edit(manager, **kwargs):
    payload = kwargs.pop('editor_payload', None)
    data = json.loads(payload) if isinstance(payload, str) and payload else (payload or {})
    point = data.get('point_edit') or {}
    mappings = json.loads(kwargs['mappings_json'])
    if not any('point_drag' in mapping for mapping in mappings):
        result, path = original_run_edit(manager, **kwargs)
        if point.get('enabled') and point.get('method') in ('split', 'move', 'rotate'):
            _, record = make_native_point_regions(point, kwargs['original_image'].size)
            for key in ('model_id', 'pipeline_type', 'control_method', 'prompt', 'guidance_scale',
                        'num_inference_steps', 'recover_step', 'seed', 'ref_shift'):
                record[key] = kwargs[key]
            (Path(path).parent / (point['method'] + '_point_drag.json')).write_text(json.dumps(record, indent=2), encoding='utf-8')
        return result, path
    # These constraints preserve the accepted rollback version's inference route.
    if kwargs['pipeline_type'] != 'kontext' or kwargs['control_method'].upper() != 'LIC':
        raise ValueError('Single-point mode uses the unchanged Kontext + LIC baseline. Select Kontext and LIC.')
    if len(mappings) != 1:
        raise ValueError('Single-point mode supports one selected source rectangle and one point pair.')
    with point_control() as audit:
        result, path = original_run_edit(manager, **kwargs)
    if audit['position_control_calls'] != 1:
        raise RuntimeError('The single-point position control was not called exactly once. Check the repository version.')
    record = {**mappings[0]['point_drag'], 'rect': mappings[0]['rect'],
              'edit_mode': 'fixed_mask_point_v1', **audit}
    for key in ('model_id', 'pipeline_type', 'control_method', 'prompt', 'guidance_scale',
                'num_inference_steps', 'recover_step', 'seed', 'ref_shift'):
        record[key] = kwargs[key]
    (Path(path).parent / 'point_drag.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return result, path
