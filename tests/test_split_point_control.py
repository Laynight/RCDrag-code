"""CPU tests: python examples/test_split_point_control.py -v

Native pipeline contract tests additionally require the RCDrag repository on
sys.path (normal when run from its root). They use a fake model, not GPU weights.
"""
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rcdrag.split_point_control import make_split_mappings, make_split_regions


def world(p, rect):
    a = math.radians(rect['angle'])
    return [rect['cx'] + math.cos(a)*p[0] - math.sin(a)*p[1],
            rect['cy'] + math.sin(a)*p[0] + math.cos(a)*p[1]]


def local(p, rect):
    a = math.radians(rect['angle'])
    dx, dy = p[0]-rect['cx'], p[1]-rect['cy']
    return [math.cos(a)*dx + math.sin(a)*dy, -math.sin(a)*dx + math.cos(a)*dy]


def drag(start=(0, -10), end=(3, 15), angle=0):
    rect = dict(cx=100, cy=100, w=100, h=80, angle=angle)
    return dict(enabled=True, method='split', rect=rect,
                source=world(start, rect), target=world(end, rect))


class SplitGeometryTests(unittest.TestCase):
    def test_multiple_regions_preserve_independent_mapping(self):
        first, second = dict(drag(), id=1), dict(drag((0, 0), (20, 3), 30), id=2)
        mappings, record = make_split_regions({'regions': [first, second]}, (200, 200))
        a, _ = make_split_mappings(first, (200, 200))
        b, _ = make_split_mappings(second, (200, 200))
        self.assertEqual(mappings, a+b)
        self.assertEqual([r['axis'] for r in record['regions']], ['y', 'x'])
        self.assertEqual([r['id'] for r in record['regions']], [1, 2])
        # Legacy single-region input remains byte-for-byte equivalent as data.
        self.assertEqual(make_split_regions(first, (200, 200)), make_split_mappings(first, (200, 200)))

    def test_multi_region_invalid_input_is_not_silently_dropped(self):
        for payload in ({'regions': []}, {'regions': [drag()], 'dragging': True},
                        {'regions': [dict(drag(), id=1), dict(drag(), id=1)]},
                        {'regions': [dict(drag(), target=None)]}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                make_split_regions(payload, (200, 200))

    def test_vertical_drag_matches_two_native_boxes(self):
        mappings, record = make_split_mappings(drag(), (200, 200))
        self.assertEqual(record['axis'], 'y')
        self.assertEqual(record['effective_target'], [100, 115])
        self.assertEqual([m['rect']['h'] for m in mappings], [30, 50])
        self.assertEqual([m['target']['h'] for m in mappings], [55, 25])
        self.assertEqual([m['rect']['cy'] for m in mappings], [75, 115])
        self.assertEqual([m['target']['cy'] for m in mappings], [87.5, 127.5])
        self.assertTrue(all(set(m) == {'rect', 'target'} for m in mappings))

    def test_horizontal_both_directions_and_tie(self):
        for end in ((25, 3), (-25, 3), (25, 25)):
            with self.subTest(end=end):
                mappings, record = make_split_mappings(drag((0, 0), end), (200, 200))
                self.assertEqual(record['axis'], 'x')
                self.assertEqual(record['effective_target'], [100+end[0], 100])
                self.assertEqual([m['target']['w'] for m in mappings], [50+end[0], 50-end[0]])

    def test_rotation_coverage_adjacency_and_point_correspondence(self):
        for angle in (0, 30, 90, -60, 359):
            for end in ((25, 3), (3, 25), (-25, 3), (3, -25), (25, 25)):
                with self.subTest(angle=angle, end=end):
                    p = drag((0, 0), end, angle)
                    mappings, record = make_split_mappings(p, (200, 200))
                    axis = 0 if record['axis'] == 'x' else 1
                    dim = 'w' if axis == 0 else 'h'
                    for key in ('rect', 'target'):
                        parts = [m[key] for m in mappings]
                        self.assertAlmostEqual(sum(r['w']*r['h'] for r in parts), 8000)
                        bounds = [(local([r['cx'], r['cy']], p['rect'])[axis]-r[dim]/2,
                                   local([r['cx'], r['cy']], p['rect'])[axis]+r[dim]/2) for r in parts]
                        self.assertAlmostEqual(bounds[0][0], -p['rect'][dim]/2)
                        self.assertAlmostEqual(bounds[0][1], bounds[1][0])
                        self.assertAlmostEqual(bounds[1][1], p['rect'][dim]/2)
                    # Both affine rectangle maps send the source to the same projected target.
                    for m in mappings:
                        q = local(p['source'], m['rect'])
                        mapped = world([q[0]*m['target']['w']/m['rect']['w'],
                                        q[1]*m['target']['h']/m['rect']['h']], m['target'])
                        np.testing.assert_allclose(mapped, record['effective_target'], atol=1e-8)

    def test_invalid_and_degenerate_input(self):
        for end in ((0, -10), (0, -9.5), (0, 39), (0, 40), (0, 45), (float('nan'), 0)):
            with self.subTest(end=end), self.assertRaises(ValueError):
                make_split_mappings(drag(end=end), (200, 200))
        for payload in ({}, {'rect': {}}, dict(drag(), source=None)):
            with self.assertRaises(ValueError):
                make_split_mappings(payload, (200, 200))
        with self.assertRaises(ValueError):
            make_split_mappings(drag(angle=30), (120, 120))


try:
    from rcdrag import geometry
    import rcdrag.point_app_runtime as runtime
    NATIVE = True
except ModuleNotFoundError as exc:
    if exc.name not in ('rcdrag', 'rcdrag.geometry', 'rcdrag.runtime', 'rcdrag.config', 'rcdrag.model_manager'):
        raise
    NATIVE = False


@unittest.skipUnless(NATIVE, 'Run from the RCDrag repository to include native integration tests.')
class NativeContractTests(unittest.TestCase):
    def setUp(self):
        self.point = drag()
        yy, xx = np.mgrid[:200, :200]
        self.image = Image.fromarray(np.stack([xx, yy, np.full_like(xx, 20)], axis=-1).astype('uint8'))
        self.payload = dict(image=geometry.image_to_data_url(self.image), mappings=[], point_edit=self.point)

    def test_native_preview_and_position_ids(self):
        image, mappings, preview = runtime.prepare_current(self.payload)
        self.assertEqual(len(geometry.load_mappings(mappings)), 2)
        np.testing.assert_array_equal(np.array(preview)[115, 100], np.array(image)[90, 100])
        np.testing.assert_array_equal(np.array(preview)[:50], np.array(image)[:50])
        import torch
        yy, xx = np.mgrid[:200, :200]
        ids = torch.tensor(np.stack([np.full_like(xx, 7), yy, xx], axis=-1).reshape(-1, 3)).float()
        for forward, index, expected in ((True, 90*200+100, [7, 115, 100]),
                                         (False, 115*200+100, [7, 90, 100])):
            warped = geometry.warp_position_ids(ids, mappings, grid_height=200, grid_width=200,
                                                image_height=200, image_width=200, forward=forward)
            torch.testing.assert_close(warped[index], torch.tensor(expected).float(), atol=.04, rtol=0)
            torch.testing.assert_close(warped[:, 0], ids[:, 0], atol=0, rtol=0)

    def test_original_runtime_calls_model_for_lic_and_rrd(self):
        class FakeManager:
            generator_device = 'cpu'
            def get(self, pipeline_type, model_id):
                self.selected = (pipeline_type, model_id)
                def pipeline(**kwargs):
                    self.called = kwargs
                    return types.SimpleNamespace(images=[kwargs['image']])
                return pipeline
        for method in ('LIC', 'RRD'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                preview, mappings_json, path = runtime.build_preview(self.payload, directory)
                saved = json.loads((Path(path)/'split_point_drag.json').read_text())
                self.assertEqual(saved['axis'], 'y')
                manager = FakeManager()
                with patch.object(runtime, 'point_control', side_effect=AssertionError('Old point warp must not run')):
                    _, result_path = runtime.run_edit(manager, pipeline_type='kontext', model_id='local-test-model',
                        control_method=method, original_image=self.image, reference_preview=preview,
                        mappings_json=mappings_json, prompt='reconstruct the image', guidance_scale=2.5,
                        num_inference_steps=28, recover_step=10, seed=0, ref_shift=True,
                        output_root=directory, work_dir=path, editor_payload=json.dumps(self.payload))
                self.assertEqual(manager.selected, ('kontext', 'local-test-model'))
                if method == 'LIC':
                    self.assertEqual(manager.called['mappings'], json.loads(mappings_json))
                    self.assertIsNone(manager.called['refer_image'])
                else:
                    self.assertIsNone(manager.called['mappings'])
                    self.assertIs(manager.called['refer_image'], preview)
                self.assertTrue(Path(result_path).is_file())
                saved = json.loads((Path(path)/'split_point_drag.json').read_text())
                self.assertEqual(saved['control_method'], method)
                self.assertEqual(saved['effective_target'], [100, 115])


if __name__ == '__main__':
    unittest.main()
