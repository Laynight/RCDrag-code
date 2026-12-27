"""CPU checks from repository root: python examples/test_point_drag_control.py -v"""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from rcdrag.point_drag_control import (make_mapping, rect_corners, deform_coordinates,
                                warp_preview, warp_point_position_ids, point_control,
                                deformation_warning)


class PointDragTests(unittest.TestCase):
    def setUp(self):
        self.mapping = make_mapping(None, {
            'rect': {'cx': 50, 'cy': 50, 'w': 60, 'h': 60, 'angle': 0},
            'source': [50, 50], 'target': [55, 60],
        }, (100, 100))

    def test_handle_and_inverse(self):
        np.testing.assert_allclose(deform_coordinates([[50, 50]], self.mapping), [[55, 60]])
        np.testing.assert_allclose(deform_coordinates([[55, 60]], self.mapping, forward=False), [[50, 50]])
        points = np.random.default_rng(0).uniform(0, 100, (1000, 2))
        warped = deform_coordinates(points, self.mapping)
        np.testing.assert_allclose(deform_coordinates(warped, self.mapping, forward=False), points, atol=1e-10)

    def test_fixed_edges_and_exterior(self):
        c = rect_corners(self.mapping['rect'])
        edges = np.concatenate([c[i]+np.linspace(0, 1, 101)[:, None]*(c[(i+1)%4]-c[i]) for i in range(4)])
        outside = np.array([[0, 0], [99, 99], [19, 50], [50, 81]])
        np.testing.assert_allclose(deform_coordinates(edges, self.mapping), edges, atol=1e-10)
        np.testing.assert_array_equal(deform_coordinates(outside, self.mapping), outside)
        self.assertEqual(self.mapping['rect'], self.mapping['target'])

    def test_rotated_mask(self):
        mapping = make_mapping(None, {'rect': {'cx': 50, 'cy': 50, 'w': 60, 'h': 40, 'angle': 30},
                                     'source': [50, 50], 'target': [55, 55]}, (100, 100))
        corners = rect_corners(mapping['rect'])
        np.testing.assert_allclose(deform_coordinates(corners, mapping), corners, atol=1e-10)
        np.testing.assert_allclose(deform_coordinates([[50, 50]], mapping), [[55, 55]])

    def test_preview_is_inverse_sampling(self):
        original = np.random.default_rng(4).integers(0, 256, (100, 100, 3), dtype=np.uint8)
        original[50, 50] = [255, 0, 0]
        result = np.array(warp_preview(Image.fromarray(original), self.mapping))
        np.testing.assert_array_equal(result[60, 55], original[50, 50])
        np.testing.assert_array_equal(result[:20], original[:20])
        np.testing.assert_array_equal(result[:, :20], original[:, :20])

    def test_actual_reported_drag(self):
        source = [277.45454545454544, 303.6818181818182]
        target = [276, 355.3181818181818]
        mapping = make_mapping(None, {'rect': {'cx': 286.1818181818182, 'cy': 308.04545454545456,
                                  'w': 138.18181818181816, 'h': 103.27272727272725, 'angle': 0},
                                  'source': source, 'target': target}, (512, 512))
        np.testing.assert_allclose(deform_coordinates([source], mapping), [target])
        np.testing.assert_allclose(deform_coordinates([target], mapping, forward=False), [source])
        np.testing.assert_allclose(deform_coordinates(rect_corners(mapping['rect']), mapping), rect_corners(mapping['rect']))
        self.assertIn('4.4', deformation_warning(mapping))

    def test_invalid_target(self):
        for target in ([50, 80], [50, 90], [float('nan'), 50], [50, 50]):
            with self.assertRaises(ValueError):
                make_mapping(None, {'rect': self.mapping['rect'], 'source': [50, 50], 'target': target}, (100, 100))

    def test_position_ids_and_both_directions(self):
        import torch
        yy, xx = np.mgrid[:20, :20]
        ids = torch.tensor(np.stack((np.full_like(xx, 7), yy, xx), axis=-1).reshape(-1, 3), dtype=torch.float32)
        for forward, index, expected in [(True, 10*20+10, [7, 12, 11]), (False, 12*20+11, [7, 10, 10])]:
            out = warp_point_position_ids(ids, self.mapping, grid_height=20, grid_width=20,
                                          image_height=100, image_width=100, forward=forward)
            torch.testing.assert_close(out[index], torch.tensor(expected, dtype=out.dtype))
            torch.testing.assert_close(out[:, 0], ids[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(out[:20], ids[:20], rtol=0, atol=0)
            self.assertFalse(torch.equal(out, ids))
        batched = warp_point_position_ids(ids[None].expand(2, -1, -1), self.mapping, grid_height=20,
                                         grid_width=20, image_height=100, image_width=100, forward=True)
        self.assertEqual(tuple(batched.shape), (2, 400, 3))

    def test_pipeline_adapter_restores_original_on_error(self):
        module = types.ModuleType('RCdrag_kontext_pipeline')
        previous = lambda *args, **kwargs: 'original'
        module.warp_position_ids = previous
        with patch.dict(sys.modules, {'RCdrag_kontext_pipeline': module}):
            with self.assertRaisesRegex(RuntimeError, 'simulated'):
                with point_control() as audit:
                    self.assertEqual(module.warp_position_ids(None, [{'rect': {}}]), 'original')
                    with patch('rcdrag.point_drag_control.warp_point_position_ids', return_value='deformed'):
                        self.assertEqual(module.warp_position_ids(None, [self.mapping]), 'deformed')
                    self.assertEqual(audit['position_control_calls'], 1)
                    raise RuntimeError('simulated')
            self.assertIs(module.warp_position_ids, previous)


if __name__ == '__main__':
    unittest.main()
