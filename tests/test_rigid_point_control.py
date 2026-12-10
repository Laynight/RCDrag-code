import unittest
import math
from rcdrag.rigid_point_control import make_rigid_mapping, make_native_point_regions


class RigidTests(unittest.TestCase):
    def test_custom_pivot_moves_box_center_and_rotates_corners(self):
        import numpy as np
        from rcdrag.point_drag_control import rect_corners
        p=dict(self.drag(target=(80,160)),pivot=[80,100])
        mapping,record=make_rigid_mapping(p,(300,300),'rotate')
        self.assertEqual(record['pivot'],[80,100])
        self.assertAlmostEqual(mapping['target']['cx'],80)
        self.assertAlmostEqual(mapping['target']['cy'],120)
        np.testing.assert_allclose(record['effective_target'],[80,130])
        corners=rect_corners(mapping['rect'])-[80,100]
        expected=np.stack([-corners[:,1],corners[:,0]],axis=1)+[80,100]
        np.testing.assert_allclose(rect_corners(mapping['target']),expected,atol=1e-8)

    def test_external_pivots_and_validation(self):
        for pivot in ([40,100],[160,100]):
            mapping,record=make_rigid_mapping(dict(self.drag(target=(pivot[0],160)),pivot=pivot),(300,300),'rotate')
            self.assertEqual(record['pivot'],pivot)
            self.assertNotEqual(mapping['target']['cy'],100)
        for pivot in (None,[1],[float('nan'),2],[-1,100],[301,100]):
            with self.subTest(pivot=pivot),self.assertRaises(ValueError):
                make_rigid_mapping(dict(self.drag(),pivot=pivot),(300,300),'rotate')

    def drag(self, source=(110,100), target=(150,130), angle=30):
        return dict(rect=dict(cx=100,cy=100,w=60,h=40,angle=angle),source=source,target=target)

    def test_full_translation(self):
        m,r=make_rigid_mapping(self.drag(),(300,300),'move')
        self.assertEqual((m['target']['cx'],m['target']['cy']),(140,130))
        for key in ('w','h','angle'):self.assertEqual(m['rect'][key],m['target'][key])
        self.assertEqual(r['effective_target'],[150,130])

    def test_rotation_and_projection(self):
        m,r=make_rigid_mapping(self.drag(target=(100,140)),(300,300),'rotate')
        self.assertAlmostEqual(m['target']['angle'],120)
        self.assertAlmostEqual(r['effective_target'][0],100)
        self.assertAlmostEqual(r['effective_target'][1],110)
        for key in ('cx','cy','w','h'):self.assertEqual(m['rect'][key],m['target'][key])

    def test_negative_rotation(self):
        m,r=make_rigid_mapping(self.drag(target=(100,80)),(300,300),'rotate')
        self.assertEqual(r['angle_delta'],-90)
        self.assertEqual(m['target']['angle'],300)

    def test_multiple_boxes_and_records(self):
        for method in ('move','rotate'):
            regions=[dict(self.drag(target=(100,130)),id=1),dict(self.drag(target=(80,100)),id=2)]
            mappings,record=make_native_point_regions(dict(method=method,regions=regions),(300,300))
            self.assertEqual(len(mappings),2)
            self.assertEqual([r['id'] for r in record['regions']],[1,2])
            self.assertEqual(mappings,[make_rigid_mapping(p,(300,300),method)[0] for p in regions])

    def test_invalid_controls_and_bounds(self):
        cases=[('move',self.drag(target=(110,100))),('move',self.drag(target=(299,100))),
               ('rotate',self.drag(source=(100,100))),('rotate',self.drag(target=(100,100))),
               ('rotate',self.drag(target=(120,100))),('move',self.drag(source=(0,0))),
               ('move',self.drag(target=(math.nan,0)))]
        for mode,p in cases:
            with self.subTest(mode=mode,p=p),self.assertRaises(ValueError):make_rigid_mapping(p,(300,300),mode)
        for payload in ({'method':'move','regions':[]},{'method':'rotate','dragging':True}):
            with self.assertRaises(ValueError):make_native_point_regions(payload,(300,300))


if __name__=='__main__':unittest.main()
