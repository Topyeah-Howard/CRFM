import unittest
import cv2 as cv
import numpy as np
from pixel_loop import refine


class PixelTest(unittest.TestCase):
    def setUp(self):
        a = np.random.default_rng(2).uniform(35,200,(100,140,3)).astype('f')
        self.a = cv.GaussianBlur(a,(5,5),1)
        self.zero = np.zeros((100,140,2),'f')

    def test_offset(self):
        b = self.a.copy()
        b[:,:,0] += 15
        np.testing.assert_allclose(refine(self.a,b,self.zero),0,atol=1e-5)

    def test_translation(self):
        b = np.roll(self.a,1,axis=1)
        b[:,:,0] += 15
        flow = self.zero.copy()
        error = 1
        for _ in range(3):
            flow = refine(self.a,b,flow)
            e = np.linalg.norm(flow[10:-10,10:-10]-[1,0],axis=2).mean()
            self.assertLess(e,error)
            error = e
        self.assertLess(error,0.3)

    def test_flat(self):
        a = self.a*0
        np.testing.assert_array_equal(refine(a,a,self.zero),self.zero)


if __name__ == '__main__':
    unittest.main()
