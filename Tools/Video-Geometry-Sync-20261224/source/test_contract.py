"""Unit tests. Temporary images never enter production outputs."""
import tempfile
from pathlib import Path
import numpy as np
from e10_adapter import Subject,compatible
from e10_input import iter_e10,load_e10
from audit import audit
from unittest import TestCase,main
import json

class Contract(TestCase):
 def test_time(self):
    self.assertTrue(compatible([0,.016667,.033333]))
    self.assertFalse(compatible([0,.05,.1]))
    self.assertFalse(compatible([0,.016667,.05]))
 def test_gap(self):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);(root/'meta').mkdir()
        subj=Subject('7',root,32)
        for i in [0,1,2,3,4]:
            if i==2:subj.gap(i,'missing');continue
            pixels=[(j,(j%4,j//4),1 if j<8 else 2) for j in range(16)]
            subj.rows.append((i,i/60,np.zeros(2),pixels));subj.next=16;subj.radius=4
        subj.finish()
        assert len(subj.clips)==2
        (root/'index.json').write_text(json.dumps({'owners':{'7':{'parts':subj.clips}}}))
        runs=list(iter_e10(root))
        self.assertEqual([idx.tolist() for _,idx,_,_ in runs],[[0,1],[3,4]])
        self.assertEqual(runs[0][2].shape,(2,32,2))
        self.assertTrue(np.isnan(runs[0][2][:,16:]).all())
 def test_reject(self):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'bad.npz'
        for u,m in [(np.ones((4,20,3)),np.ones((4,20),bool)),(np.ones((5,9,2)),np.ones((5,9),bool)),(np.full((2,20,2),np.nan),np.ones((2,20),bool))]:
            np.savez(path,uv=u,visible=m)
            with self.assertRaises(ValueError):load_e10(path)
if __name__=='__main__':main()
