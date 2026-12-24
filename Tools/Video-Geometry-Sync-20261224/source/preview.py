"""Build an offline measurement visualization from a local input and its output folder."""
import sys,json,base64,zlib,hashlib
from e10_input import *
import cv2 as cv
def enc(b):return base64.b64encode(b).decode('ascii')
def make(src,root,path):
 root=Path(root);data=json.loads((root/'index.json').read_text())
 if (root/'video.sha256').read_text().strip()!=hashlib.file_digest(open(src,'rb'),'sha256').hexdigest():raise ValueError('video does not match')
 T=data['frames'];items=[dict(t=t,owners={}) for t in data['seconds']]
 for key,owner in data['owners'].items():
  for i,row in enumerate(items):
   z=observations(root,key,i)
   if z is not None:
    tag=z['region'].astype('u1')+z['outline']+z['structure']*np.uint8(2)
    row['owners'][key]=dict(mask=enc(zlib.compress(tag.tobytes())),p=[])
  for j,clip in enumerate(owner['parts']):
   name=Path(clip['file']);x,m=load_e10(root/name)
   with np.load(root/'meta'/name.name) as meta:
    pos=x*np.array([meta['radius_px'],-meta['radius_px']])+meta['center_px'][:,None]
    kind=meta['kind']
    for k,fr in enumerate(meta['frame']):
     ids=np.flatnonzero(m[k])
     items[fr]['owners'][key].update(p=np.column_stack([np.rint(pos[k,ids]),ids,kind[ids]]).astype(int).tolist(),part=j)
 cap=cv.VideoCapture(str(src));cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
 for row in items:
  ok,f=cap.read()
  if not ok:raise ValueError('decode error')
  row['src']=enc(cv.imencode('.jpg',f,[cv.IMWRITE_JPEG_QUALITY,90])[1])
 cap.release()
 template=Path(__file__).with_name('preview.tpl').read_text(encoding='utf8')
 with open(path,'x',encoding='utf8') as out:
  out.write(template.replace('/*DATA*/',json.dumps(dict(width=data['width'],height=data['height'],items=items),separators=(',',':'))))
if __name__=='__main__':make(*sys.argv[1:])
