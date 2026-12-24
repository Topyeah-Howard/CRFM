import numpy as np, json,shutil,base64,zlib,hashlib,csv,sys
from data import readbase,obj
from pathlib import Path
def pack(a,dtype):
 b=np.ascontiguousarray(a,dtype).tobytes()
 return base64.b64encode(zlib.compress(b,2)).decode('ascii')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
dst=Path('publish');dst.mkdir()
out=dst/'frames';out.mkdir()
doc=json.loads(Path('input/links.json').read_text()) if Path('input/links.json').exists() else None
if doc:shutil.copyfile('input/links.json',dst/'observed-links.json')
x=np.load('input/xyz0.npy',mmap_mode='r');r=np.load('motion0.npz')['R']
hist=np.load('history0.npz');p=hist['points'];tri=hist['faces']
mask=np.load('input/obs0.npz')['masks']
split=int(.8*len(x));count=0;linked=0
with open(dst/'viewer.html','w',encoding='utf-8') as f,open(dst/'vertices.csv','w',newline='') as log:
 pre,post=Path('viewer.tpl').read_text(encoding='utf-8').split('/*FRAMES*/')
 f.write(pre);w=csv.writer(log);w.writerow(['frame_1based','source','linked_source','unchanged','current_faces','history_faces'])
 for t,orig,_,ids,lines,_ in readbase('0'):
  with np.load(f'output0/{t}.npz') as base:b,bf=base['v'],base['f']
  vv=np.vstack([b,p@r[t].T])
  faces=np.vstack([bf,tri+len(b)])
  keep=np.load(f'selected0/{t}.npy')
  ff=faces[keep]
  if not np.array_equal(x[t,ids],vv[:len(ids)]) or not np.array_equal(orig,vv[:len(orig)]):raise ValueError('Source vertex coordinates were altered')
  if not len(ff) or ff.min()<0 or ff.max()>=len(vv) or not np.isfinite(vv).all():raise ValueError('Invalid surface triangle indices or non-finite vertices')
  if doc:
   measured={(i,j) for i,j,_ in doc['frames'][t]['links']}
   emitted={(int(ids[l[0]]),int(ids[l[-1]])) for l in lines}
   if not measured<=emitted:raise ValueError('Missing measured edges')
  frame_no=doc['frames'][t]['frame']+1 if doc else t+1
  name=f'frame-{frame_no:06}.obj'
  obj(out/name,vv,ff,ids,lines)
  used=np.count_nonzero(np.unique(ff)<len(ids));count+=len(ids);linked+=used
  w.writerow([frame_no,len(ids),used,True,keep[:len(bf)].sum(),keep[len(bf):].sum()])
  if t!=split:f.write(',\n')
  else:
   if sha(out/name)!=sha('Filtered-0.obj'):raise ValueError('Exported OBJ checksum mismatch against Filtered-0.obj')
  row=dict(t=frame_no,n=len(ids),linked=int(used),start=len(b),cut=len(bf),v=pack(vv,'<f8'),f=pack(faces,'<i4'),keep=pack(keep,'u1'),ids=pack(ids,'<i4'),lines=[l.tolist() for l in lines],size=mask.shape[1],m=pack(mask[t],'u1'))
  f.write(json.dumps(row,separators=(',',':')))
  if (t-split)%8==0:print('EXPORT',t,flush=True)
 f.write(post)
if not count or len(list(out.glob('*.obj')))!=len(x)-split:raise ValueError('Exported OBJ frame count is incomplete')
for a,b in [('audit0.csv','refine.csv'),('cleanup0.csv','filter.csv'),('history0.npz','history.npz'),('motion0.npz','motion.npz'),('views0.txt','views.txt')]:shutil.copyfile(a,dst/b)
info=dict(frames=len(x),history_frames=split,output_frames=len(x)-split,source_records=count,linked_records=int(linked),history_points=len(p),history_faces=len(tri),xyz_sha256=sha('input/xyz0.npy'),obs_sha256=sha('input/obs0.npz'),source_coordinates_unchanged=True)
(dst/'audit.json').write_text(json.dumps(info,indent=2))
print('DONE',json.dumps(info),flush=True)
