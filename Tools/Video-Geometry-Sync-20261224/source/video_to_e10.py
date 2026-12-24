"""Single local entrypoint. The output boundary contains only measured 2D observations."""
import os
os.environ.update(DO_NOT_TRACK='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse,hashlib,shutil,sys,subprocess,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def run(src,dest,limit=576):
 src=Path(src).resolve(strict=True);dest=Path(dest).resolve()
 if not src.is_file():raise ValueError('Input must be a local file')
 if dest.exists():raise FileExistsError('Choose a new output directory')
 if not 10<=limit<=100000:raise ValueError('Invalid point cap')
 dest.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.observe-') as temp:
  temp=Path(temp);roi=temp/'ROI';roi.mkdir()
  root=HERE/'observe';weights=root/'ROI'
  for line in (weights/'weights.sha256').read_text().splitlines():
   checksum,name=line.split()
   if digest(weights/name)!=checksum:raise RuntimeError('ONNX checksum mismatch '+name)
  for p in weights.glob('*.py'):shutil.copyfile(p,roi/p.name)
  for p in root.glob('*.py'):shutil.copyfile(p,temp/p.name)
  for name in ['silueta.onnx','dex.onnx']:shutil.copyfile(weights/name,roi/name)
  subprocess.run(['g++','-shared','-fPIC','-O3',str(weights/'local.cpp'),'-o',str(roi/'local.so')],check=True)
  env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join([str(roi),str(temp),os.environ.get('PYTHONPATH','')]))
  # Execute the original observer in a fresh process to isolate OpenVINO and native libraries.
  print('Silueta + Stage03 + DexiNed | full stream',flush=True)
  before=digest(src)
  subprocess.run([sys.executable,'-u','-c','from observe_all import observe;from pathlib import Path;import sys;observe(sys.argv[1],Path("obs"),False)',str(src)],cwd=temp,env=env,check=True)
  env['PYTHONPATH']=os.pathsep.join([str(HERE),env['PYTHONPATH']])
  subprocess.run([sys.executable,'-u','-c','from e10_adapter import convert;import sys;convert(sys.argv[1],"obs","tracks",int(sys.argv[2]))',str(src),str(limit)],cwd=temp,env=env,check=True)
  subprocess.run([sys.executable,'-u',str(HERE/'model_observations.py'),'tracks'],cwd=temp,env=env,check=True)
  if digest(src)!=before:raise RuntimeError('Video changed during processing')
  (temp/'tracks'/'video.sha256').write_text(before+'\n')
  (temp/'tracks').rename(dest)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('video');p.add_argument('output');p.add_argument('--cap',type=int,default=576)
 args=p.parse_args();run(args.video,args.output,args.cap)
