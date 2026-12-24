"""Local geometry modeller. All jobs get an empty, private working directory."""
import argparse,hashlib,os,sys,shutil,zipfile,subprocess,tempfile,datetime,threading,queue,webbrowser,importlib.util
from pathlib import Path
def check():
 missing=[n for n in ['numpy','scipy'] if importlib.util.find_spec(n) is None]
 missing.extend(n for n in ['node','g++'] if not shutil.which(n))
 if missing:raise RuntimeError('Missing local dependencies: '+', '.join(missing))
 major=int(subprocess.check_output(['node','-p','process.versions.node.split(".")[0]'],text=True))
 if major<22:raise RuntimeError('Node.js 22 or newer is required')
def digest(path):
 with open(path,'rb') as f:
  h=hashlib.sha256()
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def work(x,o,d,notify=print):
 check()
 if not x or not o or not d:raise ValueError('Please select both input files and an output directory')
 x,o,d=[Path(p).expanduser().resolve() for p in (x,o,d)]
 if not x.is_file() or not o.is_file() or x.suffix.lower()!='.npy' or o.suffix.lower()!='.npz':raise ValueError('Please select an XYZ .npy file and its matching 2D observation .npz file')
 d.mkdir(exist_ok=True,parents=True)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1',PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1')
 with tempfile.TemporaryDirectory(prefix='.geometry-',dir=d) as root:
  w=Path(root)
  if zipfile.is_zipfile(sys.argv[0]):
   with zipfile.ZipFile(sys.argv[0]) as z:
    for n in z.namelist():
     if n.startswith('engine/') and not n.endswith('/'):(w/Path(n).name).write_bytes(z.read(n))
  else:shutil.copytree(Path(__file__).parent/'engine',w,dirs_exist_ok=True)
  (w/'input').mkdir()
  files=[(x,w/'input/xyz0.npy'),(o,w/'input/obs0.npz')]
  sums=[digest(a) for a,b in files]
  for a,b in files:shutil.copyfile(a,b)
  T=split=0;stage='';log=[]
  for step in ['validate_input','pipeline','export']:
   stage=step
   with subprocess.Popen([sys.executable,'-u',step+'.py'],env=env,cwd=w,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace') as proc:
    for raw in proc.stdout:
     s=raw.strip();log.append(s)
     if s.startswith('INPUT '):T,split=map(int,s.split()[1:]);notify('Input validation passed (%d frames)'%T)
     if s.startswith('> '):
      for token,label in [('g++','Compiling local C++ geometry modules'),('base.cjs','Extracting construction lines and candidate faces'),('motion.py','Estimating historical auxiliary points and relative rotations'),('refine.py','Cross-view surface refinement'),('gather.py','Gathering recurring candidate triangles'),('fuse.py','Building persistent historical surface'),('clean.py','Fusing and filtering cross-view surfaces')]:
       if token in s:stage=token;notify(label);break
     words=s.split()
     if stage in ('clean.py','refine.py','export') and words and (words[0].isdigit() or words[0]=='EXPORT'):
      j=1 if stage in ('clean.py','export') else 0
      if len(words)>j and words[j].isdigit() and split<=int(words[j])<T:
       notify({'clean.py':'Filtered fusion','refine.py':'Cross-view surface refinement','export':'Exporting results'}[stage]+' %d / %d'%(int(words[j])+1-split,T-split))
   if proc.returncode:raise RuntimeError('Processing failed\n'+'\n'.join(log[-9:]))
  for (a,b),expected in zip(files,sums):
   if digest(a)!=expected or digest(b)!=expected:raise ValueError('Input files changed during processing; publication aborted')
  out=w/'publish'
  (out/'run.log').write_text('\n'.join(log),encoding='utf8')
  dest=d/datetime.datetime.now().strftime('Geometry-%Y%m%d-%H%M%S-%f')
  out.rename(dest)
 return dest
def gui():
 import tkinter as tk
 from tkinter import ttk,filedialog,messagebox
 root=tk.Tk();root.title('CRFM Offline 3D Modeler · Cross-Frame Fusion');root.geometry('730x455');root.minsize(640,440)
 win=ttk.Frame(root,padding=22);win.pack(fill='both',expand=True);win.columnconfigure(1,weight=1)
 ttk.Label(win,text='CRFM Cross-Frame 3D Surface Modeling',font=('TkDefaultFont',18,'bold')).grid(row=0,columnspan=3,sticky='w')
 ttk.Label(win,text='Read-Only Source Coordinates  /  Local Historical Reconstruction  /  Automated Fusion').grid(row=1,columnspan=3,sticky='w',pady=(4,16))
 entries=[tk.StringVar() for i in range(3)];entries[2].set(str(Path.home()/'GeometryResults'))
 buttons=[];result=None;events=queue.Queue()
 def pick(i):
  suffix='.npy' if i==0 else '.npz'
  name=filedialog.askdirectory() if i==2 else filedialog.askopenfilename(filetypes=[('NumPy','*'+suffix)])
  if name:entries[i].set(name)
 for i,label in enumerate(['Predicted XYZ (.npy)','2D Observations (.npz)','Output Directory']):
  ttk.Label(win,text=label).grid(row=i+2,column=0,sticky='w',padx=(0,10))
  e=ttk.Entry(win,textvariable=entries[i]);e.grid(row=i+2,column=1,sticky='ew',pady=7);buttons.append(e)
  b=ttk.Button(win,text='Browse',command=lambda i=i:pick(i));b.grid(row=i+2,column=2,padx=(8,0));buttons.append(b)
 ttk.Label(win,text='First 80% frames accumulate cross-view history; final 20% export OBJ meshes and an interactive 3D viewer.').grid(row=5,columnspan=3,sticky='w',pady=8)
 state=tk.StringVar(value='Waiting for input selection')
 bar=ttk.Progressbar(win,mode='indeterminate');bar.grid(row=6,columnspan=3,sticky='ew',pady=6)
 ttk.Label(win,textvariable=state,wraplength=640).grid(row=7,columnspan=3,sticky='w',pady=6)
 def launch():
  args=[v.get() for v in entries]
  for b in buttons:b.configure(state='disabled')
  view.configure(state='disabled');bar.start();state.set('Validating inputs and local dependencies...')
  def job():
   try:events.put(('ok',work(*args,lambda msg:events.put(('msg',msg)))))
   except Exception as err:events.put(('err',str(err)))
  threading.Thread(target=job).start()
 def poll():
  nonlocal result
  while not events.empty():
   k,v=events.get()
   if k=='msg':state.set(v);continue
   bar.stop()
   for b in buttons:b.configure(state='normal')
   if k=='ok':result=v;state.set('Completed: '+str(v));view.configure(state='normal')
   else:state.set('Incomplete — please check inputs and local environment');messagebox.showerror('Modeling Failed',v)
  root.after(150,poll)
 start=ttk.Button(win,text='Start Offline Modeling',command=launch);start.grid(row=8,column=0,sticky='w',pady=10);buttons.append(start)
 view=ttk.Button(win,text='Open 3D Viewer',state='disabled',command=lambda:webbrowser.open((result/'viewer.html').as_uri()));view.grid(row=8,column=1,sticky='w')
 root.protocol('WM_DELETE_WINDOW',lambda:messagebox.showinfo('Modeling in Progress','Please wait for the active modeling run to finish before closing.') if start.instate(['disabled']) else root.destroy())
 poll();root.mainloop()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true')
 for key in ('xyz','obs','out'):p.add_argument('--'+key)
 args=p.parse_args()
 if args.check:check();print('OK')
 elif all([args.xyz,args.obs,args.out]):print(work(args.xyz,args.obs,args.out))
 elif args.obs and args.out and not args.xyz:
  from sync2d import inspect
  inspect(args.obs,args.out)
 elif len(sys.argv)==1:gui()
 else:p.error('Please provide --xyz, --obs, and --out together')
