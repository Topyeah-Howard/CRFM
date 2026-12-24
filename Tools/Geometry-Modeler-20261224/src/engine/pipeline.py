from pathlib import Path
import subprocess,sys,os,hashlib,numpy as np
def run(*cmd):
 print('>',*cmd,flush=True)
 subprocess.run(cmd,check=True)
py=sys.executable
for name in ('refine','clean','fuse'):
 run('g++','-O3','-shared','-fPIC',name+'.cpp','-o',name+'.so')
Path('base.cjs').write_bytes(b'\n'.join(Path(n+'.js').read_bytes() for n in ['core','mesh','validate','baseline']))
run('node','base.cjs','0')
for stage in ['motion','refine','gather','fuse','clean']:
 run(py,'-u',stage+'.py','0')
