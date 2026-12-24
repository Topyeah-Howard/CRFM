"""Full-source training boundary. No rate, size or frame range parameters."""
from pathlib import Path
import json,subprocess as sp
from fractions import Fraction
import numpy as np

def require(ok,msg):
    if not ok: raise ValueError(msg)

def probe(path):
    p=Path(path).resolve(strict=True)
    data=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames,sample_aspect_ratio:frame=width,height,best_effort_timestamp_time',
        '-of','json',str(p)]))
    s=data['streams'][0]
    w,h=s['width'],s['height']
    require(min(w,h)>=256,f'{p}: {w}x{h} below minimum')
    require(s.get('sample_aspect_ratio','1:1') in ('1:1','N/A'), 'non-square pixels unsupported')
    frames=data['frames']
    require(len(frames)>4,'insufficient source frames')
    require(int(s.get('nb_frames',len(frames)))==len(frames),'incomplete stream')
    require(all((f['width'],f['height'])==(w,h) for f in frames),'in-stream size change')
    times=[f['best_effort_timestamp_time'] for f in frames]
    require(all(Fraction(a)<Fraction(b) for a,b in zip(times,times[1:])),'invalid timestamps')
    return dict(source=str(p),width=w,height=h,ratio=str(Fraction(w,h)),timestamps=times)

def corpus(paths):
    clips=[probe(p) for p in paths]
    require(len({(c['width'],c['height']) for c in clips})>1,'fixed resolution')
    require(len({c['ratio'] for c in clips})>1,'fixed aspect ratio')
    return clips

def frames(c):
    h,w=c['height'],c['width']
    args=['ffmpeg','-nostdin','-v','error','-xerror','-noautorotate','-i',c['source'],
          '-map','0:v:0','-vsync','0','-pix_fmt','bgr24','-threads','1','-f','rawvideo','-']
    with sp.Popen(args,stdout=sp.PIPE) as proc:
        try:
            for i,t in enumerate(c['timestamps']):
                buf=proc.stdout.read(h*w*3)
                require(len(buf)==h*w*3,'short decode')
                yield i,t,np.frombuffer(buf,np.uint8).reshape(h,w,3)
            require(not proc.stdout.read(1) and proc.wait()==0,'decode count/error')
        finally:
            if proc.poll() is None: proc.kill()
