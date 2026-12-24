"""Reassemble and verify the original delivery. Python standard library only."""
from pathlib import Path
import hashlib, shutil, tempfile, zipfile, argparse
root=Path(__file__).resolve().parent
name='Video-Geometry-Sync.zip'
expected='10874588d1c5826143b35299c3b7e8618dca890b1bd597d627e6da79ad7de551'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def require(ok,msg):
    if not ok:raise SystemExit(msg)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path.cwd())
    parser.add_argument('--unpack',action='store_true')
    options=parser.parse_args()
    out=options.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    target=out/name
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp)
        src=tmp/name
        with src.open('xb') as f:
            for i in range(25):
                part=root/'archive'/f'{name}.part{i:02d}'
                require(part.is_file(),f'Missing {part.name}')
                with part.open('rb') as p:shutil.copyfileobj(p,f)
        require(digest(src)==expected,'Wrong archive digest. Verify SHA256SUMS.')
        with zipfile.ZipFile(src) as z:
            require(z.testzip() is None,'Archive integrity error')
            if options.unpack:
                dest=out/'Video-Geometry-Sync'
                require(not dest.exists(),'Choose a new --out directory. Extracted directory already exists.')
                work=tmp/'kit'
                z.extractall(work)
                for line in (work/'SHA256SUMS').read_text(encoding='utf8').splitlines():
                    h,n=line.split(maxsplit=1)
                    require(digest(work/n)==h,f'File mismatch: {n}')
                (work/'run.sh').chmod(0o755)
        if target.exists():
            require(digest(target)==expected,'Existing ZIP differs. Choose a new --out directory.')
        else:
            with src.open('rb') as f,target.open('xb') as g:shutil.copyfileobj(f,g)
        if options.unpack:work.rename(dest)
    print('Verified',expected,target)
if __name__=='__main__':main()
