"""Reassemble the unmodified original delivery, using only Python's standard library."""
import hashlib
from pathlib import Path
from zipfile import ZipFile
root=Path(__file__).resolve().parent
target=root/'Geometry-Modeler.zip'
expected='10ea5b2cccfc5b9bddd158f82017585af6370f39cf1588e04f0ee528df9deaae'
data=b''.join((root/'archive'/f'Geometry-Modeler.zip.part{i:02d}').read_bytes() for i in range(7))
if hashlib.sha256(data).hexdigest()!=expected:
    raise SystemExit('SHA-256 mismatch. Check the seven archive parts.')
if target.exists():
    if target.read_bytes()!=data:
        raise SystemExit('Existing file differs. No files changed.')
else:
    with target.open('xb') as stream:
        stream.write(data)
with ZipFile(target) as package:
    if package.testzip() is not None:
        raise SystemExit('ZIP integrity check failed.')
print('OK',expected,target)
