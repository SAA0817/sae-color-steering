"""Verify portable package bytes against its local manifest."""
import hashlib,json,pathlib
p=pathlib.Path(__file__).resolve().parent;expected=json.loads((p/'SHA256SUMS.json').read_bytes())
for name,digest in expected.items():
    path=p/name
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Hash mismatch: '+name)
print('PASS',len(expected),'files')
