import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);args=p.parse_args()
manifest=json.loads(Path(__file__).with_name('weights-manifest.json').read_text())
failed=[]
for name,info in manifest.items():
 path=args.assets/name
 ok=path.is_file() and hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==info['sha256']
 print(('OK ' if ok else 'MISSING_OR_MISMATCH ')+name)
 if not ok:failed.append(name)
raise SystemExit(bool(failed))
