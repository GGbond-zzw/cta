from pathlib import Path
import argparse, hashlib, json, shutil
import pandas as pd

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Validate licensed RQData snapshots and stage benchmark files')
parser.add_argument('--inputs',type=Path,required=True)
parser.add_argument('--stage-benchmark',action='store_true')
args=parser.parse_args()
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def config(name):
    return json.loads((root/'config'/name).read_text(encoding='utf8'))
for name,h in config('input_hashes.json').items():
    if digest(args.inputs/name)!=h:
        raise ValueError('Input mismatch: '+name)
if args.stage_benchmark:
    cfg=config('benchmark.json')
    if digest(args.inputs/cfg['raw_file'])!=cfg['source_sha256']:
        raise ValueError('Benchmark mismatch')
    for key in ('raw_file','normalized_file'):
        source=args.inputs/cfg[key]
        target=root/cfg[key]
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and digest(source)!=digest(target):
            raise FileExistsError(target)
        if not target.exists():
            shutil.copyfile(source,target)
print('Input snapshots verified')
