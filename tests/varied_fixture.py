"""Freeze one varied benchmark source. Pass --prompt-tokens 131008 to select the prefix."""
from pathlib import Path
import argparse
import hashlib
import json
import codecs

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
parser.add_argument('sources', nargs='+', type=Path, help='UTF-8 text sources in interleaving order')
args = parser.parse_args()
manifest = {}
def chunks(path):
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder('utf8')()
    with path.open('rb') as f:
        while data := f.read(4096):
            digest.update(data)
            yield decoder.decode(data)
        yield decoder.decode(b'', final=True)
    manifest[str(path)] = digest.hexdigest()

if len(set(args.sources)) != len(args.sources):
    parser.error('duplicate source')
active = [chunks(path) for path in args.sources]
digest = hashlib.sha256()
with args.output.open('xb') as out:
    while active:
        for source in active.copy():
            part = next(source, None)
            if part is None:
                active.remove(source)
            elif part:
                data = (part + '\n\n').encode()
                out.write(data)
                digest.update(data)
print(json.dumps(dict(file=str(args.output), sha256=digest.hexdigest(), sources=manifest), indent=2))
