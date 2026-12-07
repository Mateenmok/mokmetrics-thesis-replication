"""List, import, or verify original data sources; download where permitted."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import urllib.request
import time
import os
import tempfile

HERE = Path(__file__).resolve().parent


def sources():
    with gzip.open(HERE / 'sources.csv.gz', 'rt', newline='') as f:
        return list(csv.DictReader(f))


def read_snapshot(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == '.gz' else data


def verified(raw, entry):
    path = raw / entry['file']
    data = read_snapshot(path)
    if hashlib.sha256(data).hexdigest() != entry['sha256_uncompressed']:
        raise ValueError(f"Snapshot differs from the archived source: {entry['file']}")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['list', 'verify', 'import', 'fetch-retrosheet', 'fetch-authorized'])
    p.add_argument('--raw', type=Path, default=Path('data/raw'))
    p.add_argument('--prefix', default='', help='Restrict to file names beginning with this prefix')
    p.add_argument('--from-directory',type=Path,help='Previously obtained snapshots with the same relative names (gzip optional)')
    a = p.parse_args()
    if a.action == 'import' and not a.from_directory:
        p.error('import requires --from-directory')
    if a.action == 'fetch-authorized' and not a.prefix:
        p.error('Specify a provider/file --prefix covered by your provider access')
    entries = [r for r in sources() if r['file'].startswith(a.prefix)]
    if a.action == 'fetch-retrosheet':
        entries = [r for r in entries if r['file'].startswith('retrosheet/')]
    if not entries:
        p.error('No matching sources')
    for r in entries:
        if a.action == 'list':
            print(r['file'], r['retrieved'], r['url'], sep='\t')
            continue
        target = a.raw / r['file']
        if a.action != 'verify' and not target.exists():
            if a.action == 'import':
                src = a.from_directory / r['file']
                if not src.exists() and src.suffix == '.gz':
                    src = src.with_suffix('')
                data = read_snapshot(src)
            else:
                request = urllib.request.Request(r['url'],headers={'User-Agent':'Academic thesis replication/1.0'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = response.read()
                time.sleep(1)
            if hashlib.sha256(data).hexdigest() != r['sha256_uncompressed']:
                raise ValueError(f"Source differs from the recorded snapshot: {r['file']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
                f.write(gzip.compress(data,mtime=0) if target.suffix=='.gz' else data)
                tmp=Path(f.name)
            try:
                os.link(tmp,target)
            finally:
                tmp.unlink()
        verified(a.raw, r)
    if a.action != 'list':
        print(f'{len(entries):,} source fingerprints verified.')


if __name__ == '__main__':
    main()
