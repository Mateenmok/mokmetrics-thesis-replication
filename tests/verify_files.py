"""Verify every shipped acquisition manifest and derived input before running an analysis."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def verify():
    manifest=ROOT/"data"/"SHA256SUMS"
    expected={}
    for line in manifest.read_text().splitlines():
        digest,name=line.split("  ",1)
        path=Path(name)
        if path.is_absolute() or ".." in path.parts or path in expected:
            raise ValueError(f"Invalid manifest entry: {name}")
        expected[path]=digest
    for path,wanted in expected.items():
        target=ROOT/path
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"Missing regular input: {path}")
        with target.open("rb") as f:
            actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=wanted:
            raise ValueError(f"Input checksum differs: {path}")
    print(f"Verified {len(expected)} frozen input files.")

if __name__=="__main__":
    verify()
