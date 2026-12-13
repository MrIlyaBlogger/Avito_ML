import base64
import hashlib
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

from data import DATA, KEYS, OUT, source
import polars as pl
import numpy as np


def verify(packed):
    frame = pl.read_csv(OUT / "submission.csv", schema_overrides={"score": pl.Float64}).sort(KEYS)
    if frame.columns != [*KEYS, "score"] or not frame["score"].is_finite().fill_null(False).all():
        raise ValueError("Invalid submission")
    template = pl.read_csv(DATA / "sample_submission.csv", columns=KEYS).sort(KEYS)
    if not template.equals(frame.select(KEYS)) or template.n_unique() != len(frame):
        raise ValueError("Key mismatch with sample_submission.csv")
    header, fingerprint, payload = packed.read_text(encoding="ascii").splitlines()
    ref = (DATA / "packed_sample_submission.csv").read_text(encoding="ascii").splitlines()
    if [header, fingerprint] != ref[:2]:
        raise ValueError("Different test fingerprint or format")
    frame = frame.with_columns(index=pl.int_range(pl.len()).over("search_id"))
    expected = (frame.sort(["search_id", "score", "item_id"], descending=[False, True, False])
                .group_by("search_id", maintain_order=True).head(10))
    width = frame["index"].max()
    dtype = "u1" if width < 256 else "<u2" if width < 65536 else "<u4"
    raw = zlib.decompress(base64.b64decode(payload, validate=True))
    np.testing.assert_array_equal(np.frombuffer(raw, dtype=dtype), expected["index"].to_numpy())
    print(len(frame), "pairs, ", frame["search_id"].n_unique(), "searches, ", len(expected), "top entries")
    print("test fingerprint", fingerprint)
    print("packed sha256", hashlib.sha256(packed.read_bytes()).hexdigest())


def pack():
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        path = Path(directory) / "submission-top10.txt"
        subprocess.run([sys.executable, "-X", "utf8", str(DATA / "pack_submission.py"), str(OUT / "submission.csv"),
                        "--candidates", str(source("test")), "--output", str(path)], check=True)
        verify(path)
        path.replace(OUT / path.name)


if __name__ == "__main__":
    pack()
