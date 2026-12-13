import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "6")
import polars as pl

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("AVITO_DATA", ROOT / "DS Bootcamp Classic ML + LLM 27w1"))
OUT = Path(os.getenv("AVITO_OUT", ROOT / "artifacts"))
KEYS = ["search_id", "item_id"]


def source(split):
    for path in (DATA / f"{split}.csv" / f"{split}.csv", DATA / f"{split}.csv.gz", DATA / f"{split}.csv"):
        if path.is_file():
            return path
    raise FileNotFoundError(split)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        path = source(split)
        frame = pl.scan_csv(path, infer_schema_length=10000, schema_overrides={
            "price": pl.Float64, "query": pl.String, "title": pl.String,
            "user_item_hours_since_view": pl.Float64, "user_logcat_hours_since_view": pl.Float64,
            "user_logcat_median_view_price_7d": pl.Float64, "price_vs_user_logcat_median_7d": pl.Float64,
            "user_logcat_view_share_7d": pl.Float64,
        })
        print(f"Reading {path}", flush=True)
        frame.sink_parquet(OUT / f"{split}.parquet", compression="zstd")


if __name__ == "__main__":
    prepare()
