from data import KEYS, OUT
import polars as pl
from polars import col

from text_features import BASIC, EXTRA, text_features

SEARCH = "search_id"
EXPOSURES = {
    "exposures": ["item_id"],
    "query_exposures": ["item_id", "query"],
    "title_exposures": ["title"],
    "title_query_exposures": ["title", "query"],
    "query_exposure_total": ["query"],
}


def relative_features():
    for name in ("pctr", "logprice", "logage", "user_diff", "ratio", "coverage", "tlen", "token_freq"):
        value = col(name)
        descending = name in ("pctr", "ratio", "coverage", "token_freq")
        rank = value.rank("average", descending=descending).over(SEARCH)
        yield (rank / col("n")).alias(name + "_pct")
        if name in ("pctr", "logprice", "logage", "ratio"):
            delta = value - value.median().over(SEARCH)
            yield delta.alias(name + "_delta")
            yield (delta / (value.std().over(SEARCH) + 1e-6)).alias(name + "_z")


def basic_features(frame):
    price = col("price")
    age = col("item_age_days")
    pctr = col("pctr")
    views = col("user_item_views_7d")
    distance = col("price_vs_user_logcat_median_7d").abs()

    frame = frame.with_columns(
        n=pl.len().over(SEARCH),
        logprice=price.log1p(),
        logage=age.log1p(),
        price_count=pl.len().over(SEARCH, "price"),
        price_round100=price % 100 == 0,
        price_round1000=price % 1000 == 0,
        price_end=price % 10,
        user_diff=distance,
        seen_count=(views > 0).sum().over(SEARCH),
        seen_share=views / (col("user_views_7d") + 1),
        age_frac=age % 1,
        age_hours=(age * 24) % 24,
    )
    frame = frame.with_columns(
        *relative_features(),
        p_rank=pctr.rank("average", descending=True).over(SEARCH),
        p_gap=pctr.max().over(SEARCH) - pctr,
        p_max=pctr.max().over(SEARCH),
        p_std=pctr.std().over(SEARCH),
        p_mean=pctr.mean().over(SEARCH),
        price_med=col("logprice").median().over(SEARCH),
        price_std=col("logprice").std().over(SEARCH),
        age_min=age.min().over(SEARCH),
        age_med=age.median().over(SEARCH),
        similarity_gap=col("ratio").max().over(SEARCH) - col("ratio"),
        price_title_delta=col("logprice") - col("logprice").median().over(SEARCH, "tlen", "ratio"),
    )
    return frame.with_columns(
        price_distance=col("logprice_delta").abs(),
        user_price_gain=distance.median().over(SEARCH) - distance,
        price_rank_distance=(col("logprice_pct") - 0.5).abs(),
        age_distance=col("logage_delta").abs(),
        ctr_ratio=pctr / (col("p_max") + 1e-6),
    )


def extended_features(frame):
    def rank(name):
        return col(name).rank("average").over(SEARCH) / col("n")

    return frame.with_columns(
        query_share=col("query_exposures") / col("exposures"),
        title_query_share=col("title_query_exposures") / col("title_exposures"),
        repeat_rank=rank("exposures"),
        repeat_max=col("exposures").max().over(SEARCH),
        title_rank=rank("title_exposures"),
        lexical_rank=rank("word_recall"),
        lexical_delta=col("word_recall") - col("word_recall").mean().over(SEARCH),
        title_query_rank=rank("title_query_exposures"),
    )


def build_day(frame):
    # Частоты считаем по всем показам дня до фильтрации по целевой переменной.
    frame = frame.with_columns(
        pl.len().over(keys).alias(name) for name, keys in EXPOSURES.items()
    )
    if "target" in frame.columns:
        frame = frame.filter(col("target").max().over(SEARCH) > 0)
    frame = frame.sort(KEYS)
    text = text_features(frame)
    numeric = frame.drop("query", "title", *EXPOSURES)
    floats = pl.exclude(*KEYS, "day", "target").cast(pl.Float32)
    base = basic_features(numeric.hstack(text.select(BASIC))).with_columns(floats)

    # В расширенной версии сравниваем цены объявлений с одинаковым заголовком.
    extra = base.drop("price_title_delta").hstack(frame.select(list(EXPOSURES))).hstack(text.select(EXTRA))
    return base, extended_features(extra).with_columns(floats)


def generate(split):
    source = pl.scan_parquet(OUT / f"{split}.parquet")
    days = source.select("day").unique().sort("day").collect()["day"]
    for day in days:
        base, extended = build_day(source.filter(col("day") == day).collect())
        base.write_parquet(OUT / f"day{day}.parquet")
        extended.write_parquet(OUT / f"extended{day}.parquet")
        print(f"{split} day {day}: {len(base):,} rows", flush=True)


if __name__ == "__main__":
    for split in ("train", "test"):
        generate(split)
