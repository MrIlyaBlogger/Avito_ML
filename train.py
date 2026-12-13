import gc
import json
import sys
import time

from data import OUT
import polars as pl
from metric import NDCG
import numpy as np
import lightgbm as lgb

COMMON = dict(
    num_threads=8,
    verbosity=-1,
    learning_rate=0.055,
    num_leaves=23,
    min_data_in_leaf=280,
    max_bin=95,
    feature_fraction=0.85,
    lambda_l2=3,
    force_col_wise=True,
    seed=2027,
    metric="None",
)
CONFIGS = {
    "rank": dict(objective="lambdarank", label_gain=[0, 1, 2, 3], lambdarank_truncation_level=13),
    "click": dict(objective="binary", num_leaves=31),
    "xendcg": dict(objective="rank_xendcg", num_leaves=23),
    "utility": dict(objective="binary", num_leaves=15, min_data_in_leaf=440),
}


def load_days(days, prefix="day"):
    return pl.concat([pl.read_parquet(OUT / f"{prefix}{d}.parquet") for d in days])


def groups(df):
    return df["search_id"].rle().struct.field("len").to_numpy().astype(np.int32)


def features(df):
    return [c for c in df.columns if c not in {"search_id", "item_id", "target", "day", "location_id"}]


def dataset(df, name, cols):
    sizes = groups(df)
    y = df["target"].to_numpy()
    weights = None
    if name in ("click", "utility"):
        if name == "utility":
            ideal = NDCG(y, sizes).ideal
            weights = np.maximum(1, y) / np.repeat(ideal, sizes)
        y = (y > 0).astype(np.int32)
    elif name == "xendcg":
        # Для RankXENDCG приводим веса 0, 1, 3 к меткам 0, 1, 2.
        y = np.minimum(y, 2)
    return lgb.Dataset(df.select(cols).to_numpy(), label=y, group=sizes, weight=weights, feature_name=cols)


def fit(train, name, rounds, valid=None):
    cols = features(train)
    params = COMMON | CONFIGS[name]
    ds = dataset(train, name, cols)
    kwargs = {}
    if valid is not None:
        score = NDCG(valid["target"], groups(valid))

        def evaluate(pred, _dataset):
            return "ndcg10", score(pred), True
        kwargs.update(valid_sets=[dataset(valid, name, cols).set_reference(ds)], feval=evaluate,
                      callbacks=[lgb.early_stopping(45, verbose=False), lgb.log_evaluation(40)])
    return lgb.train(params, ds, num_boost_round=rounds, **kwargs)


def predict(model, frame):
    return model.predict(frame.select(model.feature_name()).to_numpy(), num_threads=8, raw_score=True)


def tune(prefix="day"):
    train, valid = load_days(range(3), prefix), load_days([3], prefix)
    metric = NDCG(valid['target'], groups(valid))
    print("day 3 baseline", metric(valid["pctr"]), "ties", metric(np.zeros(len(valid))))
    results = {}
    for name in CONFIGS:
        start = time.monotonic()
        model = fit(train, name, 300, valid)
        scores = predict(model, valid)
        np.save(OUT / f"{prefix}_{name}.npy", scores)
        sizes = groups(valid)
        means = np.add.reduceat(scores, sizes.cumsum() - sizes) / sizes
        scale = np.std(scores - np.repeat(means, sizes))
        results[name] = dict(rounds=model.best_iteration, ndcg=metric(scores), scale=float(scale))
        print(name, results[name], round(time.monotonic() - start, 1), "seconds")
        del model
        gc.collect()
    (OUT / f"{prefix}_tuning.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    tune(sys.argv[1] if len(sys.argv) > 1 else "day")
