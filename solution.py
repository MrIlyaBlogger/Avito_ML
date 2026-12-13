import argparse
import json
from typing import NamedTuple

from data import KEYS, OUT, prepare
import numpy as np
import polars as pl

from features import generate
from metric import NDCG
from pack import pack
from train import fit, groups, load_days, predict


class Model(NamedTuple):
    prefix: str
    name: str
    rounds: int
    scale: float


# Число деревьев и разброс прогнозов внутри выдач рассчитаны на дне 3 в train.py.
MODELS = [
    Model("day", "xendcg", 197, 0.051532349969500305),
    Model("extended", "click", 153, 0.44598932633231925),
    Model("extended", "rank", 134, 0.26547906032146434),
]


def train_and_predict(config, final):
    train_days = range(5) if final else range(4)
    eval_days = range(8, 13) if final else [4]
    split = "test" if final else "holdout"
    columns = KEYS if final else KEYS + ["target", "pctr"]

    print(f"Training {config.name} on days 0-{train_days[-1]}", flush=True)
    model = fit(load_days(train_days, config.prefix), config.name, config.rounds)
    model.save_model(OUT / f"{split}_{config.name}.txt")

    predictions = []
    for day in eval_days:
        frame = load_days([day], config.prefix)
        scores = pl.Series(config.name, predict(model, frame))
        predictions.append(frame.select(columns).with_columns(scores))
    return pl.concat(predictions)


def ensemble(final):
    result = None
    for config in MODELS:
        prediction = train_and_predict(config, final)
        if result is None:
            result = prediction
        elif result.select(KEYS).equals(prediction.select(KEYS)):
            result = result.with_columns(prediction[config.name])
        else:
            raise ValueError(f"Different candidate order for {config.name}")

    scaled = [result[model.name].to_numpy() / model.scale for model in MODELS]
    scores = np.mean(scaled, axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    return result.with_columns(score=pl.Series(scores))


def validate():
    frame = ensemble(final=False)
    metric = NDCG(frame["target"], groups(frame))
    stats = {name: metric(frame[name]) for name in ["pctr", *[m.name for m in MODELS]]}
    stats["blend"] = metric(frame["score"])
    gain = metric.per_search(frame["score"]) - metric.per_search(frame["pctr"])
    stats["queries"] = len(gain)
    stats["delta"] = float(gain.mean())

    # Ресемплируем выдачи целиком, сравнивая обе модели на одних и тех же примерах.
    rng = np.random.default_rng(2027)
    means = [rng.choice(gain, size=(100, len(gain))).mean(axis=1) for _ in range(50)]
    stats["delta_ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
    report = json.dumps(stats, indent=2)
    print(report)
    (OUT / "holdout.json").write_text(report, encoding="utf-8")
    frame.write_parquet(OUT / "holdout.parquet")


def submit_files():
    frame = ensemble(final=True)
    frame.select(*KEYS, "score").sort(KEYS).write_csv(OUT / "submission.csv")
    pack()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=["all", "validate", "final"], default="all")
    stage = parser.parse_args().stage
    if stage == "all":
        prepare()
        generate("train")
        generate("test")
    if stage in ("all", "validate"):
        validate()
    if stage in ("all", "final"):
        submit_files()
