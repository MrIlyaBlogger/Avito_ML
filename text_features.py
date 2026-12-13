import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

BASIC = (
    "qlen qwords tlen twords title_digits title_caps title_punct exact_match "
    "starts contains ratio token_ratio overlap coverage precision digit_match "
    "prefix_coverage first_match title_freq token_freq token_min rare_frac"
).split()

EXTRA = (
    "has_number number_recall num_extra common_prefix weighted_overlap "
    "shared_len longest_prefix consonance title_order word_recall "
    "excess_words word_match title_price_delta"
).split()


@lru_cache(maxsize=60_000)
def normalize(text):
    text = (text or "").lower().replace("ё", "е")
    return " ".join(re.findall(r"[a-zа-я0-9]+", text))


def best_similarity(word, title_words):
    match = process.extractOne(word, title_words, scorer=fuzz.ratio)
    return match[1] if match else 0


def search_features(block):
    query = normalize(block["query"][0])
    query_words = set(query.split())
    query_size = max(len(query_words), 1)
    first_word = query.partition(" ")[0]
    numbers = {word for word in query_words if word.isdigit()}

    originals = block["title"].to_list()
    titles = [normalize(title) for title in originals]
    tokens = [set(title.split()) for title in titles]
    frequency = Counter(word for words in tokens for word in words)
    size = len(block)

    # Слова запроса, встречающиеся в каждом заголовке, хуже различают объявления.
    weights = {word: 1 + np.log((size + 1) / (frequency[word] + 1)) for word in query_words}
    total_weight = sum(weights.values()) or 1

    prices = block["price"].log1p().to_numpy()
    by_title = defaultdict(list)
    for title, price in zip(titles, prices):
        by_title[title].append(price)
    medians = {t: np.median(p) for t, p in by_title.items() if len(p) > 1}

    for original, title, words, price in zip(originals, titles, tokens, prices):
        original = original or ""
        shared = query_words & words
        counts = [frequency[word] for word in words]
        prefixes = {word[:4] for word in words}
        title_numbers = {word for word in words if word.isdigit()}
        word_count = max(len(words), 1)
        prefix_length = len(first_word) if title.startswith(first_word) else 0

        # Точное совпадение даёт 1, для остальных слов берём лучшее сходство в заголовке.
        matches = [best_similarity(word, words) for word in query_words - words]
        word_recall = (len(shared) + sum(matches) / 100) / query_size

        yield (
            len(query), len(query_words), len(title), len(words),
            sum(map(str.isdigit, original)), sum(map(str.isupper, original)),
            len(original) - len(title), query == title, title.startswith(query), query in title,
            fuzz.ratio(query, title), fuzz.token_sort_ratio(query, title),
            len(shared), len(shared) / query_size, len(shared) / word_count,
            len(numbers & words) / max(len(numbers), 1),
            sum(word[:4] in prefixes for word in query_words) / query_size,
            first_word == title.partition(" ")[0], len(by_title[title]),
            sum(counts) / word_count / size, min(counts, default=0) / size,
            counts.count(1) / word_count,
            bool(numbers), len(numbers & title_numbers), len(title_numbers - numbers),
            title.startswith(first_word), sum(weights[word] for word in shared) / total_weight,
            sum(map(len, shared)), len(query) if title.startswith(query) else prefix_length,
            fuzz.ratio(title.replace(" ", ""), query.replace(" ", "")),
            title.find(query) if query else -1, word_recall, len(words - query_words),
            min(matches, default=100), price - medians.get(title, price),
        )


def text_features(frame):
    columns = BASIC + EXTRA
    values = np.empty((len(frame), len(columns)), dtype=np.float32)
    offset = 0
    for size in frame["search_id"].rle().struct.field("len"):
        block = frame.slice(offset, size)
        for row, features in enumerate(search_features(block), start=offset):
            values[row] = features
        offset += size
    return pl.DataFrame(values, schema=columns, orient="row")
