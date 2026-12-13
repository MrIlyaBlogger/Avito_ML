import unittest

import polars as pl

from text_features import normalize, text_features


class TextFeatureTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  Колёса, R-17! "), "колеса r 17")
        self.assertEqual(normalize(None), "")

    def test_word_order_and_partial_match(self):
        frame = pl.DataFrame({
            "search_id": ["a", "a", "b"],
            "query": ["зимние шины", "зимние шины", "шины"],
            "title": ["шины зимние", None, "зимняя шина"],
            "price": [12000, 8000, 1000],
        })
        result = text_features(frame)
        self.assertAlmostEqual(result["ratio"][0], 54.54545, places=4)
        self.assertEqual(result["token_ratio"][0], 100)
        self.assertEqual(result["word_recall"][1], 0)
        self.assertEqual(result["word_recall"][2], 0.75)
