import numpy as np


class NDCG:
    """Rows must be sorted by (search_id, item_id), both as strings."""

    def __init__(self, targets, sizes):
        self.y = np.asarray(targets)
        self.sizes = np.asarray(sizes, dtype=int)
        if self.sizes.sum() != len(self.y) or np.any(self.sizes < 1):
            raise ValueError("Invalid group sizes")
        width = self.sizes.max()
        pos = np.arange(width)
        self.idx = np.where(pos < self.sizes[:, None],
                            (self.sizes.cumsum()-self.sizes)[:, None]+pos, len(self.y))
        self.discount = 1 / np.log2(pos[:10]+2)
        self.padded = np.append(self.y, 0)
        self.ideal = self.dcg(self.y)
        self.active = self.ideal > 0
        if not self.active.any():
            raise ValueError("No searches with actions")

    def dcg(self, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self.y.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per row")
        matrix = np.append(-scores, np.inf)[self.idx]
        order = np.argsort(matrix, axis=1, kind="stable")[:, :10]
        rows = np.take_along_axis(self.idx, order, axis=1)
        return (self.padded[rows] * self.discount).sum(axis=1)

    def per_search(self, scores):
        return self.dcg(scores)[self.active] / self.ideal[self.active]

    def __call__(self, scores):
        return float(self.per_search(scores).mean())
