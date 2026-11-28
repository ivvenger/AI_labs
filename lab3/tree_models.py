import numpy as np


class Tree:
    def __init__(self, task, max_depth=None, min_samples_leaf=1, max_features=None, seed=42):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y, classes=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.default_rng(self.seed)
        if self.task == "clf":
            self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
            values = np.eye(len(self.classes_))[np.searchsorted(self.classes_, y)]
        else:
            values = y.astype(float).reshape(-1, 1)

        def grow(rows, depth):
            local = values[rows]
            mean = local.mean(axis=0)
            if ((self.max_depth is not None and depth >= self.max_depth)
                    or len(rows) < 2 * self.min_samples_leaf or np.all(local == local[0])):
                return mean
            features = np.arange(X.shape[1])
            if self.max_features == "sqrt":
                count = max(1, int(np.sqrt(len(features))))
                features = rng.choice(features, count, replace=False)
            best_gain, split = 0.0, None
            for feature in features:
                order = rows[np.argsort(X[rows, feature], kind="stable")]
                ordered_x = X[order, feature]
                cuts = np.flatnonzero(ordered_x[:-1] < ordered_x[1:]) + 1
                cuts = cuts[(cuts >= self.min_samples_leaf) & (len(rows) - cuts >= self.min_samples_leaf)]
                if not cuts.size:
                    continue
                sums = values[order].cumsum(axis=0)
                left = sums[cuts - 1] / cuts[:, None]
                right = (sums[-1] - sums[cuts - 1]) / (len(rows) - cuts)[:, None]
                gains = cuts * (len(rows) - cuts) / len(rows) * np.sum((left - right) ** 2, axis=1)
                index = gains.argmax()
                if gains[index] > best_gain + 1e-12:
                    best_gain = gains[index]
                    cut = cuts[index]
                    threshold = (ordered_x[cut - 1] + ordered_x[cut]) / 2
                    split = feature, threshold, order[:cut], order[cut:]
            if split is None:
                return mean
            feature, threshold, left_rows, right_rows = split
            return feature, threshold, grow(left_rows, depth + 1), grow(right_rows, depth + 1)

        self.root_ = grow(np.arange(len(X)), 0)
        return self

    def leaf_values(self, X):
        leaves = []
        for row in np.asarray(X):
            node = self.root_
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            leaves.append(node)
        return np.asarray(leaves)

    def predict(self, X):
        values = self.leaf_values(X)
        if self.task == "clf":
            return self.classes_[values.argmax(axis=1)]
        return values[:, 0]
