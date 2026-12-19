import numpy as np

def gini(y):
    """Gini impurity: 0 means pure, 0.5 means a perfect 50/50 mix(2 classes)."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y) #fraction of each class
    return 1.0 - np.sum(p ** 2)

def entropy(y):
    """Entropy: 0 means pure, 1 means a perfect 50/50 mix (2 classes)."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return -np.sum(p * np.log2(p))

def impurity(y, criterion="gini"):
    """Pick which impurity measure to use."""
    return gini(y) if criterion == "gini" else entropy(y)
def information_gain(y_parent, y_left, y_right, criterion="gini"):
    """How much the impurity drops after splitting the parent into left and right."""
    n = len(y_parent)                # total patients before the split
    w_left = len(y_left) / n         # share of patients going left
    w_right = len(y_right) / n       # share of patients going right
    after_split = (w_left * impurity(y_left, criterion)
                   + w_right * impurity(y_right, criterion))
    return impurity(y_parent, criterion) - after_split

def best_split(X, y, criterion="gini"):
    """
    Try every feature and every possible threshold.
    Return (best_feature_index, best_threshold, best_gain).
    X is a 2D NumPy array, y is a 1D NumPy array.
    """
    best_feture, best_threshold, best_gain = None, None, 0.0
    n_fetures = X.shape[1]

    for feature in range(n_fetures):
        values = np.unique(X[:, feature])
        if len(values) < 2:
            continue

        thresholds = (values[:-1]+ values[1:])/2

        for t in thresholds:
            left_mask = X[:, feature] <= t
            y_left, y_right = y[left_mask], y[~left_mask]
            gain = information_gain(y, y_left, y_right, criterion)
            if gain > best_gain:
                best_feature, best_threshold, best_gain = feature, t, gain

    return best_feature, best_threshold, best_gain


# ---------------------------------------------------------------
# Part 2: building the full tree (fit / predict)
# ---------------------------------------------------------------

class Node:
    """One box in the tree. Either a question (internal) or an answer (leaf)."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature        # which column to ask about
        self.threshold = threshold    # the cut value
        self.left = left              # subtree for "<= threshold"
        self.right = right            # subtree for "> threshold"
        self.value = value            # predicted class (only for leaves)

    def is_leaf(self):
        return self.value is not None


class DecisionTreeScratch:
    def __init__(self, max_depth=5, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth                  # stop going deeper than this
        self.min_samples_split = min_samples_split  # don't split tiny groups
        self.criterion = criterion                  # "gini" or "entropy"
        self.root = None

    def fit(self, X, y):
        """Learn the tree from training data."""
        self.root = self._grow(np.array(X), np.array(y), depth=0)
        return self

    def _majority(self, y):
        """The most common class in a group."""
        return int(np.bincount(y).argmax())

    def _grow(self, X, y, depth):
        # Stopping rules: pure group, too deep, or too few patients
        if (len(np.unique(y)) == 1
                or depth >= self.max_depth
                or len(y) < self.min_samples_split):
            return Node(value=self._majority(y))

        feature, threshold, gain = best_split(X, y, self.criterion)

        # No useful split exists -> make a leaf
        if feature is None:
            return Node(value=self._majority(y))

        # Split the data and grow each side (recursion)
        mask = X[:, feature] <= threshold
        left = self._grow(X[mask], y[mask], depth + 1)
        right = self._grow(X[~mask], y[~mask], depth + 1)
        return Node(feature, threshold, left, right)

    def _predict_one(self, x, node):
        """Walk down the tree for one patient until we reach a leaf."""
        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        """Predict the class for every row in X."""
        X = np.array(X)
        return np.array([self._predict_one(x, self.root) for x in X])

    def print_tree(self, feature_names, node=None, indent=""):
        """Print the tree as readable text (great for the report)."""
        if node is None:
            node = self.root
        if node.is_leaf():
            print(f"{indent}-> predict {node.value}")
            return
        print(f"{indent}if {feature_names[node.feature]} <= {node.threshold:.2f}:")
        self.print_tree(feature_names, node.left, indent + "    ")
        print(f"{indent}else:")
        self.print_tree(feature_names, node.right, indent + "    ")


def accuracy(y_true, y_pred):
    """Fraction of correct predictions."""
    return float(np.mean(np.array(y_true) == np.array(y_pred)))