import numpy as np

from long_memory.model import auc, context_features, fit_logistic, predict_scores
from long_memory.data import topic_embeddings


def test_auc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5


def test_context_features_match_rate():
    emb = topic_embeddings(np.random.default_rng(5))
    context = np.array([3, 3, 4, 3])
    feats = context_features([context], 3, emb)
    assert feats[0] == np.log1p(3)   # log1p(match count)
    assert feats[1] == 0.75          # match rate
    assert -1.0 <= feats[2] <= 1.0   # centroid similarity


def test_augmented_features_concatenate_blocks():
    emb = topic_embeddings(np.random.default_rng(5))
    feats = context_features([np.array([3, 3]), np.array([4, 4, 4])], 3, emb)
    assert len(feats) == 6
    assert feats[3] == 0.0  # second block has no matches


def test_logistic_learns_positive_match_weight():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=400) > 0)
    y = y.astype(int)
    model = fit_logistic(X, y)
    w = model[0]
    assert w[0] > 0 and w[1] > 0
    assert auc(predict_scores(model, X), y) > 0.85


def test_empty_context_features():
    emb = topic_embeddings(np.random.default_rng(7))
    feats = context_features([np.array([], dtype=int)], 1, emb)
    assert np.all(feats == 0)
