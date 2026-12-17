import numpy as np

from long_memory.data import (click_probability, generate_dataset,
                              generate_user, topic_embeddings)


def test_history_length_and_topics():
    rng = np.random.default_rng(0)
    user = generate_user(rng, 500)
    assert len(user.history) == 500
    assert user.history.min() >= 0 and user.history.max() < 16
    assert user.seasonal not in user.long_term


def test_seasonal_interest_has_long_gaps():
    rng = np.random.default_rng(1)
    user = generate_user(rng, 2000)
    positions = np.where(user.history == user.seasonal)[0]
    assert len(positions) > 20  # bursts exist
    gaps = np.diff(positions)
    assert gaps.max() > 100  # and long gaps separate them


def test_seasonal_click_probability_stays_high():
    rng = np.random.default_rng(2)
    emb = topic_embeddings(rng)
    user = generate_user(rng, 1000)
    p_seasonal = click_probability(user, user.seasonal, emb)
    others = [t for t in range(16) if t not in user.long_term
              and t != user.seasonal and t != user.drift_at_end]
    p_other = click_probability(user, others[0], emb)
    assert p_seasonal > 0.7
    assert p_other < 0.3


def test_dataset_reproducible():
    emb1, users1, reqs1 = generate_dataset(123, 5, 300)
    emb2, users2, reqs2 = generate_dataset(123, 5, 300)
    assert np.array_equal(emb1, emb2)
    assert np.array_equal(users1[0].history, users2[0].history)
    assert [r.label for r in reqs1] == [r.label for r in reqs2]
    assert all(r.label in (0, 1) for r in reqs1)
