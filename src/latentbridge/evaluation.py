"""Synthetic retrieval with known paired identities; not a language task."""
import numpy as np
from .geometry import rows_unit


def recall_at_k(query, corpus, targets, k=1):
    query, corpus = rows_unit(query), rows_unit(corpus)
    targets = np.asarray(targets)
    if not 1 <= k <= len(corpus) or len(targets) != len(query):
        raise ValueError('Invalid targets or k')
    scores = query @ corpus.T
    order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    return float(np.mean(np.any(order == targets[:,None], axis=1)))
