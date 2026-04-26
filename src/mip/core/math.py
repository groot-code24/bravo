from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

EPS = 1e-12


def flatten(values: Iterable[float | Sequence[float]]) -> list[float]:
    out: list[float] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            out.extend(flatten(value))
        else:
            out.append(float(value))
    return out


def mean(values: Sequence[float]) -> float:
    return sum(values) / max(len(values), 1)


def mse(a: Sequence[float] | Sequence[Sequence[float]], b: Sequence[float] | Sequence[Sequence[float]]) -> float:
    av, bv = flatten(a), flatten(b)
    if len(av) != len(bv):
        raise ValueError("MSE requires equal-length vectors")
    return mean([(x - y) ** 2 for x, y in zip(av, bv)])


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    shifted = [x - max(logits) for x in logits]
    exps = [math.exp(x) for x in shifted]
    total = sum(exps) + EPS
    return [x / total for x in exps]


def entropy(labels: Sequence[object]) -> float:
    total = len(labels)
    counts = Counter(labels)
    return -sum((count / total) * math.log2(count / total) for count in counts.values()) if total else 0.0


def mutual_information(x: Sequence[object], y: Sequence[object]) -> float:
    if len(x) != len(y):
        raise ValueError("Mutual information requires equal length sequences")
    return entropy(x) + entropy(y) - entropy(list(zip(x, y)))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("dot requires equal-length vectors")
    return sum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return dot(a, b) / ((norm(a) * norm(b)) + EPS)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
