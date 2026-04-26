from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

from mip.core.math import cosine


@dataclass(frozen=True)
class FeatureConceptMapping:
    feature: str
    concept: str
    confidence: float
    support: int


class ConceptDetector:
    def __init__(self) -> None:
        self.centroids: dict[str, tuple[float, ...]] = {}
        self.support: dict[str, int] = {}

    def fit(self, activations: Sequence[Sequence[float]], labels: Sequence[str]) -> "ConceptDetector":
        buckets: dict[str, list[Sequence[float]]] = defaultdict(list)
        for activation, label in zip(activations, labels):
            buckets[label].append(activation)
        for label, rows in buckets.items():
            self.centroids[label] = tuple(sum(row[i] for row in rows) / len(rows) for i in range(len(rows[0])))
            self.support[label] = len(rows)
        return self

    def predict(self, activation: Sequence[float]) -> tuple[str, float]:
        concept, score = max(((label, cosine(activation, centroid)) for label, centroid in self.centroids.items()), key=lambda item: item[1])
        return concept, max(0.0, min(1.0, (score + 1.0) / 2.0))


class SemanticGrounder:
    def ground_features(self, feature_vectors: Mapping[str, Sequence[float]], detector: ConceptDetector) -> list[FeatureConceptMapping]:
        out = []
        for feature, vector in feature_vectors.items():
            concept, confidence = detector.predict(vector)
            out.append(FeatureConceptMapping(feature, concept, confidence, detector.support.get(concept, 0)))
        return sorted(out, key=lambda x: x.confidence, reverse=True)
