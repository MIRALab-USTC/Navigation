from __future__ import annotations

from .embeddings import EmbeddingModel
from .repository import TemplateRepository
from .schemas import MatchResult, NavigationExample


class TemplateRetriever:
    def __init__(self, repository: TemplateRepository, embedding: EmbeddingModel,
                 threshold: float):
        self.repository = repository
        self.embedding = embedding
        self.threshold = threshold

    def match(self, example: NavigationExample) -> MatchResult:
        if not self.repository.templates:
            return MatchResult(False, 0.0, self.threshold)
        scores = [self.embedding.compute_similarity(
            example.question, str(item.task_scenario.get("question", "")))
            for item in self.repository.templates]
        best_index = max(range(len(scores)), key=scores.__getitem__)
        best_score = scores[best_index]
        return MatchResult(best_score >= self.threshold, best_score, self.threshold,
                           self.repository.templates[best_index])
