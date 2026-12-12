from __future__ import annotations

import json
from pathlib import Path
from .generator import NavigationGenerator
from .metrics import NavigationMetrics
from .repository import TemplateRepository


class NavigationPipeline:
    def __init__(self, config, output_dir: str | Path, progress_callback=None):
        self.config = config
        self.output_dir = Path(output_dir)
        self.repository = TemplateRepository(config.database_path)
        self.metrics = NavigationMetrics()
        self.progress_callback = progress_callback
        self.events = []
        from .embeddings import EmbeddingModel
        from .retrieval import TemplateRetriever
        self.embedding = EmbeddingModel(config.embedding)
        self.retriever = TemplateRetriever(self.repository, self.embedding, config.threshold)
        self.generator = NavigationGenerator(config.llm, self.metrics,
                                             progress_callback=progress_callback)

    def _notify(self, message):
        callback = getattr(self, "progress_callback", None)
        if callback:
            callback(message)

    def prepare(self, example):
        event = {"example_id": example.example_id, "answer": example.answer}
        match = self.retriever.match(example)
        event.update(best_score=match.score, threshold=match.threshold,
                     best_template_id=match.template.template_id if match.template else None)
        if match.matched:
            event.update(status="retrieved", template_id=match.template.template_id,
                         guidance=match.template.task_guidance)
        else:
            try:
                template = self.generator.generate(example, self.repository.next_id())
                self.repository.add(template)
                event.update(status="updated", template_id=template.template_id)
            except Exception as error:
                event.update(status="update_failed", reason=str(error))
                self._notify(f"Template update failed; example={example.example_id}; {error}")
        self.metrics.record(event["status"])
        self.events.append(event)
        return event

    def close(self):
        if self.embedding is not None:
            self.embedding.close()
            self.embedding = None
            self.retriever = None

    def save(self, quality_metrics=None):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
            for event in self.events:
                record = {key: value for key, value in event.items() if key != "guidance"}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.repository.snapshot(self.output_dir / "database_snapshot.json")
        return self.metrics.save(self.output_dir, {
            "quality": quality_metrics or {},
            "template_count": len(self.repository.templates),
            "excluded_from_accuracy": [event["example_id"] for event in self.events
                                       if event["status"] != "retrieved"]})
