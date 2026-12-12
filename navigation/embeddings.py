from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from .config import EmbeddingConfig


class EmbeddingModel:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.device = torch.device(f"cuda:{config.device}" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
        dtype = torch.float16 if config.dtype == "float16" and self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(config.model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()
        if dtype == torch.float16:
            self.model.half()

    @torch.no_grad()
    def compute_similarity(self, text1: str, text2: str) -> float:
        batch = self.tokenizer([text1, text2], max_length=self.config.max_length,
            padding="longest", truncation=True, return_tensors="pt")
        batch = {key: value.to(self.device) for key, value in batch.items()}
        hidden = self.model(**batch).last_hidden_state
        lengths = batch["attention_mask"].sum(dim=1) - 1
        vectors = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        vectors = F.normalize(vectors, p=2, dim=1)
        return float((vectors[0:1] @ vectors[1:].T).cpu().numpy().flatten()[0])

    def close(self):
        del self.model
        del self.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
