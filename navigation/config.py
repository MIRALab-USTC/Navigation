from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EmbeddingConfig:
    model_name: str = "models/embedding/e5_mistral_7b_instruct"
    max_length: int = 50
    device: int = 0
    dtype: str = "float16"


@dataclass
class LLMConfig:
    model: str = "deepseek-reasoner"
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 1.3
    max_tokens: int = 4096
    timeout: float = 180.0
    max_retries: int = 2
    turn2_max_input_chars: int = 24000
    turn1_max_response_chars: int = 20000
    turn2_max_response_chars: int = 6000


@dataclass
class NavigationConfig:
    dataset: str = "strategyqa"
    data_path: Path = Path("data/strategyqa/strategyqa_uni.jsonl")
    database_path: Path = Path("navigation_db/strategyqa/runs/default/templates.json")
    threshold: float = 0.5
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)


def _construct(cls, values: dict[str, Any]):
    names = cls.__dataclass_fields__
    return cls(**{key: value for key, value in values.items() if key in names})


def _apply_llm_environment(config: NavigationConfig) -> None:
    api_url = os.environ.get("LLM_API_URL") or os.environ.get("LLM_BASE_URL")
    if api_url:
        config.llm.base_url = api_url
    if os.environ.get("LLM_MODEL"):
        config.llm.model = os.environ["LLM_MODEL"]


def load_config(path: str | os.PathLike[str] | None) -> NavigationConfig:
    from .env import load_dotenv
    load_dotenv(Path.cwd() / ".env")
    if path is None:
        config = NavigationConfig()
        _apply_llm_environment(config)
        validate_config(config)
        return config
    import yaml
    config_path = Path(path).expanduser().resolve()
    load_dotenv(config_path.parent.parent / ".env")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    base = config_path.parent.parent
    embedding = _construct(EmbeddingConfig, raw.get("embedding", {}))
    if embedding.model_name.startswith(("models/", "models\\", "./", "../")):
        embedding.model_name = str((base / embedding.model_name).resolve())
    data_path = Path(raw.get("data_path", "data/strategyqa/strategyqa_uni.jsonl"))
    database_path = Path(raw.get("database_path", "navigation_db/strategyqa/runs/default/templates.json"))
    if not data_path.is_absolute():
        data_path = base / data_path
    if not database_path.is_absolute():
        database_path = base / database_path
    config = NavigationConfig(
        dataset=raw.get("dataset", "strategyqa"), data_path=data_path,
        database_path=database_path, threshold=float(raw.get("threshold", 0.5)),
        embedding=embedding, llm=_construct(LLMConfig, raw.get("llm", {})))
    _apply_llm_environment(config)
    validate_config(config)
    return config


def validate_config(config: NavigationConfig) -> None:
    if not 0.0 <= config.threshold <= 1.0:
        raise ValueError("threshold must use cosine scale [0, 1]")
    if config.dataset != "strategyqa":
        raise ValueError("This workflow supports strategyqa")
    if config.llm.max_retries < 0:
        raise ValueError("llm.max_retries must be non-negative")
