# StrategyQA data

The workflow reads `strategyqa_uni.jsonl`, a JSON Lines file derived from [voidful/StrategyQA on Hugging Face](https://huggingface.co/datasets/voidful/StrategyQA).

Each non-empty line contains:

- `id`: optional example identifier; the zero-based line index is used when omitted.
- `context`: supporting context for the question.
- `question`: the question used for template retrieval and SLM answering.
- `answer`: the boolean reference answer, `true` or `false`.
- `choices`: optional and normally empty for StrategyQA.

The supplied StrategyQA MIT license is preserved in [LICENSE](LICENSE). The original copyright notice and permission notice must remain with redistributed copies or substantial portions of the data. Any third-party text included in the data remains subject to its original terms.
