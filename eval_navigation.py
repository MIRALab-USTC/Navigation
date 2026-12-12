from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml
from transformers import AutoTokenizer
from navigation.config import load_config, validate_config
from navigation.datasets import prepare_examples
from navigation.evaluation import evaluate_predictions, extract_strategyqa_answer
from navigation.pipeline import NavigationPipeline
from navigation.prompts import ANSWER_INSTRUCTION
from navigation.slm import VLLMRunner


def build_messages(example, guidance):
    user_content = guidance + "\nContext:" + example.context + "\nQuestion:" + example.question
    return [{"role": "system", "content": ANSWER_INSTRUCTION},
            {"role": "user", "content": user_content}]


def apply_chat_template(tokenizer, messages):
    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True)
    if tokenizer.bos_token and prompt.startswith(tokenizer.bos_token):
        prompt = prompt[len(tokenizer.bos_token):]
    return prompt


def build_repair_prompt(tokenizer, example, previous_answer):
    messages = [
        {"role": "system", "content": "Output exactly one lowercase word: true or false."},
        {"role": "user", "content": (
            f"Context:\n{example.context}\nQuestion:\n{example.question}\n"
            f"Previous invalid answer:\n{previous_answer}\n"
            "Based on the context, select the correct boolean answer. "
            "Output only true or false, with no brackets or explanation.")},
    ]
    return apply_chat_template(tokenizer, messages)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--tokenizer_name_or_path", default=None)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--max_tokens", type=int, default=10000)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_num_seqs", type=int, default=32)
    parser.add_argument("--gpu_memory_utilization", type=float, default=None)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--navigation_config", default=None)
    parser.add_argument("--database_path", required=True)
    parser.add_argument("--embedding_model_path", default=None)
    parser.add_argument("--embedding_device", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--max_guidance_tokens", type=int, default=6000)
    parser.add_argument("--slm_physical_gpus", default=None)
    parser.add_argument("--embedding_physical_gpu", type=int, default=None)
    return parser.parse_args()


def run_navigation(args, config, examples, output_dir, run_id):
    if Path(run_id).name != run_id:
        raise ValueError("run_id must be a single directory name")
    database_path = config.database_path.resolve()
    if database_path.parent.name != run_id:
        raise ValueError(
            f"The database parent folder must equal run_id={run_id!r}; "
            f"got {str(database_path.parent)!r}")
    if database_path.exists():
        raise ValueError(f"Each run requires a new database path: {database_path}")
    database_path.parent.mkdir(parents=True, exist_ok=False)

    order = [example.example_id for example in examples]
    order_digest = hashlib.sha256("\n".join(order).encode("utf-8")).hexdigest()
    (output_dir / "input_order.json").write_text(json.dumps(order, indent=2), encoding="utf-8")
    manifest = {
        "run_id": run_id, "status": "running", "workflow": "navigation",
        "input_order": "original dataset order",
        "example_count": len(examples), "input_order_sha256": order_digest,
        "dataset": config.dataset, "data_path": str(config.data_path.resolve()),
        "config_path": (str(Path(args.navigation_config).resolve())
                        if args.navigation_config else "built-in defaults"),
        "database_path": str(database_path), "results_path": str(output_dir.resolve()),
        "embedding_model": config.embedding.model_name,
        "embedding_logical_device": config.embedding.device,
        "slm_model": args.model_name_or_path,
        "slm_logical_devices": list(range(args.tensor_parallel_size)),
        "slm_tensor_parallel_size": args.tensor_parallel_size,
        "slm_physical_gpus": args.slm_physical_gpus,
        "embedding_physical_gpu": args.embedding_physical_gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "created_at": datetime.now().isoformat(),
    }
    manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)
    (output_dir / "run_manifest.json").write_text(manifest_json, encoding="utf-8")
    (database_path.parent / "db_manifest.json").write_text(manifest_json, encoding="utf-8")
    print(f"Run ID: {run_id}")
    print(f"Database: {database_path}")
    print(f"Results: {output_dir.resolve()}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")

    from tqdm.auto import tqdm

    class NavigationProgress(tqdm):
        def __init__(self, total):
            self.template_count = 0
            super().__init__(total=total, desc="Navigation",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| "
                           "{n_fmt}/{total_fmt} [templates={templates}]",
                dynamic_ncols=True)

        @property
        def format_dict(self):
            values = super().format_dict
            values["templates"] = self.template_count
            return values

        def set_templates(self, count):
            self.template_count = count
            self.refresh()

    progress = NavigationProgress(total=len(examples))

    def notify(message):
        progress.write(str(message))

    pipeline = None
    runner = None
    predictions = []

    def save_results():
        if pipeline is None:
            return None
        with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for prediction in predictions:
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        eligible_ids = [event["example_id"] for event in pipeline.events
                        if event["status"] == "retrieved"]
        quality = evaluate_predictions(predictions, eligible_ids)
        quality["format_repaired"] = sum(bool(item.get("format_repaired"))
                                         for item in predictions)
        return pipeline.save(quality)

    try:
        pipeline = NavigationPipeline(config, output_dir, progress_callback=notify)
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name_or_path or args.model_name_or_path)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        max_base_prompt_tokens = 0
        for example in examples:
            base_prompt = apply_chat_template(tokenizer, build_messages(example, ""))
            max_base_prompt_tokens = max(max_base_prompt_tokens,
                len(tokenizer.encode(base_prompt, add_special_tokens=False)))
        required_model_len = (max_base_prompt_tokens + args.max_guidance_tokens +
                              args.max_tokens + 256)
        if args.max_model_len is not None and args.max_model_len < required_model_len:
            raise ValueError(
                f"max_model_len={args.max_model_len} is too small; "
                f"required={required_model_len}")
        args.max_model_len = max(args.max_model_len or 0, required_model_len)
        print(f"Longest base prompt tokens: {max_base_prompt_tokens}")
        print(f"Using max_model_len: {args.max_model_len}")

        runner = VLLMRunner(args, tokenizer)
        for example in examples:
            event = pipeline.prepare(example)
            if event["status"] == "retrieved":
                prompt = apply_chat_template(tokenizer,
                    build_messages(example, event.get("guidance", "")))
                prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                if prompt_tokens + args.max_tokens + 256 > args.max_model_len:
                    raise ValueError(
                        f"Prompt for example {example.example_id} is too long: "
                        f"prompt={prompt_tokens}, output={args.max_tokens}, "
                        f"max_model_len={args.max_model_len}")
                output = runner.generate([prompt], show_progress=False)[0]
                prediction = {"example_id": example.example_id, "prompt": prompt,
                    "context": example.context, "question": example.question,
                    "answer": example.answer, "model_generation": output,
                    "navigation_status": event["status"],
                    "template_id": event.get("template_id"),
                    "best_score": event.get("best_score"), "format_repaired": False}
                if extract_strategyqa_answer(output[0] if output else "") is None:
                    repair_prompt = build_repair_prompt(tokenizer, example,
                                                        output[0] if output else "")
                    repaired = runner.generate([repair_prompt], choice_only=True,
                                               show_progress=False)[0]
                    prediction["initial_model_generation"] = output
                    prediction["model_generation"] = repaired
                    prediction["format_repaired"] = True
                predictions.append(prediction)
                if not (output_dir / "example_prompt.txt").exists():
                    (output_dir / "example_prompt.txt").write_text(prompt, encoding="utf-8")
            progress.update(1)
            progress.set_templates(len(pipeline.repository.templates))

        summary = save_results()
        if summary["quality"]["invalid_predictions"]:
            raise RuntimeError(
                f"{summary['quality']['invalid_predictions']} invalid predictions remain "
                "after constrained repair")
        manifest["status"] = "completed"
        manifest["completed_at"] = datetime.now().isoformat()
        manifest["final_template_count"] = len(pipeline.repository.templates)
        manifest["prediction_count"] = len(predictions)
        manifest["excluded_count"] = len(summary["excluded_from_accuracy"])
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)
        (output_dir / "run_manifest.json").write_text(manifest_json, encoding="utf-8")
        (database_path.parent / "db_manifest.json").write_text(manifest_json, encoding="utf-8")
        print(json.dumps({"accuracy": summary["quality"]["accuracy"],
                          "precision": summary["quality"]["precision"],
                          "recall": summary["quality"]["recall"],
                          "f1": summary["quality"]["f1"]}, indent=2))
        print(f"Results saved to {output_dir}")
    except Exception as error:
        save_results()
        manifest["status"] = "failed"
        manifest["failed_at"] = datetime.now().isoformat()
        manifest["error"] = str(error)
        if pipeline is not None:
            manifest["partial_template_count"] = len(pipeline.repository.templates)
            manifest["partial_prediction_count"] = len(predictions)
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)
        (output_dir / "run_manifest.json").write_text(manifest_json, encoding="utf-8")
        (database_path.parent / "db_manifest.json").write_text(manifest_json, encoding="utf-8")
        print(f"Run failed; partial artifacts retained: {output_dir}")
        raise
    finally:
        progress.close()
        if runner is not None:
            runner.close()
        if pipeline is not None:
            pipeline.close()


def main(args):
    config = load_config(args.navigation_config)
    config.dataset = "strategyqa"
    if args.data_path:
        config.data_path = Path(args.data_path)
    config.database_path = Path(args.database_path)
    if args.embedding_model_path:
        config.embedding.model_name = str(Path(args.embedding_model_path).resolve())
    config.embedding.device = args.embedding_device
    if args.threshold is not None:
        config.threshold = args.threshold
    validate_config(config)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.save_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    serializable = json.loads(json.dumps(asdict(config), default=str))
    (output_dir / "config.yaml").write_text(yaml.safe_dump(serializable, sort_keys=False),
                                            encoding="utf-8")
    examples = prepare_examples(config, args.max_examples)
    run_navigation(args, config, examples, output_dir, run_id)


if __name__ == "__main__":
    main(parse_args())
