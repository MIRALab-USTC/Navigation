from __future__ import annotations


class VLLMRunner:
    def __init__(self, args, tokenizer):
        from vllm import LLM, SamplingParams
        kwargs = dict(model=args.model_name_or_path,
            tokenizer=args.tokenizer_name_or_path or args.model_name_or_path,
            swap_space=16, max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size)
        if "Qwen" in args.model_name_or_path:
            kwargs["gpu_memory_utilization"] = args.gpu_memory_utilization or 0.95
        else:
            kwargs.update(gpu_memory_utilization=args.gpu_memory_utilization or 0.6,
                          max_num_seqs=args.max_num_seqs)
        self.model = LLM(**kwargs)
        self.sampling = SamplingParams(n=1, temperature=0.3, max_tokens=args.max_tokens)
        import inspect
        sampling_parameters = inspect.signature(SamplingParams).parameters
        choice_kwargs = {}
        if "guided_decoding" in sampling_parameters:
            from vllm.sampling_params import GuidedDecodingParams
            choice_kwargs["guided_decoding"] = GuidedDecodingParams(choice=["true", "false"])
        elif "guided_choice" in sampling_parameters:
            choice_kwargs["guided_choice"] = ["true", "false"]
        else:
            raise RuntimeError("The installed vLLM does not support boolean-constrained generation")
        self.choice_sampling = SamplingParams(n=1, temperature=0.0, max_tokens=8,
                                               **choice_kwargs)

    def generate(self, prompts, choice_only=False, show_progress=True):
        sampling = self.choice_sampling if choice_only else self.sampling
        outputs = self.model.generate(prompts=prompts, sampling_params=sampling,
                                      use_tqdm=show_progress)
        return [[attempt.text for attempt in output.outputs] for output in outputs]

    def close(self):
        import gc
        self.model = None
        gc.collect()
        import torch
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
