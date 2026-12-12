# Local models

Example directory layout (other local models may be used by updating the corresponding paths and settings):

```text
models/
├── slm/
│   └── Llama-3.2-3B-Instruct/
└── embedding/
    └── e5_mistral-7b-instruct/
```

`MODEL_ROOT` in `navigation.sh` may point to another model root. Model weights are not included in the repository.

The template-generation LLM is accessed through the OpenAI-compatible API configured in the project-root `.env`; it is not stored in this directory.