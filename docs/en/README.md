# Local LLM Design and Tuning: Examples

[日本語ガイド](../ja/README.md) · [Shared example code](../../examples/ticket-triage/)

The Japanese preview is available first. This is an English entry point, not an announcement of an English edition.

- **Chapter 1:** Generate one sentence with a pinned Qwen3-1.7B Ollama artifact and inspect input and output token counts.
- **Chapter 8:** Train a LoRA adapter with MLX on Apple Silicon and compare the same 16 synthetic Japanese support tickets before and after training. MLX uses separately pinned BF16 weights, not the Ollama artifact.

The same code and model pins serve both language guides. The preview fixtures are intentionally Japanese; an English evaluation dataset is not included yet.
