# Local LLM Design and Tuning: Examples

[日本語ガイド（全26章の初稿）](../ja/README.md) · [Shared example code](../../examples/ticket-triage/)

The Japanese preview is available first. This is an English entry point, not an announcement of an English edition.

- The main branch includes synthetic, CPU-only mini-labs for all 26 chapters: `python3 exercises/lab.py 2` from the repository root. They do not represent measured model performance.
- **Chapter 1:** Generate one sentence with a pinned Qwen3-1.7B Ollama artifact and inspect input and output token counts.
- **Chapter 8:** Train a LoRA adapter with MLX on Apple Silicon and compare the same 16 synthetic Japanese support tickets before and after training. MLX uses separately pinned BF16 weights, not the Ollama artifact.

Chapters 1 and 8 have pinned model labs in the unchanged [ja-preview-1](https://github.com/cybergarage/llm-tuning-starter/tree/ja-preview-1) snapshot. The new Japanese chapter guides describe future model experiments separately; these advanced training experiments are not yet validated. The same code is shared by both languages. The preview fixtures are intentionally Japanese; an English evaluation dataset is not included yet.
