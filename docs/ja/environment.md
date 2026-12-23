# 実習環境と記録

[全章の実習ガイド](README.md)

## CPUミニ演習

Python 3.9以降（標準ライブラリのみ）。macOS・Linuxを対象に、リポジトリルートで `python3 exercises/lab.py 02` のように実行します。Windows用手順は用意していません。GPUもモデルも不要です。これらは原理を観察するための固定人工例であり、実機計測は行いません。

## 既存の実モデル教材（第1章・第8章）

第1・8章は刊行前に固定済みの [ja-preview-1](https://github.com/cybergarage/llm-tuning-starter/tree/ja-preview-1) を利用できます。

```sh
git clone --branch ja-preview-1 https://github.com/cybergarage/llm-tuning-starter.git llm-tuning-preview-1
cd llm-tuning-preview-1/examples/ticket-triage
```

- 第1章：Ollamaを起動し、`ollama pull qwen3:1.7b-q4_K_M` のあと `make ollama-smoke`。モデルのマニフェスト識別値を固定します。
- 第8章：Apple SiliconのMac、Python 3.14、重みを保存する空き容量を用意。依存取得とモデル取得にはネット接続を使います。 `make setup`, `make fetch`, `make practice`, `make compare-practice` を順に行います。第1章のOllamaモデルは学習対象ではありません。実行時にクラウド推論・APIキーは不要です。結果は `.work/practice-001/` に置かれます。

## 発展する本実験の候補（未検証）

| 対象 | 実装候補 | 確認事項 |
|---|---|---|
| 推論、配布 | Ollama | モデル・形式・テンプレートの互換 |
| Linuxの学習 | PyTorch / Transformers / PEFT | CUDA、dtype、同一重み・採点条件 |
| NF4 QLoRA | PEFT / bitsandbytes（Linux/NVIDIA） | 量子化構成と勾配対象、ピークメモリ |
| RL・蒸留 | TRL（Linux/NVIDIA） | 小型モデルで完走し、生成予算・採点器の境界を固定 |
| 推論効率 | llama.cpp | GGUF変換、対応アーキテクチャ、計測対象 |

第9章以降の本実験に必要な版・機材条件は完走確認後に決めます。未検証の実行コマンドを正式実習として案内しません。OS差の実測値を学習手法の差と取り違えないよう、方式比較は同一環境で行います。

## 実験ごとの記録

実測ファイルは `.work/` に保管し、個人データ・モデル・学習済みアダプター・生のログをコミットしません。以下を条件表として固定します。

- 目的、実験ID、実装commit、実行日、ランタイムと依存の版、ハードウェアとOS
- データの出典とライセンス、各分割のハッシュ、系列衝突検査、決定済み最終評価の隔離
- モデルrevisionとファイル形式/精度/ハッシュ、学習・生成設定、seed、計算予算
- 全条件の実行可否、出力raw（合成データのみ）、採点結果・分母、計測値の単位と測定範囲
- 実測、理論上の概算、外部公表値、架空の説明例、未実施を別々に記録

未実施・比較不能は0点や推定値で補わず理由を記載します。形式適合と判断・業務達成を分けて測り、最終評価を探索用に流用しません。
