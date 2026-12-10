# 日本語の実習ガイド

教材の入力は架空の例です。クラウド推論やAPIキーは使いません。両実習とも、作業ディレクトリは [examples/ticket-triage](../../examples/ticket-triage/) です。

## 第1章：Ollamaで一文生成する

Ollamaを起動し、Python 3を使える状態で実行します。

```sh
ollama pull qwen3:1.7b-q4_K_M
cd examples/ticket-triage
make ollama-smoke
```

`make` がない場合は同じディレクトリで `python3 ollama_probe.py` を実行します。回答本文、`input_tokens`、`output_tokens` が出ます。決まった文章や数値を出すのではなく、入出力のトークン数を確認する実習です。[モデルの固定情報](../../examples/ticket-triage/ollama-model.json)と一致しない場合、確認スクリプトは推論せずに終了します。

## 第8章：学習前後を同じ問題で比べる

Apple SiliconのMac、Python 3.14、モデルを保存する空き容量が必要です。第1章のOllama用4ビット版を学習するのではなく、同系列のリビジョン固定の公式Safetensorsを使います。ネット接続が必要なのは依存とモデルの取得時です。

```sh
cd examples/ticket-triage
make setup
make fetch
make practice
```

同じ架空の16問を学習前と学習後に採点します。結果は `.work/practice-001/` 以下の `base.json`、`lora.json`、`summary.json` と `adapter-lora/adapters.safetensors` です。`make compare-practice` で再学習せずに前後の集計と生の回答を読み直せます。再実行は別の出力先を指定します。

```sh
make practice PRACTICE_RUN=.work/practice-002
```

JSONとして形式が正しい件数と、分類や優先度などの判断が正しい件数は別の指標です。学習後の点数が必ず改善することは完了条件ではありません。
