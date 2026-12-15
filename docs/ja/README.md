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

この手順で使う固定依存には、Apple Silicon向けのMetalバックエンド（`mlx-metal`）が含まれます。Apple SiliconのMac、Python 3.14、モデルを保存する空き容量が必要です。LoRA自体はOSや機種を限定しませんが、この手順はLinux・Windows・Intel Mac向けには提供していません。第1章のOllama用4ビット版を学習するのではなく、同系列のリビジョン固定の公式Safetensorsを使います。ネット接続が必要なのは依存とモデルの取得時です。

```sh
cd examples/ticket-triage
make setup
make fetch
make practice
```

`make practice` は、アダプターなしで16問に回答・採点し、LoRAを学習し、アダプター付きで同じ16問に回答・採点します。出力は `.work/practice-001/` 以下の `base.json`（なし）、`lora.json`（あり）、`summary.json`（条件と集計）、`adapter-lora/adapters.safetensors`（学習した差分）です。

`make compare-practice` は既存の `base.json` と `lora.json` を開き、集計と回答例を表示するだけです。モデルもアダプターも読み込まず、推論や再採点もしません。保存先を変更した場合は、表示時にも同じ `PRACTICE_RUN` を指定します。学習からやり直す場合は、未使用の出力先を選びます。

```sh
make practice PRACTICE_RUN=.work/practice-002
```

表示した結果を使って、次の二つを答えてください。

1. 16問のうち、JSONの形式を満たす件数（`schema`）は、アダプターなしからありで何件変わりましたか。優先度まで正しかった件数（`priority`）も同じ方向に変わりましたか。
2. `case:` の一件を読み、`expected`（正解）と `before`・`after` を照合します。「学習後は＿＿が改善した。一方、＿＿は正解と一致しなかった／変わらなかった」のように、自分の結果を一文で説明してください。差がない場合も、そう判断した項目を挙げます。

点数の改善は完了条件ではありません。形式と判断を分けて説明できれば完了です。
