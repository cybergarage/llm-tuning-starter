# ローカルLLMの設計とチューニング

書籍に対応する実習コードです。

- [日本語の実習ガイド（全26章・初稿）](docs/ja/README.md)
- [English overview](docs/en/README.md)

mainには全26章のCPUミニ演習と本実験の計画を用意しています。CPUミニ演習は人工データによる原理確認です。第1章のOllama推論と第8章のMLX LoRAの固定実モデル教材は別に維持します。

```sh
git clone https://github.com/cybergarage/llm-tuning-starter.git
cd llm-tuning-starter
python3 exercises/lab.py 2
```

[実習環境・実測の記録方法](docs/ja/environment.md)。`ja-preview-1` は日本語先行版の固定スナップショットで変更しません。書籍の刊行版タグは刊行時に案内します。モデル本体、学習済みアダプター、実行ログ、書籍原稿はリポジトリに含めません。

[日英の管理方針](docs/edition-maintenance.md)
