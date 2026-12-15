# ローカルLLMの設計とチューニング

書籍に対応する実習コードです。日本語の実習案内から公開しています。

- [日本語の実習ガイド](docs/ja/README.md)
- [English overview](docs/en/README.md)

第1章はOllamaで固定モデルから一文を生成し、第8章はMLXで架空の日本語チケットを使ってLoRAの前後を比較します。両言語で同じコードを使います。

```sh
git clone --depth 1 --branch ja-preview-1 https://github.com/cybergarage/llm-tuning-starter.git
cd llm-tuning-starter
```

`ja-preview-1` は日本語先行版を固定したGitタグです。ブランチ一覧ではなくタグ一覧にあります。`git clone --branch` にはタグ名も指定できます。既に取得済みなら、教材内で `git describe --tags --exact-match` を実行すると、現在の版を確認できます。書籍の刊行版に対応するタグは刊行時に案内します。モデル本体、学習済みアダプター、実行ログ、書籍原稿はこのリポジトリに含めません。

[日英の管理方針](docs/edition-maintenance.md)
