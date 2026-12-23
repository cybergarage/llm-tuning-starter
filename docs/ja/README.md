# 日本語の実習ガイド（全26章・初稿）

書籍の全7部26章に対応する演習案内です。各章のミニ演習を先に実行し、確認点に沿って結果を読みます。入力は合成データのみで、APIキー、外部推論、モデルの取得は不要です。標準ライブラリだけで動く計算例は正式なモデル学習の代わりではありません。

## 使い方

```sh
git clone https://github.com/cybergarage/llm-tuning-starter.git
cd llm-tuning-starter
python3 exercises/lab.py 2
python3 -m unittest discover -s exercises -v
```

各ミニ演習はJSONに章番号、evidence（synthetic_calculation_only）、resultを出力します。Python 3.9以上を使用します。CPUミニ演習の結果は本物のLLMの精度・速度・学習結果として使いません。第1章と第8章は既存の実モデル教材も利用可能です。他の章の本実験は実験設計の初稿であり、学習用コマンド、依存の固定、モデルの対応確認、実測は未確定です。

- [実習環境・記録のガイド](environment.md)
- [第1章と第8章の固定版教材](https://github.com/cybergarage/llm-tuning-starter/tree/ja-preview-1)
- [共通のミニ演習ソース](../../exercises/lab.py)

## 章別演習


### 第I部 ローカルLLMの基礎

- [第1章 モデルの構成とトークン生成](chapters/ch01.md)（固定版の実モデル教材あり）
- [第2章 トークナイザーと対話テンプレート](chapters/ch02.md)
- [第3章 重み・設定・配布形式・ランタイム](chapters/ch03.md)
- [第4章 比較の出発点を測る](chapters/ch04.md)

### 第II部 データと事後学習

- [第5章 学習用と評価用のデータを分ける](chapters/ch05.md)
- [第6章 LLMで教師データを作り、選別する](chapters/ch06.md)
- [第7章 教師モデルの振る舞いを移す](chapters/ch07.md)
- [第8章 教師あり微調整とアダプター学習](chapters/ch08.md)（固定版の実モデル教材あり）

### 第III部 メモリと探索予算に合わせる

- [第9章 量子化とQLoRA](chapters/ch09.md)
- [第10章 学習率・ランク・対象層を選ぶ](chapters/ch10.md)
- [第11章 全重み更新とLoRAを比較する](chapters/ch11.md)
- [第12章 LLMエージェントに学習レシピを探索させる](chapters/ch12.md)

### 第IV部 評価して配布する

- [第13章 公開ベンチマークと業務の回帰評価](chapters/ch13.md)
- [第14章 構造化出力の制約と学習の効果を分ける](chapters/ch14.md)
- [第15章 アダプターを配布して測り直す](chapters/ch15.md)

### 第V部 小さく作って事前学習の原理を確かめる

- [第16章 ハイブリッド構造とMoEを読む](chapters/ch16.md)
- [第17章 計算予算とスケーリング則](chapters/ch17.md)
- [第18章 事前学習コーパス・トークナイザー・中間学習](chapters/ch18.md)

### 第VI部 強化学習で推論とエージェント能力を引き出す

- [第19章 DPOから検証可能な報酬へ](chapters/ch19.md)
- [第20章 報酬環境の設計と大規模化](chapters/ch20.md)
- [第21章 ツール操作エージェントの強化学習](chapters/ch21.md)
- [第22章 オンポリシー蒸留・自己蒸留と思考長の制御](chapters/ch22.md)

### 第VII部 評価・効率・信頼性

- [第23章 総合評価の統計・リーク対策・データの安全性](chapters/ch23.md)
- [第24章 MoEの量子化と推論高速化](chapters/ch24.md)
- [第25章 モデルマージとチェックポイントの選択](chapters/ch25.md)
- [第26章 日本のLLM開発を読み解く](chapters/ch26.md)
