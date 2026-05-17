# DSPy デモ - PyCon mini Shizuoka

DSPy と MIPROv2 を使った LLM アプリケーションの自動最適化デモです。

> **DSPy バージョン**: 3.2.1（GEPA・SIMBA・BetterTogether・XMLAdapter 対応）

## DSPy とは？

[DSPy](https://dspy.ai/) は Stanford NLP が開発した、LLM アプリケーションを**プログラミング的に**構築・最適化するためのフレームワークです。

- プロンプトを手書きする代わりに、**Signature**（入出力の宣言）を定義
- **MIPROv2** などのオプティマイザが、データに基づいて最適なプロンプトを自動発見
- 評価関数で**数値的に**改善を確認

## デモのタスク: HotPotQA（マルチホップ質問応答）

**マルチホップ QA** とは、複数の事実・ステップを組み合わせて推論する必要がある質問応答タスクです。

例:
- 「カルメンを作曲したのは誰？」→「その作曲家が生まれた国は？」

シンプルな `dspy.Predict` だけでは正答率が低く、MIPROv2 による最適化の効果が明確に出ます。

## セットアップ

### 前提条件

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) がインストール済み
- OpenAI API キー

### 環境構築

```bash
# リポジトリをクローン
git clone https://github.com/sea-turt1e/dspy-demo.git
cd dspy-demo

# 依存関係をインストール（uv が自動で仮想環境を作成）
# dspy[optuna] で MIPROv2 用の Optuna も一緒にインストールされます
uv sync

# OpenAI API キーを設定
export OPENAI_API_KEY="sk-..."
```

## デモの実行

### HotPotQA デモ（基本〜最適化）

4つのスクリプトを順番に実行します。

#### Step 1: DSPy の基本

```bash
cd examples/hotpot_qa
uv run python 01_basics.py
```

DSPy の基本コンセプトを学びます:
- `dspy.LM()` で言語モデルを設定
- Signature（`"question -> answer"`）で入出力を宣言的に定義
- `dspy.Predict` と `dspy.ChainOfThought` の違い

#### Step 2: データセットと評価（ベースライン測定）

```bash
uv run python 02_evaluate.py
```

HotPotQA データセットを使って、最適化前のベースライン正答率を測定します:
- `dspy.datasets.hotpotqa` で組み込みデータセットを読み込み
- `answer_exact_match` で回答の正確性を評価
- `dspy.Evaluate` でバッチ評価

#### Step 3: MIPROv2 で自動最適化

```bash
uv run python 03_optimize.py
```

MIPROv2 オプティマイザを使って、プロンプトを自動最適化します:
- Bootstrap Few-Shot Examples → 命令文候補の生成 → ベイズ最適化
- 最適化前後の正答率を比較
- 結果を `optimized_hotpotqa.json` に保存

#### Step 4: 最適化済みモデルで推論

```bash
uv run python 04_inference.py
```

保存した最適化済みプログラムを読み込み、新しいマルチホップ質問で推論します:
- `optimized_hotpotqa.json` から復元
- ベースラインとの比較

#### Step 5: SIMBA で最適化（MIPROv2 の代替）

```bash
uv run python 05_simba.py
```

SIMBA（Stochastic Instruction-based Mini-Batch Ascent）を使った最適化:
- ベイズ最適化の代わりにミニバッチ確率的探索
- MIPROv2 との比較と使い分けを学ぶ

### Advanced デモ（DSPy 3.2.x 新機能）

```bash
cd examples/advanced
```

#### Advanced 1: マルチモデル対応

```bash
uv run python 01_multi_model.py
```

DSPy のモデル非依存設計を紹介:
- `dspy.configure(lm=...)` グローバル LM の設定
- `with dspy.context(lm=...)` スコープ内での一時的な LM 切り替え
- `module.set_lm(lm)` モジュール単位の LM 設定
- `dspy.XMLAdapter()` XML フォーマットへの切り替え

#### Advanced 2: GEPA オプティマイザ

```bash
uv run python 02_gepa.py
```

GEPA（Genetic-Pareto Optimizer）を使った最適化:
- スコア + テキストフィードバックを返す `GEPAFeedbackMetric` の実装
- LLM リフレクション + パレートフロント選択による命令文改善
- MIPROv2 との概念的な違いと使い分け

#### Advanced 3: BetterTogether オプティマイザチェーン

```bash
uv run python 03_bettertogether.py
```

BetterTogether で複数オプティマイザを組み合わせます:
- COPRO（座標上昇法）を使ったプロンプト最適化
- `strategy="p -> w -> p"` 形式でチェーンを定義
- プロンプト最適化 + ファインチューニングの組み合わせ戦略

## プロジェクト構成

```
dspy-demo/
├── pyproject.toml             # プロジェクト設定（dspy[optuna]>=3.2.1）
├── uv.lock                    # 依存関係ロックファイル
├── README.md
└── examples/
    ├── hotpot_qa/             # HotPotQA（マルチホップ QA）デモ
    │   ├── main.py            # デモの案内
    │   ├── 01_basics.py       # Part 1: DSPy の基本
    │   ├── 02_evaluate.py     # Part 2: データセットと評価
    │   ├── 03_optimize.py     # Part 3: MIPROv2 で最適化
    │   ├── 04_inference.py    # Part 4: 推論デモ
    │   └── 05_simba.py        # Part 5: SIMBA オプティマイザ（NEW）
    ├── gsm8k/                 # GSM8K（数学文章題）版のデモ
    │   ├── main.py
    │   ├── 01_basics.py
    │   ├── 02_evaluate.py
    │   ├── 03_optimize.py
    │   └── 04_inference.py
    └── advanced/              # DSPy 3.2.x 新機能デモ（NEW）
        ├── main.py
        ├── 01_multi_model.py  # マルチモデル対応
        ├── 02_gepa.py         # GEPA オプティマイザ
        └── 03_bettertogether.py # BetterTogether チェーン
```

## オプティマイザ比較

| オプティマイザ | 探索方法 | Optuna | 特徴 |
|---|---|---|---|
| MIPROv2 | ベイズ最適化 | 必要 | 汎用的で強力 |
| SIMBA | ミニバッチ確率的探索 | 不要 | ノイズが多いデータに強い |
| GEPA | リフレクション + パレート最適化 | 不要 | サンプル効率が高い |
| COPRO | 座標上昇法 | 不要 | シンプルで高速 |

## 参考リンク

- [DSPy 公式ドキュメント](https://dspy.ai/)
- [DSPy GitHub](https://github.com/stanfordnlp/dspy)
- [MIPROv2 論文](https://arxiv.org/abs/2406.11695)

## ライセンス

Apache License 2.0
