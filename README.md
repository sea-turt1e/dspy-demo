# DSPy デモ - PyCon mini Shizuoka

DSPy と MIPROv2 を使った LLM アプリケーションの自動最適化デモです。

> **DSPy バージョン**: 3.2.1（GEPA・SIMBA・BetterTogether・XMLAdapter 対応）
>
> **Python バージョン**: 3.14.9（既定）/ 3.13.17 / 3.15.1 ※eMudhra 証明書問題への対応。詳細は [セキュリティ対応（eMudhra 中間CA鍵の漏洩）](#セキュリティ対応emudhra-中間ca鍵の漏洩) を参照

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

- Python 3.14.9 / 3.13.17 / 3.15.1 のいずれか（`.python-version` で 3.14.9 を指定済み。uv が自動でダウンロードします）
- [uv](https://docs.astral.sh/uv/) がインストール済み
- OpenAI API キー

### 環境構築

```bash
# リポジトリをクローン
git clone https://github.com/sea-turt1e/dspy-demo.git
cd dspy-demo

# 依存関係をインストール（uv が自動で仮想環境を作成）
uv sync

# OpenAI API キーを設定
export OPENAI_API_KEY="sk-..."
```

## セキュリティ対応（eMudhra 中間CA鍵の漏洩）

[eMudhra の中間CA秘密鍵が漏洩した問題](https://emudhra.we-have-a-problem.com/)を受けて、このリポジトリでは次の対応をしています。この問題では、漏洩した鍵を使って任意の HTTPS サイト（OpenAI API など）になりすますことができます。Certificate Transparency を検証しない Python のような非ブラウザのクライアントは影響を受けます。

### Python バージョン

修正が入った Python は次の 3 つです。

| 系列 | 修正済みバージョン | 備考 |
|---|---|---|
| 3.15 | **3.15.1** | ⚠️ 現時点では `uv sync` できません（下記参照） |
| 3.14 | **3.14.9** | ✅ このリポジトリの既定（`.python-version`） |
| 3.13 | **3.13.17** | ✅ 利用可能 |

- `pyproject.toml` の `requires-python` は `>=3.13.17` です。
- **Python 3.15.1 について**: dspy → litellm が依存する `fastuuid`（0.14.0）に Python 3.15 用の wheel がまだありません。ソースビルドも PyO3 が 3.15 未対応のため失敗します。`fastuuid` が 3.15 に対応したら `.python-version` を `3.15.1` に変更してください。
- 別のバージョンを使う場合は `uv sync -p 3.13.17` のように指定してください。
- macOS で Homebrew の `python3` を使っている場合は、修正前の 3.15.0 のことがあります。`brew upgrade python@3.15` で更新してください。

### バージョン警告

各デモスクリプトは、先頭で `dspy_demo.env_check`（[src/dspy_demo/env_check.py](src/dspy_demo/env_check.py)）を import します。次の場合は実行時に `InsecureEnvironmentWarning` を表示します（実行は止めません）。

- Python が **3.15.1 / 3.14.9 / 3.13.17 以外**のとき
- certifi が **2026.10.19 未満**のとき

```
InsecureEnvironmentWarning: Python 3.12.11 は動作確認対象外です（対象: 3.15.1, 3.14.9, 3.13.17）。 eMudhra 証明書問題の修正が入っていない可能性があります: https://emudhra.we-have-a-problem.com/
```

対象バージョンを変更するときは、`env_check.py` の `SUPPORTED_PYTHON_VERSIONS` と `MIN_CERTIFI_VERSION` を編集してください。

### certifi

`openai` / `httpx` / `requests` は certifi の CA バンドルで証明書を検証します。そのため、`pyproject.toml` の依存関係に `certifi>=2026.10.19` を追加しました（`uv.lock` では 2026.10.23）。既存の環境は次のコマンドで更新してください。

```bash
uv sync
uv run python -c "import certifi; print(certifi.__version__)"  # 2026.10.19 以上であること
```

### その他の注意

- **pip**: uv ではなく pip を使う場合は、pip を **26.2.2 以上**に更新してください（`python -m pip install -U "pip>=26.2.2"`）。
- **macOS 標準の `python3` / `pip3`**: 古いルート証明書（`/etc/ssl/cert.pem` など）を使っていて、まだ更新されていません。このリポジトリでは uv で管理する Python を使ってください。どうしても標準の Python を使う場合は、[公式ページ](https://emudhra.we-have-a-problem.com/)の回避策（`PIP_CERT` の設定、`/etc/ssl/cert.pem` から該当ルートを削除する）を参照してください。
- **OS・ブラウザ**: 最新版に更新してください。

## デモの実行

4つのスクリプトを順番に実行します。

### Step 1: DSPy の基本

```bash
uv run python 01_basics.py
```

DSPy の基本コンセプトを学びます:
- `dspy.LM()` で言語モデルを設定
- Signature（`"question -> answer"`）で入出力を宣言的に定義
- `dspy.Predict` と `dspy.ChainOfThought` の違い

### Step 2: データセットと評価（ベースライン測定）

```bash
uv run python 02_evaluate.py
```

HotPotQA（マルチホップ質問応答）データセットを使って、最適化前のベースライン正答率を測定します:
- `dspy.datasets.hotpotqa` で組み込みデータセットを読み込み
- `answer_exact_match` で回答の正確性を評価
- `dspy.Evaluate` でバッチ評価

### Step 3: MIPROv2 で自動最適化

```bash
uv run python 03_optimize.py
```

MIPROv2 オプティマイザを使って、プロンプトを自動最適化します:
- Bootstrap Few-Shot Examples → 命令文候補の生成 → ベイズ最適化
- 最適化前後の正答率を比較
- 結果を `optimized_hotpotqa.json` に保存

### Step 4: 最適化済みモデルで推論

```bash
uv run python 04_inference.py
```

保存した最適化済みプログラムを読み込み、新しいマルチホップ質問で推論します:
- `optimized_hotpotqa.json` から復元
- ベースラインとの比較

## プロジェクト構成

```
dspy-demo/
├── pyproject.toml             # プロジェクト設定（dspy[optuna]>=3.2.1, certifi>=2026.10.19）
├── .python-version            # 既定の Python（3.14.9）
├── uv.lock                    # 依存関係ロックファイル
├── README.md
├── src/dspy_demo/
│   └── env_check.py           # Python / certifi のバージョン警告（eMudhra 対応）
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

## 参考リンク

- [DSPy 公式ドキュメント](https://dspy.ai/)
- [DSPy GitHub](https://github.com/stanfordnlp/dspy)
- [MIPROv2 論文](https://arxiv.org/abs/2406.11695)

## ライセンス

Apache License 2.0
