"""
Part 2: データセットと評価（ベースライン測定）
============================================
GSM8K データセット（小学校レベルの数学問題）を使って、
最適化前のベースライン正答率を測定します。

DSPy のポイント:
  - データセットが組み込みで用意されている
  - メトリクス（評価関数）も組み込みで用意されている
  - dspy.Evaluate で簡単に評価できる

実行方法:
  uv run python 02_evaluate.py
"""

import dspy_demo.env_check  # noqa: F401  eMudhra 対応: Python / certifi のバージョン確認
import os

import dspy
from dotenv import load_dotenv
from dspy.datasets.gsm8k import GSM8K, gsm8k_metric
from dspy.evaluate import Evaluate

# override=True: .zshrc 等で設定済みの環境変数よりも .env の値を優先する
load_dotenv("../../.env", override=True)

def main():
    print("=" * 60)
    print("Part 2: データセットと評価（ベースライン測定）")
    print("=" * 60)

    # ============================================================
    # 1. 言語モデルの設定
    # ============================================================
    lm_model = os.getenv("OPENAI_MODEL", "openai/gpt-5-nano")
    lm = dspy.LM(lm_model)
    dspy.configure(lm=lm)
    print(f"\n✅ 言語モデルを設定しました: {lm_model}")

    # ============================================================
    # 2. GSM8K データセットの読み込み
    # ============================================================
    # GSM8K は小学校レベルの数学文章題のデータセットです。
    # DSPy にはこのデータセットが組み込まれています。
    print("\n" + "-" * 60)
    print("🔹 GSM8K データセットの読み込み")
    print("-" * 60)

    gsm8k = GSM8K()

    # trainset: 最適化（学習）に使うデータ
    # devset:   評価に使うデータ（テストデータ）
    trainset = gsm8k.train
    devset = gsm8k.dev

    print(f"\n  訓練データ数: {len(trainset)}")
    print(f"  評価データ数: {len(devset)}")

    # ============================================================
    # 3. データの中身を確認
    # ============================================================
    # dspy.Example は DSPy のデータ型です。
    # .with_inputs() で入力フィールドを指定します。
    print("\n" + "-" * 60)
    print("🔹 データの中身を確認")
    print("-" * 60)

    # 最初の1件を表示
    example = trainset[0]
    print(f"\n  データの型: {type(example)}")
    print(f"  質問: {example.question}")
    print(f"  正解: {example.answer}")

    # ============================================================
    # 4. ベースラインプログラムの定義
    # ============================================================
    # Predict を使ったシンプルなプログラムをベースラインとします。
    # Predict は推論過程（Chain of Thought）なしで直接回答するモジュールです。
    # まだ何も最適化していない状態です。
    print("\n" + "-" * 60)
    print("🔹 ベースラインプログラム（最適化なし）")
    print("-" * 60)

    baseline = dspy.Predict("question -> answer")
    print("\n  プログラム: dspy.Predict('question -> answer')")
    print("  ※ 推論過程なし・命令文なし・few-shot 例なしの最もシンプルな状態")

    # 1件だけ試してみる
    example = devset[0]
    prediction = baseline(question=example.question)
    print(f"\n  質問: {example.question}")
    print(f"  予測: {prediction.answer}")
    print(f"  正解: {example.answer}")

    # ============================================================
    # 5. メトリクス（評価関数）の説明
    # ============================================================
    # gsm8k_metric は DSPy に組み込まれた評価関数です。
    # 予測結果と正解を比較して、正解なら True を返します。
    print("\n" + "-" * 60)
    print("🔹 メトリクス（評価関数）")
    print("-" * 60)

    is_correct = gsm8k_metric(example, prediction)
    print(f"\n  gsm8k_metric の結果: {is_correct}")
    print("  （予測と正解の数値を比較して正誤を判定します）")

    # ============================================================
    # 6. ベースラインの正答率を測定
    # ============================================================
    # dspy.Evaluate を使って、devset 全体での正答率を測定します。
    # これが最適化前の「ベースライン」になります。
    print("\n" + "-" * 60)
    print("🔹 ベースラインの正答率を測定中...")
    print("-" * 60)

    evaluator = Evaluate(
        devset=devset,
        metric=gsm8k_metric,
        num_threads=4,           # 並列実行数（API 呼び出しを高速化）
        display_progress=True,   # プログレスバーを表示
        display_table=5,         # 結果の最初の5件をテーブル表示
    )

    # evaluator() は EvaluationResult オブジェクトを返すので .score で数値を取得
    baseline_result = evaluator(baseline)
    baseline_score = baseline_result.score

    print(f"\n📊 ベースライン正答率: {baseline_score:.1f}%")

    # ============================================================
    # まとめ
    # ============================================================
    print("\n" + "=" * 60)
    print("📌 Part 2 まとめ")
    print("=" * 60)
    print(f"""
ベースライン（最適化なし）の正答率: {baseline_score:.1f}%

DSPy の評価のポイント:
  1. GSM8K データセット  → 組み込みで利用可能
  2. gsm8k_metric       → 組み込みの評価関数
  3. dspy.Evaluate      → 簡単にバッチ評価が可能

次の Part 3 では MIPROv2 を使ってこの正答率を自動的に改善します！

次のステップ:
  uv run python 03_optimize.py
""")


if __name__ == "__main__":
    main()
