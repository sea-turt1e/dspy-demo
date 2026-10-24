"""
Part 4: 保存・読み込み・推論デモ
================================
Part 3 で保存した最適化済みプログラムを読み込み、
新しい問題で推論を行います。

これにより、一度最適化すれば何度でも再利用できることを示します。

実行方法:
  uv run python 04_inference.py

前提:
  Part 3 (03_optimize.py) を先に実行し、
  optimized_hotpotqa.json が生成されていること。
"""

import dspy_demo.env_check  # noqa: F401  eMudhra 対応: Python / certifi のバージョン確認
import os

import dspy
from dotenv import load_dotenv

# override=True: .zshrc 等で設定済みの環境変数よりも .env の値を優先する
load_dotenv("../../.env", override=True)

def main():
    print("=" * 60)
    print("Part 4: 保存・読み込み・推論デモ")
    print("=" * 60)

    # ============================================================
    # 1. 言語モデルの設定
    # ============================================================
    lm_model = os.getenv("OPENAI_MODEL", "openai/gpt-5-nano")
    lm = dspy.LM(lm_model)
    dspy.configure(lm=lm)
    print(f"\n✅ 言語モデルを設定しました: {lm_model}")

    # ============================================================
    # 2. 最適化済みプログラムの読み込み
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 最適化済みプログラムを読み込み")
    print("-" * 60)

    save_path = "optimized_hotpotqa.json"

    if not os.path.exists(save_path):
        print(f"\n❌ {save_path} が見つかりません。")
        print("   先に Part 3 を実行してください:")
        print("   uv run python 03_optimize.py")
        return

    # 最適化済みプログラムを読み込む
    # 1. まず同じ構造のプログラム（Predict）を作成
    # 2. .load() で最適化済みのパラメータ（命令文、few-shot 例）を復元
    optimized_program = dspy.Predict("question -> answer")
    optimized_program.load(save_path)

    print(f"\n✅ {save_path} から最適化済みプログラムを読み込みました")

    # ============================================================
    # 3. マルチホップ質問で推論
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 新しい問題で推論テスト")
    print("-" * 60)

    # マルチホップ推論が必要な質問を用意
    # 複数の事実を組み合わせて答える必要がある質問です
    questions = [
        "Who directed the 2008 film that starred the actor who played Batman in The Dark Knight?",
        "In which country was the composer of the opera Carmen born?",
        "What is the capital of the country where the Nobel Prize ceremony is held?",
    ]

    for i, question in enumerate(questions, 1):
        print(f"\n{'─' * 50}")
        print(f"📝 質問 {i}: {question}")
        print(f"{'─' * 50}")

        result = optimized_program(question=question)

        print(f"💡 回答: {result.answer}")

    # ============================================================
    # 4. ベースライン（最適化なし）との比較
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 ベースラインとの比較（同じ問題で試す）")
    print("-" * 60)

    baseline = dspy.Predict("question -> answer")

    # 1つ目の問題で比較
    question = questions[0]
    print(f"\n📝 質問: {question}")

    baseline_result = baseline(question=question)
    optimized_result = optimized_program(question=question)

    print(f"\n  【ベースライン（最適化なし）】")
    print(f"    回答: {baseline_result.answer}")

    print(f"\n  【最適化済み（MIPROv2）】")
    print(f"    回答: {optimized_result.answer}")

    print("\n  → MIPROv2 が自動生成した命令文と few-shot 例により、")
    print("    同じ Predict モジュールでも回答の質が向上しています。")

    # ============================================================
    # まとめ
    # ============================================================
    print("\n" + "=" * 60)
    print("📌 全体のまとめ - DSPy × MIPROv2")
    print("=" * 60)
    print("""
DSPy の特徴:
  ✅ プロンプトを手書きしない
     → Signature で「何をしたいか」を宣言するだけ

  ✅ 自動最適化
     → MIPROv2 がデータに基づいて最適なプロンプトを発見

  ✅ 再現性・再利用性
     → 最適化結果を JSON に保存・読み込み可能

  ✅ 評価駆動の開発
     → dspy.Evaluate でベースラインと比較し、改善を数値で確認

従来のプロンプトエンジニアリング:
  😰 プロンプトを手動で試行錯誤
  😰 「なんとなく良くなった」主観的判断
  😰 モデル変更のたびにやり直し

DSPy のアプローチ:
  😊 データを用意 → 評価関数を定義 → 自動最適化
  😊 数値で改善を確認
  😊 モデル変更にも対応可能

詳しくは:
  - DSPy 公式ドキュメント: https://dspy.ai/
  - DSPy GitHub: https://github.com/stanfordnlp/dspy
""")


if __name__ == "__main__":
    main()
