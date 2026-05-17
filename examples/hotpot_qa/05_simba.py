"""
Part 5: SIMBA による最適化（ミニバッチサンプリング）
====================================================
SIMBA（Stochastic Instruction-based Mini-Batch Ascent）は
MIPROv2 と異なり、ベイズ最適化の代わりにミニバッチ確率的探索を使います。

特徴:
  - Optuna 不要（dspy[optuna] エクストラ不要）
  - 難しいタスク・ノイズが多いデータに強い
  - MIPROv2 より単純なハイパーパラメータ

MIPROv2 との比較:
  MIPROv2 → ベイズ最適化で命令文 + few-shot を探索（Optuna 使用）
  SIMBA   → ミニバッチをランダムサンプリングし、命令文を逐次改善

実行方法:
  uv run python 05_simba.py
"""

import os

import dspy
from dotenv import load_dotenv
from dspy.datasets.hotpotqa import HotPotQA
from dspy.evaluate import Evaluate
from dspy.evaluate.metrics import answer_exact_match

# override=True: .zshrc 等で設定済みの環境変数よりも .env の値を優先する
load_dotenv("../../.env", override=True)


def main():
    print("=" * 60)
    print("Part 5: SIMBA による最適化")
    print("=" * 60)

    # ============================================================
    # 1. 言語モデルとデータセットの設定
    # ============================================================
    lm_model = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
    lm = dspy.LM(lm_model)
    dspy.configure(lm=lm)
    print(f"\n✅ 言語モデルを設定しました: {lm_model}")

    hotpotqa = HotPotQA(
        train_seed=1,
        train_size=150,
        eval_seed=2023,
        dev_size=50,
    )
    trainset = [x.with_inputs("question") for x in hotpotqa.train]
    devset = [x.with_inputs("question") for x in hotpotqa.dev]
    print(f"✅ HotPotQA データセットを読み込みました（訓練: {len(trainset)}, 評価: {len(devset)}）")

    # ============================================================
    # 2. ベースラインの測定
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 ベースラインの正答率を測定中...")
    print("-" * 60)

    baseline = dspy.ChainOfThought("question -> answer")

    evaluator = Evaluate(
        devset=devset,
        metric=answer_exact_match,
        num_threads=4,
        display_progress=True,
    )

    baseline_score = evaluator(baseline).score
    print(f"\n📊 ベースライン正答率: {baseline_score:.1f}%")

    # ============================================================
    # 3. SIMBA の設定と実行
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 SIMBA による最適化を開始します")
    print("-" * 60)

    # SIMBA のパラメータ:
    #   bsize        → 1 ステップあたりのミニバッチサイズ（デモ用に小さく）
    #   max_steps    → 最適化ステップ数（デモ用に少なく）
    #   num_candidates → 各ステップで生成する命令文候補数
    #   max_demos    → few-shot 例の最大数
    teleprompter = dspy.SIMBA(
        metric=answer_exact_match,
        bsize=16,
        max_steps=4,
        num_candidates=4,
        max_demos=3,
        num_threads=4,
    )

    print("\n  最適化設定:")
    print("    - bsize: 16（ミニバッチサイズ）")
    print("    - max_steps: 4（最適化ステップ数）")
    print("    - num_candidates: 4（命令文候補数）")
    print("\n  🚀 最適化を実行中...（数分かかる場合があります）")

    optimized_program = teleprompter.compile(baseline, trainset=trainset)

    print("\n✅ 最適化が完了しました！")

    # ============================================================
    # 4. 最適化後の正答率を測定
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 最適化後の正答率を測定中...")
    print("-" * 60)

    optimized_score = evaluator(optimized_program).score
    print(f"\n📊 最適化後の正答率: {optimized_score:.1f}%")

    # ============================================================
    # 5. Before / After の比較
    # ============================================================
    improvement = optimized_score - baseline_score
    print(f"""
    ┌─────────────────────────────────────┐
    │  ベースライン正答率:  {baseline_score:>6.1f}%       │
    │  SIMBA 最適化後:      {optimized_score:>6.1f}%       │
    │  改善幅:              {improvement:>+6.1f}%       │
    └─────────────────────────────────────┘
""")

    # ============================================================
    # 6. 最適化済みプログラムの保存
    # ============================================================
    save_path = "optimized_hotpotqa_simba.json"
    optimized_program.save(save_path)
    print(f"✅ 保存しました: {save_path}")

    # ============================================================
    # 7. 最適化されたプロンプトを確認
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 最適化されたプロンプトの中身を確認")
    print("-" * 60)

    for i, predictor in enumerate(optimized_program.predictors()):
        print(f"\n  Predictor {i}:")
        if hasattr(predictor, "signature") and predictor.signature.instructions:
            print(f"    命令文: {predictor.signature.instructions[:200]}...")
        if hasattr(predictor, "demos") and predictor.demos:
            print(f"    Few-shot 例の数: {len(predictor.demos)}")

    # ============================================================
    # まとめ
    # ============================================================
    print("\n" + "=" * 60)
    print("📌 Part 5 まとめ")
    print("=" * 60)
    print(f"""
SIMBA による最適化の結果:
  ベースライン: {baseline_score:.1f}% → 最適化後: {optimized_score:.1f}% ({improvement:+.1f}%)

MIPROv2 vs SIMBA の使い分け:
  MIPROv2 → ベイズ最適化（Optuna 使用）
             → 試行回数を絞りつつ高精度な探索が得意
  SIMBA   → ミニバッチ確率的探索（Optuna 不要）
             → ノイズが多いデータや大規模データセットに強い

どちらも「プロンプトを書かずに最適化」という DSPy の哲学は同じです！
""")


if __name__ == "__main__":
    main()
