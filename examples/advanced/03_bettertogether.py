"""
Advanced 3: BetterTogether オプティマイザチェーン
=================================================
BetterTogether は複数のオプティマイザを順番に組み合わせて実行できます。

仕組み:
  strategy 文字列で実行順序を指定します:
    "p"         → プロンプトオプティマイザを 1 回実行
    "p -> p"    → プロンプトオプティマイザを 2 回連続実行（より強力）
    "p -> w"    → プロンプト最適化 → 重み最適化（ファインチューニング）
    "p -> w -> p" → プロンプト → ファインチューニング → 再プロンプト（最強）

このデモでは:
  COPRO（命令文の座標上昇法）を使ったプロンプト最適化を紹介します。

COPRO の仕組み:
  1. 初期命令文を生成
  2. 訓練データで評価
  3. 結果を元に命令文を改善（座標上昇法）
  4. breadth × depth 回繰り返す

実行方法:
  uv run python 03_bettertogether.py
"""

import os

import dspy
from dotenv import load_dotenv
from dspy.datasets.hotpotqa import HotPotQA
from dspy.evaluate import Evaluate
from dspy.evaluate.metrics import answer_exact_match

load_dotenv("../../../.env", override=True)


def main():
    print("=" * 60)
    print("Advanced 3: BetterTogether オプティマイザチェーン")
    print("=" * 60)

    # ============================================================
    # 1. 言語モデルとデータセットの設定
    # ============================================================
    lm_model = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
    lm = dspy.LM(lm_model)
    dspy.configure(lm=lm)
    print(f"\n✅ 言語モデルを設定しました: {lm_model}")

    hotpotqa = HotPotQA(train_seed=1, train_size=150, eval_seed=2023, dev_size=50)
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
    # 3. BetterTogether の設定と実行
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 BetterTogether: COPRO を使ったプロンプト最適化")
    print("-" * 60)
    print("""
  COPRO（Coordinate-Ascent-based Prompt Optimizer）:
    命令文をランダムに生成し、評価結果を元に座標上昇法で改善します。

  BetterTogether のメリット:
    - 複数オプティマイザを組み合わせて各ステージを専門化できる
    - strategy 文字列で実行順序を柔軟に制御できる
    - プロンプト最適化とファインチューニングを一括管理できる
""")

    # COPRO のパラメータ:
    #   breadth → 各ステップで生成する命令文候補数（デモ用に小さく）
    #   depth   → 改善ラウンド数（デモ用に小さく）
    copro = dspy.COPRO(
        metric=answer_exact_match,
        breadth=3,
        depth=2,
        verbose=True,
    )

    # BetterTogether でラップ
    # prompt_optimizer に COPRO を指定（strategy="p" で COPRO を実行）
    bt = dspy.BetterTogether(
        metric=answer_exact_match,
        prompt_optimizer=copro,
    )

    print("  最適化設定:")
    print("    - オプティマイザ: COPRO（breadth=3, depth=2）")
    print("    - strategy: p（プロンプト最適化のみ）")
    print()
    print("  strategy のバリエーション:")
    print('    "p"       → 今回の設定（COPRO を 1 回実行）')
    print('    "p -> p"  → COPRO を 2 回連続実行（さらに改善）')
    print('    "p -> w"  → プロンプト後にファインチューニング（重みオプティマイザが必要）')
    print()
    print("  🚀 最適化を実行中...（数分かかる場合があります）")

    # strategy="p" → prompt_optimizer（COPRO）を 1 回実行
    # valset_ratio=0.1 → trainset の 10% を検証に使用
    optimized_program = bt.compile(
        baseline,
        trainset=trainset,
        strategy="p",
        valset_ratio=0.1,
    )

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
    │  BetterTogether 後:   {optimized_score:>6.1f}%       │
    │  改善幅:              {improvement:>+6.1f}%       │
    └─────────────────────────────────────┘
""")

    # ============================================================
    # 6. 最適化されたプロンプトを確認
    # ============================================================
    print("-" * 60)
    print("🔹 最適化されたプロンプトの中身を確認")
    print("-" * 60)

    for i, predictor in enumerate(optimized_program.predictors()):
        print(f"\n  Predictor {i}:")
        if hasattr(predictor, "signature") and predictor.signature.instructions:
            print(f"    命令文: {predictor.signature.instructions[:300]}...")
        if hasattr(predictor, "demos") and predictor.demos:
            print(f"    Few-shot 例の数: {len(predictor.demos)}")

    # ============================================================
    # まとめ
    # ============================================================
    print("\n" + "=" * 60)
    print("📌 まとめ")
    print("=" * 60)
    print(f"""
BetterTogether による最適化の結果:
  ベースライン: {baseline_score:.1f}% → 最適化後: {optimized_score:.1f}% ({improvement:+.1f}%)

BetterTogether の戦略設計ガイド:
  "p"           → 手軽に始める場合（プロンプトのみ）
  "p -> p"      → より強力な命令文最適化（同じオプティマイザを 2 回）
  "p -> w"      → プロンプト最適化後にファインチューニング
  "p -> w -> p" → 最も強力（プロンプト → FT → プロンプト再最適化）

オプティマイザの組み合わせ例:
  COPRO × BetterTogether  → 命令文の座標上昇法（今回）
  MIPROv2 × BetterTogether → ベイズ最適化でより網羅的に探索
  GEPA × BetterTogether   → リフレクション付きで深く探索
""")


if __name__ == "__main__":
    main()
