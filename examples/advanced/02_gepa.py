"""
Advanced 2: GEPA オプティマイザ（遺伝的パレート最適化）
=======================================================
GEPA（Genetic-Pareto Optimizer）は DSPy 3.x の新しいオプティマイザです。

MIPROv2 との違い:
  MIPROv2 → ベイズ最適化（スコアのみでプロンプトを探索）
  GEPA    → LLM リフレクション + パレート最適化
             （スコア + テキストフィードバックで反復改善）

GEPAFeedbackMetric の要件:
  通常のメトリクスとは異なり、以下の引数を受け取ります:
    gold      → 正解ラベル（Example オブジェクト）
    pred      → モデルの予測（dict）
    trace     → 実行トレース（省略可）
    pred_name → 予測フィールド名（省略可）
    pred_trace → 予測のトレース（省略可）

  返り値は ScoreWithFeedback(score=float, feedback=str) です。
  GEPA はこのフィードバックを使って「なぜ失敗したか」を LLM で分析し、
  命令文を自動的に改善します。

実行方法:
  uv run python 02_gepa.py
"""

import dspy_demo.env_check  # noqa: F401  eMudhra 対応: Python / certifi のバージョン確認
import os

import dspy
from dotenv import load_dotenv
from dspy.datasets.hotpotqa import HotPotQA
from dspy.evaluate import Evaluate
from dspy.evaluate.metrics import answer_exact_match
from dspy.teleprompt.gepa.gepa import ScoreWithFeedback

load_dotenv("../../../.env", override=True)


# ============================================================
# GEPAFeedbackMetric の実装
# GEPA は通常のメトリクス（スコアのみ）ではなく、
# ScoreWithFeedback（スコア + テキスト）を返す関数が必要です。
# ============================================================
def hotpotqa_feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """
    HotPotQA 用の GEPA フィードバックメトリクス。

    Args:
        gold: 正解ラベル（dspy.Example）
        pred: モデルの予測（dict）
        trace, pred_name, pred_trace: GEPA 内部から渡される引数

    Returns:
        ScoreWithFeedback: スコア（0.0 or 1.0）+ フィードバックテキスト
    """
    is_correct = answer_exact_match(gold, pred)
    score = 1.0 if is_correct else 0.0

    if is_correct:
        feedback = "正解！回答は正解と完全に一致しました。"
    else:
        gold_answer = gold.answer if hasattr(gold, "answer") else "不明"
        pred_answer = pred.get("answer", "なし") if isinstance(pred, dict) else getattr(pred, "answer", "なし")
        feedback = (
            f"不正解。予測: '{pred_answer}'、正解: '{gold_answer}'。"
            "HotPotQA はマルチホップ推論が必要なため、"
            "複数のステップに分けて考え、根拠となる情報を明示してください。"
        )

    return ScoreWithFeedback(score=score, feedback=feedback)


def main():
    print("=" * 60)
    print("Advanced 2: GEPA オプティマイザ")
    print("=" * 60)

    # ============================================================
    # 1. 言語モデルとデータセットの設定
    # ============================================================
    lm_model = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
    lm = dspy.LM(lm_model)
    dspy.configure(lm=lm)
    print(f"\n✅ 言語モデルを設定しました: {lm_model}")

    # デモ用にデータを絞る（GEPA は LLM を使ったリフレクションがあるため時間がかかる）
    hotpotqa = HotPotQA(train_seed=1, train_size=100, eval_seed=2023, dev_size=50)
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
    # 3. GEPA の設定と実行
    # ============================================================
    print("\n" + "-" * 60)
    print("🔹 GEPA による最適化を開始します")
    print("-" * 60)
    print("""
  GEPA の仕組み:
    1. 候補命令文をランダムに生成
    2. ミニバッチで評価 → スコア + フィードバックを収集
    3. LLM がフィードバックを分析し、命令文を改善（リフレクション）
    4. パレートフロント選択で多様な優秀候補を保持
    5. 2〜4 を繰り返して最良の命令文を発見

  ※ LLM でのリフレクションが含まれるため MIPROv2 より時間がかかる場合があります
""")

    # GEPA のパラメータ:
    #   auto="light"   → 試行回数を少なく（デモ向き）
    #   candidate_selection_strategy="pareto" → パレートフロント選択
    #   num_threads=4  → 評価の並列実行数
    teleprompter = dspy.GEPA(
        metric=hotpotqa_feedback_metric,
        auto="light",
        candidate_selection_strategy="pareto",
        num_threads=4,
    )

    print("  最適化設定:")
    print("    - auto: light（デモ用の軽量設定）")
    print("    - strategy: pareto（パレートフロント選択）")
    print("\n  🚀 最適化を実行中...（LLM リフレクションがあるため少し時間がかかります）")

    # valset: GEPA が最適化の進捗を評価するための検証セット
    optimized_program = teleprompter.compile(
        baseline,
        trainset=trainset,
        valset=devset[:20],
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
    │  GEPA 最適化後:       {optimized_score:>6.1f}%       │
    │  改善幅:              {improvement:>+6.1f}%       │
    └─────────────────────────────────────┘
""")

    # ============================================================
    # 6. 最適化済みプログラムの保存と確認
    # ============================================================
    save_path = "optimized_hotpotqa_gepa.json"
    optimized_program.save(save_path)
    print(f"✅ 保存しました: {save_path}")

    print("\n" + "-" * 60)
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
GEPA による最適化の結果:
  ベースライン: {baseline_score:.1f}% → 最適化後: {optimized_score:.1f}% ({improvement:+.1f}%)

GEPA の特徴:
  ✅ フィードバック付きメトリクス → 失敗の「理由」を LLM が学習
  ✅ パレートフロント選択 → 多様な優秀な候補を保持しながら探索
  ✅ サンプル効率が高い → 少ないデータでも改善が見込める
  ✅ Optuna 不要 → シンプルな依存関係

MIPROv2 との使い分け:
  MIPROv2 → ベイズ最適化で幅広く探索。データ量が十分な場合に有効
  GEPA    → リフレクションで的を絞って探索。サンプルが少ない場合に有効
""")


if __name__ == "__main__":
    main()
