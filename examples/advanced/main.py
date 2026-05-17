"""
DSPy Advanced デモ - PyCon mini Shizuoka
=========================================
DSPy 3.2.x の新機能を紹介するアドバンスドデモです。

examples/hotpot_qa/ の 01〜05 を先に実行することを推奨します。

実行順序:
  1. uv run python 01_multi_model.py
  2. uv run python 02_gepa.py
  3. uv run python 03_bettertogether.py
"""


def main():
    print("=" * 60)
    print("DSPy Advanced デモ（DSPy 3.2.x 新機能）")
    print("=" * 60)
    print()
    print("  Step 1: uv run python 01_multi_model.py")
    print("    → マルチモデル対応")
    print("       OpenAI / Anthropic / Gemini / Ollama の切り替え")
    print("       dspy.context / set_lm / XMLAdapter の使い方")
    print()
    print("  Step 2: uv run python 02_gepa.py")
    print("    → GEPA オプティマイザ（遺伝的パレート最適化）")
    print("       フィードバック付きメトリクスで命令文を反復改善")
    print("       MIPROv2 との概念的な違いを理解する")
    print()
    print("  Step 3: uv run python 03_bettertogether.py")
    print("    → BetterTogether オプティマイザチェーン")
    print("       複数オプティマイザを組み合わせて最適化")
    print()
    print("前提: examples/hotpot_qa/ の 01〜04 を先に実行してください")
    print()


if __name__ == "__main__":
    main()
