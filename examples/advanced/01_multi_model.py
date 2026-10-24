"""
Advanced 1: マルチモデル対応
============================
DSPy は LiteLLM を通じて多様な LLM プロバイダーに対応しています。

対応プロバイダーの例:
  openai/gpt-4o-mini         → OpenAI
  anthropic/claude-3-5-haiku-20241022  → Anthropic Claude
  gemini/gemini-2.0-flash    → Google Gemini
  ollama_chat/llama3.2       → ローカル（Ollama）

このスクリプトでは以下を紹介します:
  1. グローバル LM の設定（dspy.configure）
  2. スコープ内の一時的な LM 変更（dspy.context）
  3. モジュール単位の LM 設定（module.set_lm）
  4. XMLAdapter による出力フォーマット変更

実行方法:
  uv run python 01_multi_model.py

必要な環境変数（使用するプロバイダーに応じて設定）:
  OPENAI_API_KEY     → OpenAI（必須）
  ANTHROPIC_API_KEY  → Anthropic Claude（オプション）
"""

import dspy_demo.env_check  # noqa: F401  eMudhra 対応: Python / certifi のバージョン確認
import os

import dspy
from dotenv import load_dotenv

load_dotenv("../../../.env", override=True)


def demo_global_lm():
    """1. グローバル LM の設定"""
    print("\n" + "-" * 60)
    print("🔹 1. グローバル LM の設定（dspy.configure）")
    print("-" * 60)
    print("""
  DSPy では dspy.configure(lm=...) でグローバルな LM を設定します。
  以降のすべてのモジュールはこの LM を使います。
""")

    lm = dspy.LM(os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini"))
    dspy.configure(lm=lm)
    print(f"  現在のグローバル LM: {lm.model}")

    qa = dspy.Predict("question -> answer")
    result = qa(question="What is the capital of Japan?")
    print(f"  回答: {result.answer}")


def demo_context_override():
    """2. dspy.context で一時的に LM を変更"""
    print("\n" + "-" * 60)
    print("🔹 2. dspy.context による一時的な LM 変更")
    print("-" * 60)
    print("""
  dspy.context(lm=...) を使うと、with ブロック内だけ LM を変更できます。
  ブロックを抜けると元のグローバル LM に戻ります。

  用途: A/B テスト、特定の処理だけ別モデルを使いたい場合 など
""")

    qa = dspy.Predict("question -> answer")
    question = "富士山の高さは何メートルですか？"

    # グローバル LM で実行
    result_global = qa(question=question)
    print(f"  グローバル LM 回答: {result_global.answer}")

    # Anthropic が設定されている場合のみデモ
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        claude = dspy.LM("anthropic/claude-3-5-haiku-20241022")
        with dspy.context(lm=claude):
            result_claude = qa(question=question)
            print(f"  Claude（context 内）回答: {result_claude.answer}")

        # context を抜けるとグローバル LM に戻る
        result_back = qa(question=question)
        print(f"  グローバル LM（context 後）回答: {result_back.answer}")
    else:
        print("  ※ ANTHROPIC_API_KEY が未設定のため Claude デモをスキップします")
        print("  ※ .env に ANTHROPIC_API_KEY を設定すると Claude との切り替えが確認できます")


def demo_per_module_lm():
    """3. モジュール単位の LM 設定（set_lm）"""
    print("\n" + "-" * 60)
    print("🔹 3. モジュール単位の LM 設定（module.set_lm）")
    print("-" * 60)
    print("""
  module.set_lm(lm) で特定のモジュールだけ別の LM を使えます。

  設計パターン例:
    - 軽量モデル → 前処理・分解タスク（低コスト）
    - 高性能モデル → 最終回答生成（高精度）
""")

    class MultiStepQA(dspy.Module):
        def __init__(self):
            # 質問を分解する（軽量モデルで OK）
            self.decompose = dspy.ChainOfThought("question -> sub_questions: list[str]")
            # 最終回答を生成する（高性能モデルを使いたい）
            self.answer = dspy.ChainOfThought("question, sub_questions -> answer")

        def forward(self, question):
            decomposed = self.decompose(question=question)
            return self.answer(question=question, sub_questions=decomposed.sub_questions)

    program = MultiStepQA()

    # answer モジュールだけ temperature=0 で決定論的に設定
    precise_lm = dspy.LM(os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini"), temperature=0.0)
    program.answer.set_lm(precise_lm)

    print("  decompose → グローバル LM（temperature=0.7 など通常設定）")
    print("  answer    → set_lm で temperature=0（決定論的・高精度設定）")
    print()
    print("  ※ 実際の用途では decompose を安価なモデル、answer を高精度モデルに設定します")


def demo_xml_adapter():
    """4. XMLAdapter による出力フォーマット変更"""
    print("\n" + "-" * 60)
    print("🔹 4. XMLAdapter による XML 形式の出力フォーマット")
    print("-" * 60)
    print("""
  DSPy はデフォルトで ChatAdapter（Markdown 風）を使ってプロンプトを構築します。
  XMLAdapter に切り替えると、LLM への入出力が XML タグ形式になります。

  用途: XML 形式の出力を好む LLM、特定のパーサが必要な場合 など
""")

    # XMLAdapter に切り替え
    dspy.configure(adapter=dspy.XMLAdapter())

    qa = dspy.Predict("question -> answer, reasoning")
    result = qa(question="Why is the sky blue?")
    print(f"  回答: {result.answer}")
    print(f"  理由: {result.reasoning[:100]}...")
    print()
    print("  ※ LLM へのプロンプトが <answer>...</answer> 形式になります")
    print("     lm.inspect_history(n=1) で確認できます")

    # デフォルト（ChatAdapter）に戻す
    dspy.configure(adapter=dspy.ChatAdapter())
    print("  ✅ ChatAdapter（デフォルト）に戻しました")


def main():
    print("=" * 60)
    print("Advanced 1: マルチモデル対応")
    print("=" * 60)

    demo_global_lm()
    demo_context_override()
    demo_per_module_lm()
    demo_xml_adapter()

    print("\n" + "=" * 60)
    print("📌 まとめ")
    print("=" * 60)
    print("""
DSPy のマルチモデル対応のポイント:

  1. dspy.configure(lm=...)
     → グローバル LM を設定。以降のすべてのモジュールに適用

  2. with dspy.context(lm=...):
     → スコープ内だけ LM を変更。A/B テストや部分的な切り替えに便利

  3. module.set_lm(lm)
     → 特定のモジュールだけ別モデルを使用。コスト最適化に有効

  4. dspy.XMLAdapter()
     → プロンプトフォーマットを XML タグ形式に変更

対応プロバイダー（LiteLLM 経由）:
  openai/gpt-4o              → OpenAI
  anthropic/claude-3-5-sonnet-20241022 → Anthropic
  gemini/gemini-2.0-flash    → Google
  ollama_chat/llama3.2       → ローカル（Ollama）
""")


if __name__ == "__main__":
    main()
