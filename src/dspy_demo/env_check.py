"""
実行環境チェック
================
eMudhra 中間CA秘密鍵の漏洩（https://emudhra.we-have-a-problem.com/）への
修正が入っていない Python / certifi を使っている場合に警告を出します。

各スクリプトの先頭で import するだけでチェックが走ります:
  import dspy_demo.env_check  # noqa: F401
"""

import sys
import warnings
from importlib.metadata import PackageNotFoundError, version

# eMudhra 問題の修正が入った Python バージョン
SUPPORTED_PYTHON_VERSIONS = ((3, 15, 1), (3, 14, 9), (3, 13, 17))

# eMudhra 問題の修正が入った certifi の最低バージョン
MIN_CERTIFI_VERSION = (2026, 10, 19)

ADVISORY_URL = "https://emudhra.we-have-a-problem.com/"


class InsecureEnvironmentWarning(UserWarning):
    """修正済みでない Python / certifi を使っているときの警告。"""


def _fmt(v: tuple[int, ...]) -> str:
    return ".".join(map(str, v))


def check_python_version() -> None:
    current = tuple(sys.version_info[:3])
    if current not in SUPPORTED_PYTHON_VERSIONS:
        supported = ", ".join(_fmt(v) for v in SUPPORTED_PYTHON_VERSIONS)
        warnings.warn(
            f"Python {_fmt(current)} は動作確認対象外です（対象: {supported}）。"
            f" eMudhra 証明書問題の修正が入っていない可能性があります: {ADVISORY_URL}",
            InsecureEnvironmentWarning,
            stacklevel=2,
        )


def check_certifi_version() -> None:
    try:
        installed = version("certifi")
    except PackageNotFoundError:
        return
    try:
        current = tuple(int(p) for p in installed.split(".")[:3])
    except ValueError:
        return
    if current < MIN_CERTIFI_VERSION:
        warnings.warn(
            f"certifi {installed} は古いバージョンです（{_fmt(MIN_CERTIFI_VERSION)} 以上が必要）。"
            f" `uv sync` で更新してください: {ADVISORY_URL}",
            InsecureEnvironmentWarning,
            stacklevel=2,
        )


check_python_version()
check_certifi_version()
