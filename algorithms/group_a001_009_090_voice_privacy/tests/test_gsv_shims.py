"""GSV 克隆后端的轻量测试：只验证 shim 与路径，不加载 1.7 GB 模型。

真正的克隆跑在 `tools/clone_tts.py --tts gsv`（CPU/GPU 都要 ~80 s），不进单测。
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src", "plugins", "a001", "shims"))


def test_shims_import():
    import LangSegment
    import gradio
    import jieba_fast

    assert LangSegment.getTexts("hello")[0]["text"] == "hello"
    assert LangSegment.classify("hello") == "en"
    assert gradio.Warning("x") is None  # 桩：任何调用都返回 None
    assert isinstance(jieba_fast.lcut("你好世界"), list)


def test_gsv_cloner_lazy_init():
    from tools.gsv_backend import GSVCloner

    assert GSVCloner().api is None  # 构造时不加载


def test_gsv_backend_paths():
    from tools.gsv_backend import GSVCloner, PRETRAINED, SOVITS

    if not os.path.exists(SOVITS):
        pytest.skip("离线 GSV 权重尚未还原（见 README 百度网盘权重包），跳过权重路径断言")
    assert os.path.exists(os.path.join(PRETRAINED, "chinese-hubert-base", "config.json"))
    assert GSVCloner().api is None  # 构造时不加载
