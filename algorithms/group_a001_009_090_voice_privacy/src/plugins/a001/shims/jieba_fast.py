"""`jieba_fast` 的纯 Python 替身（GPT-SoVITS 的 tone_sandhi.py 用它做分词）。

`jieba_fast` 是 C 扩展、PyPI 只有 sdist，本机没有 MSVC 编不了；它与 `jieba` 的 API 完全
兼容，只是慢一点。中文分词在我们的克隆链路里只影响 zh 文本的韵律切分，不影响英文。
"""
from __future__ import annotations

import jieba as _jieba
from jieba import *  # noqa: F401,F403
from jieba import lcut, cut, cut_for_search, initialize, load_userdict, set_dictionary  # noqa: F401


def __getattr__(name):
    return getattr(_jieba, name)
