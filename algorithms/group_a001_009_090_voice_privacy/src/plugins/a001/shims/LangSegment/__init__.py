"""最小 LangSegment 桩。

GPT-SoVITS 的 `api.py` 顶层 `import LangSegment`，但只在 `text_language="auto"` 的
语言检测分支里真正用到。我们的克隆调用总是显式传 `en` / `zh`，所以给一个能 import 的
最小实现即可（真正的 PyPI 包会拉 numpy 2.x，把 torch 2.3 环境弄坏，见 D0xx）。
"""


def setfilters(filters=None):
    return None


def getfilters():
    return ["en", "zh"]


def getTexts(text, *args, **kwargs):
    return [{"lang": "en", "text": str(text)}]


def classify(text, *args, **kwargs):
    return "en"


def getCounts(text, *args, **kwargs):
    return {"en": len(str(text))}


def printList(items):
    for it in items:
        print(it)
