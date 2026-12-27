"""最小 gradio 桩（只给 GPT-SoVITS 的 tools/my_utils.py 用）。

它只用到 `gr.Warning(...)` 这类提示函数；装真 gradio 会拉一大串前端依赖、还可能
把 fastapi/pydantic 版本顶掉。这里给一个"全部调用都返回 None"的替身。
"""


class _Any:
    def __call__(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return _Any()


def __getattr__(name):
    return _Any()


Warning = _Any()
Info = _Any()
Error = _Any()
Progress = _Any()
