"""a090 运行时引导：让 IMS-Toucan 与 espeak-ng 在"没有系统级 espeak"的 Windows 上可用。

三个坑（2026-12-11 实测）：
1. 子模块 `IMSToucan` 是空的（`tasks.py` 用 `--no-recurse-submodules` clone），
   这里只做**可用性检查**，取代码见 `tools/fetch_toucan.py` 或 codeload zip。
2. `phonemizer` 需要 espeak-ng 的共享库；`pip install espeakng-loader` 自带
   `espeak-ng.dll` + `espeak-ng-data`，通过 `EspeakWrapper.set_library()` 指过去即可，
   不需要管理员安装。
3. Toucan 的 `ArticulatoryCombinedTextFrontend` 只认 ISO-3 语言码（`eng` 不是 `en`）；
   传 `en` 会落到 Transphone 分支并尝试联网下载模型，然后 SSL 失败。
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

# Toucan 前端只认这些语言码；论文的混说正是靠逐词切语言再逐 phone 选 embedding
ISO3 = {"en": "eng", "zh": "cmn", "es": "spa", "de": "deu", "fr": "fra"}


def toucan_dir() -> Path:
    root = Path(__file__).resolve().parents[3]
    return root / "third_party" / "speaker-anonymization" / "anonymization" / "modules" / "tts" / "IMSToucan"


def _ensure_dotwiz() -> None:
    """`dotwiz` 是上游 requirements 里的小依赖（纯 Python，约 5 KB，仅两处 `dotwiz.DotWiz`）。

    本环境未安装；为避免下载新包，这里在**未安装时**注入一个等价的最小实现
    （dict 子类 + 属性访问 + 递归包装嵌套 dict/list）。已安装时完全走真包。
    """
    try:
        import dotwiz  # noqa: F401
        return
    except ImportError:
        pass

    import types

    class DotWiz(dict):  # 与 dotwiz.DotWiz 行为一致的最小子集
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for k, v in list(self.items()):
                if isinstance(v, dict):
                    self[k] = DotWiz(v)
                elif isinstance(v, (list, tuple)):
                    self[k] = type(v)(DotWiz(i) if isinstance(i, dict) else i for i in v)

    mod = types.ModuleType("dotwiz")
    mod.DotWiz = DotWiz
    sys.modules["dotwiz"] = mod


def _ensure_imageio() -> None:
    """`flow_matching.py` 顶层 `import imageio`，但只用它导出调试动画（plot/gif）。

    推理路径不碰它；未安装时注入一个"用到就报错"的桩，避免为了一个 import 拉包。
    """
    try:
        import imageio  # noqa: F401
        return
    except ImportError:
        pass

    import types

    def _unsupported(*_a, **_k):
        raise RuntimeError("imageio 只是上游画调试动画用的，本适配器不提供该功能")

    mod = types.ModuleType("imageio")
    v2 = types.ModuleType("imageio.v2")
    v2.imread = _unsupported
    mod.v2 = v2
    mod.imread = _unsupported
    mod.mimsave = _unsupported
    sys.modules["imageio"] = mod
    sys.modules["imageio.v2"] = v2


def upstream_repo() -> Path:
    """`third_party/speaker-anonymization` 根目录（`utils` 包与 `anonymization` 包都在这）。"""
    return Path(__file__).resolve().parents[3] / "third_party" / "speaker-anonymization"


def prepare_upstream() -> Path:
    """让 `anonymization.modules.tts.*` / `.speaker_embeddings.*` 可以被 import。

    两个坑：
    1. 上游 `anonymization/modules/__init__.py` 会把 ASR（`espnet2`）、prosody 全部
       import 进来——推理链路根本不用 espnet（也没装）。这里把 `anonymization` 与
       `anonymization.modules` 预注册成**轻量命名空间包**（等价于没有 __init__），
       子模块仍按正常文件系统导入，不改上游任何文件。
    2. `ims_tts.py` 顶部 `from utils import ...`，所以 repo 根目录必须在 sys.path 里。
    """
    import types

    repo = upstream_repo()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import importlib.machinery as machinery

    for name, rel in (("anonymization", ""), ("anonymization.modules", "anonymization/modules")):
        if name in sys.modules:
            continue
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(repo / rel)]
        pkg.__package__ = name
        pkg.__spec__ = machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = pkg
    return repo


@contextlib.contextmanager
def cpu_data_parallel():
    """让上游 WGAN 在 CPU 上构造（`wgan_qc.py:49-53` 的 DataParallel 坑）。

    上游写的是 `device_ids=[self.device.index]`；`torch.device('cpu').index is None`，
    于是 `device_ids=[None]`，`nn.DataParallel` 会走 `_check_balance` →
    `torch.cuda.get_device_properties(None)` → `AssertionError: Invalid device id`。
    这里在**构造期**把 DataParallel 换成一个零搬运的包装 Module：

    - 保留 `.module` 属性 ⇒ 上游 `self.G.module.sample_latent(...)` 分支照常工作；
    - `state_dict()` 的键仍是 `module.*`，与上游 checkpoint 里保存的键一致；
    - 完全不调用任何 CUDA API。退出 with 后恢复真类，不污染全局。
    """
    import torch

    orig_dp = torch.nn.DataParallel
    orig_parallel_dp = torch.nn.parallel.DataParallel

    class _Passthrough(torch.nn.Module):
        def __init__(self, module, device_ids=None, output_device=None, dim=0):
            super().__init__()
            self.module = module
            self.device_ids = []

        def forward(self, *args, **kwargs):
            return self.module(*args, **kwargs)

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)  # nn.Module: _parameters/_buffers/_modules
            except AttributeError:
                if name == "module":  # 防止 self.module 尚未就绪时的无限递归
                    raise
                return getattr(self.module, name)

    torch.nn.DataParallel = _Passthrough
    torch.nn.parallel.DataParallel = _Passthrough
    try:
        yield
    finally:
        torch.nn.DataParallel = orig_dp
        torch.nn.parallel.DataParallel = orig_parallel_dp


def prepare_ecapa_dir(ckpt_ecapa: Path, out_dir: Path) -> Path:
    """materialize 一个 speechbrain 能**纯本地**加载的 ECAPA 目录。

    上游 `EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb',
    savedir=...)` 会依次 fetch `hyperparams.yaml`、`custom.py`、以及 pretrainer 的四个
    loadable。我们的 `checkpoints/ecapa/` 少了 `custom.py` 与 `label_encoder.txt`，
    于是 speechbrain 会转去 HuggingFace：
    - 默认 HF cache（`C:\\Users\\...\\.cache\\huggingface`）不可写 → `PermissionError`；
    - 就算可写也要联网（audit 不允许依赖网络）。

    这里在 `.cache/a090/ecapa/` 里凑齐 5 个文件 + 一个空 `custom.py`，`fetch` 的
    "destination 已存在"分支会直接返回，**零网络**。已存在就直接复用。
    """
    import shutil

    out_dir = Path(out_dir)
    need = ["hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt",
            "classifier.ckpt", "label_encoder.txt", "custom.py"]
    if all((out_dir / n).exists() for n in need):
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt"):
        src, dst = Path(ckpt_ecapa) / name, out_dir / name
        if not dst.exists():
            if not src.exists():
                raise FileNotFoundError(f"ECAPA 权重缺失: {src}")
            os.link(src, dst) if _same_volume(src, dst) else shutil.copy2(src, dst)

    # label_encoder.txt：spkrec-ecapa-voxceleb 的原始文件，项目 HF 缓存里已有；
    # 也允许直接放在 checkpoints/ecapa/ 旁边（部署时手工补）
    dst = out_dir / "label_encoder.txt"
    if not dst.exists():
        cand = [Path(ckpt_ecapa) / "label_encoder.txt"]
        root_dir = Path(__file__).resolve().parents[3]
        for hf_hub in (root_dir / ".cache" / "hf" / "hub", root_dir / "checkpoints" / "hf" / "hub"):
            cand += sorted(hf_hub.glob("models--speechbrain--spkrec-ecapa-voxceleb/snapshots/*/label_encoder.txt"))
        src = next((p for p in cand if p.exists()), None)
        if src is None:
            raise FileNotFoundError(
                "缺 ECAPA 的 label_encoder.txt（speechbrain 需要）。请从 "
                "huggingface.co/speechbrain/spkrec-ecapa-voxceleb 放到 "
                f"{Path(ckpt_ecapa)}/label_encoder.txt 后重试"
            )
        shutil.copy2(src, dst)

    # 可选 pymodule：空文件即可，避免 speechbrain 去 HF 找 custom.py
    if not (out_dir / "custom.py").exists():
        (out_dir / "custom.py").write_text("", encoding="utf-8")
    return out_dir


def _same_volume(a: Path, b: Path) -> bool:
    try:
        return os.path.splitdrive(str(a.resolve()))[0].lower() == os.path.splitdrive(str(b.resolve()))[0].lower()
    except OSError:
        return False


def setup() -> Path:
    """把 Toucan 加进 sys.path 并绑定 espeak-ng；返回 Toucan 根目录。"""
    tdir = toucan_dir()
    if not (tdir / "Preprocessing" / "TextFrontend.py").exists():
        raise RuntimeError(
            f"IMS-Toucan 代码缺失：{tdir}\n"
            "先跑 `python tools/fetch_toucan.py`（或按 .gitmodules 的 commit 拉 zip）"
        )
    _ensure_dotwiz()
    _ensure_imageio()
    # speechbrain / transformers 的默认 HF cache 在本机不可写，统一指到项目内
    os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[3] / ".cache" / "hf"))
    if str(tdir) not in sys.path:
        sys.path.insert(0, str(tdir))
    prepare_upstream()

    try:
        import espeakng_loader

        os.environ.setdefault("ESPEAK_DATA_PATH", str(espeakng_loader.get_data_path()))
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(str(espeakng_loader.get_library_path()))
    except ImportError:
        # 系统里已经装了 espeak-ng 时走它自己的查找逻辑
        pass
    return tdir


def iso3(lang: str) -> str:
    """en -> eng。Toucan 用 ISO-3 查 phonemizer 表，传 ISO-2 会静默走 Transphone。"""
    return ISO3.get(lang.lower(), lang.lower())
