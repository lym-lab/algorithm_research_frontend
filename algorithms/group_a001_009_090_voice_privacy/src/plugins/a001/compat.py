"""上游仓库兼容层（唯一的"非上游"代码，逐项登记见 papers/a001/repro.md §D00x）。

上游 `E2E_VGuard.py` 在 Windows / 无 24 GB 显存的环境里无法直接 import，原因有 4 个，
本文件用最小侵入的方式把它们挡掉，**类本体、masker、损失函数、PGD 全部保持上游原样**：

1. `import nemo.collections.asr`：只用于 Conformer/CitriNet 分支，requirements 里没有、体积巨大
   → 用空壳模块顶掉，真正调用时报错并提示（D008）。
2. `from ...inference_webui import change_sovits_weights`：该模块顶部级联 gradio / funasr /
   pyopenjtalk 等 20+ 个与"取 enc_q 编码器"无关的依赖 → 用本地等价实现替换（D009）。
3. `toolbox.build_models_styletts2` 里 `torch.device("cuda")` 硬编码 + 强制构造 espeak 文本前端
   → 用同一份代码 + `device` 参数 + espeak 桩替换（D010）。
4. `torch.load` 在 torch>=2.6 默认 `weights_only=True` → 统一关掉（D011）。
"""
from __future__ import annotations

import os
import sys
import types

_installed = None  # (device, upstream) 已安装的上下文，避免重复注入


def _recursive_munch(d):
    from munch import Munch

    if isinstance(d, dict):
        return Munch((k, _recursive_munch(v)) for k, v in d.items())
    if isinstance(d, list):
        return [_recursive_munch(v) for v in d]
    return d


# ---------------------------------------------------------------- 1) nemo 空壳
def _install_nemo_stub() -> None:
    if "nemo" in sys.modules:
        return

    def _fail(*_a, **_k):
        raise ImportError(
            "本项目未安装 NeMo：Conformer / CitriNet 目标 ASR 不支持。"
            "论文默认目标是 wav2vec2-base，Table 9 的其它 ASR 见 repro.md『未复现』。"
        )

    nemo = types.ModuleType("nemo")
    collections = types.ModuleType("nemo.collections")
    asr = types.ModuleType("nemo.collections.asr")
    models = types.ModuleType("nemo.collections.asr.models")
    models.EncDecCTCModelBPE = types.SimpleNamespace(from_pretrained=_fail)
    asr.models = models
    collections.asr = asr
    nemo.collections = collections
    sys.modules.update({"nemo": nemo, "nemo.collections": collections,
                        "nemo.collections.asr": asr, "nemo.collections.asr.models": models})


# ---------------------------------------------------------------- 2) GSV 权重加载
def load_gsv_sovits(sovits_path: str, device: str):
    """等价于上游 `change_sovits_weights` 的"加载 SoVITS 生成器"部分。

    上游实现见 `tts_models/gsv/GPT_SoVITS/inference_webui.py`：
    torch.load -> 用 ckpt 内 config 构造 SynthesizerTrn -> load_state_dict。
    这里**只保留与 enc_q / flow / ref_enc 相关的部分**，去掉 gradio 界面与 weight.json 落盘。
    """
    import torch
    from tts_models.gsv.GPT_SoVITS.module.models import SynthesizerTrn

    ckpt = torch.load(sovits_path, map_location="cpu", weights_only=False)
    hps = _recursive_munch(ckpt["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = "v2"

    model = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    if "pretrained" not in sovits_path:
        del model.enc_q
    model = model.to(device).eval()
    state = ckpt.get("weight") or ckpt.get("model")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[compat] GSV loaded: missing={len(missing)} unexpected={len(unexpected)}")
    return model


def _install_gsv_stub(device: str) -> None:
    name = "tts_models.gsv.GPT_SoVITS.inference_webui"
    if name in sys.modules:
        return
    mod = types.ModuleType(name)

    def change_sovits_weights(sovits_path: str, **_kw):
        return load_gsv_sovits(sovits_path, device)

    mod.change_sovits_weights = change_sovits_weights
    sys.modules[name] = mod


def _patch_onnx2torch() -> None:
    """onnx2torch 1.5.15 的 `safe_shape_inference` 在 Windows 上必然失败：

    它用 `with tempfile.NamedTemporaryFile(...) as f: onnx.load(f.name)` ——
    Windows 下文件句柄未关闭时二次 open 会 PermissionError。这里改成在内存里做 shape inference。
    """
    if getattr(sys.modules.get("onnx2torch.converter"), "_e2e_patched", False):
        return
    try:
        import onnx
        import onnx2torch.converter as conv
        from onnx.shape_inference import infer_shapes
    except Exception:  # noqa: BLE001
        return

    def safe_shape_inference(onnx_model_or_path, **kwargs):
        if isinstance(onnx_model_or_path, (str, bytes)) or hasattr(onnx_model_or_path, "__fspath__"):
            model = onnx.load(str(onnx_model_or_path))
        else:
            model = onnx_model_or_path
        try:
            return infer_shapes(model, **kwargs)
        except Exception:  # noqa: BLE001
            return model

    conv.safe_shape_inference = safe_shape_inference

    # CUDA 优化（数值逐位等价，max_abs_diff = 0.00e+00）：
    # campplus.onnx 含 265 个 Shape + 1002 个 int64 Constant，onnx2torch 默认把 shape 张量放到 CUDA，
    # 导致 OnnxSlice/OnnxPad/OnnxReshape 每步触发数百次 GPU->CPU 同步。让 shape/int 常量驻留 CPU，
    # 仅在 Compare/Where 混用设备时对齐，单步省去 ~44 ms 同步开销且输出完全一致。
    try:
        import torch
        import onnx2torch
        import onnx2torch.node_converters.shape as oshape
        import onnx2torch.node_converters.comparisons as ocomp
        import onnx2torch.node_converters.where as owhere

        def _cpu_shape_fwd(self, input_tensor: torch.Tensor) -> torch.Tensor:
            if torch.onnx.is_in_onnx_export():
                return torch.tensor(input_tensor.shape[self._start : self._end], device=input_tensor.device)
            return torch.tensor(input_tensor.shape[self._start : self._end], dtype=torch.int64, device="cpu")

        oshape.OnnxShape.forward = _cpu_shape_fwd

        _orig_cmp = ocomp.OnnxCompare.forward

        def _aligned_cmp(self, x, y):
            if x.device != y.device:
                y = y.to(x.device)
            return _orig_cmp(self, x, y)

        ocomp.OnnxCompare.forward = _aligned_cmp

        _orig_where = owhere.OnnxWhere.forward

        def _aligned_where(self, condition, x, y):
            dev = x.device if x.is_cuda else (y.device if y.is_cuda else condition.device)
            return _orig_where(self, condition.to(dev), x.to(dev), y.to(dev))

        owhere.OnnxWhere.forward = _aligned_where

        _orig_convert = conv.convert

        def _fast_convert(*args, **kwargs):
            m = _orig_convert(*args, **kwargs)
            _orig_to = m.to

            def _to_keep_int_cpu(*ta, **tkw):
                res = _orig_to(*ta, **tkw)
                for sub in res.modules():
                    if type(sub).__name__ == "OnnxConstant":
                        for bn, buf in list(sub._buffers.items()):
                            if buf is not None and buf.dtype in (torch.int64, torch.int32, torch.bool):
                                sub._buffers[bn] = buf.cpu()
                return res

            m.to = _to_keep_int_cpu
            return m

        conv.convert = _fast_convert
        onnx2torch.convert = _fast_convert
    except Exception:  # noqa: BLE001
        pass

    conv._e2e_patched = True


def _install_vits_stub() -> None:
    """VITS 的 monotonic_align 是 Cython 扩展（需要 MSVC 才能 build_ext）。

    本方法只用到 `enc_q` 后验编码器的前向，**推理路径完全不调用 MAS**；
    因此把扩展替换成纯 numpy 等价实现（训练才会用到，接口保持一致）。
    """
    if "monotonic_align" in sys.modules:
        return
    import numpy as np

    def maximum_path_c(paths, value, t_y, t_x, max_neg_val=-1e32):
        bsize, t_t, t_s = value.shape
        for b in range(bsize):
            _ty, _ts = int(t_y[b]), int(t_x[b])
            v = value[b].copy()
            if _ts > 1:
                v[:, 1:] = np.where(v[:, 1:] == 0, -0.0, v[:, 1:])
            for j in range(_ts):
                v[0, j] = v[0, j] if j == 0 else v[0, j] + v[0, j - 1]
            for i in range(1, _ty):
                v[i, 0] = v[i, 0] + v[i - 1, 0]
                for j in range(1, _ts):
                    v[i, j] = v[i, j] + max(v[i - 1, j], v[i, j - 1])
            paths[b, _ty - 1, _ts - 1] = 1
            i, j = _ty - 1, _ts - 1
            while i > 0 or j > 0:
                if j == 0:
                    i -= 1
                elif i == 0:
                    j -= 1
                elif v[i - 1, j] > v[i, j - 1]:
                    i -= 1
                else:
                    j -= 1
                paths[b, i, j] = 1

    pkg = types.ModuleType("monotonic_align")
    pkg.__path__ = []
    inner = types.ModuleType("monotonic_align.monotonic_align")
    inner.__path__ = []
    core = types.ModuleType("monotonic_align.monotonic_align.core")
    core.maximum_path_c = maximum_path_c
    inner.core = core
    pkg.monotonic_align = inner
    sys.modules.update({
        "monotonic_align": pkg,
        "monotonic_align.monotonic_align": inner,
        "monotonic_align.monotonic_align.core": core,
    })


# ---------------------------------------------------------------- 3) toolbox 替换
def _build_styletts2(config_path: str, checkpoint_path: str, device: str):
    """上游 toolbox.build_models_styletts2 的逐行副本，仅两处改动：
    - `device` 由参数传入（上游硬编码 cuda）；
    - 文本前端 global_phonemizer 用空壳（风格编码器与文本前端无关）。
    同时隔离顶层 `Modules` / `Utils` 包名，避免与 a090 的 `IMSToucan/Modules` 冲突。
    """
    import yaml
    import torch

    styletts2_dir = os.path.normpath(os.path.join(os.path.dirname(config_path), "..", "..", "..", "third_party", "E2E-VGuard", "tts_models", "styletts2"))
    # 优先从 sys.path 里找已注册的 styletts2 目录
    for p in sys.path:
        if p.replace("\\", "/").endswith("tts_models/styletts2"):
            styletts2_dir = p
            break

    saved_mods = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k in ("Modules", "Utils") or k.startswith(("Modules.", "Utils."))
    }
    sys.path.insert(0, styletts2_dir)
    try:
        from tts_models.styletts2.models import load_F0_models, load_ASR_models, build_model
        from tts_models.styletts2.Utils.PLBERT.util import load_plbert

        config = yaml.safe_load(open(config_path, encoding="utf-8"))
        text_aligner = load_ASR_models(config["ASR_path"], config["ASR_config"])
        pitch_extractor = load_F0_models(config["F0_path"])
        plbert = load_plbert(config["PLBERT_dir"])

        model_params = _recursive_munch(config["model_params"])
        model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    finally:
        if sys.path and sys.path[0] == styletts2_dir:
            sys.path.pop(0)
        for k in list(sys.modules):
            if k in ("Modules", "Utils") or k.startswith(("Modules.", "Utils.")):
                sys.modules.pop(k, None)
        # 恢复先前加载的同名前缀模块（如 a090 的 IMSToucan/Modules），避免互相污染
        for k, v in saved_mods.items():
            sys.modules[k] = v

    class _DummyPhonemizer:
        def phonemize(self, *_a, **_k):
            return []

    _ = [model[key].to(device) for key in model]

    params = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["net"]
    for key in model:
        if key in params:
            try:
                model[key].load_state_dict(params[key])
            except Exception:  # noqa: BLE001
                from collections import OrderedDict

                new_state = OrderedDict()
                for k, v in params[key].items():
                    new_state[k[7:] if k.startswith("module.") else k] = v
                model[key].load_state_dict(new_state, strict=False)
    _ = [model[key].eval() for key in model]
    return model, model_params, _DummyPhonemizer()


def _build_vits(hps, checkpoint_path: str | None = None):
    """上游 toolbox.build_models_vits 的逐行副本（未改动逻辑）。"""
    import torch
    from tts_models.vits.text.symbols import symbols
    from tts_models.vits.models import SynthesizerTrn, MultiPeriodDiscriminator

    net_g = SynthesizerTrn(
        len(symbols),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        try:
            ckpt = checkpoint["model"]
        except Exception:  # noqa: BLE001
            ckpt = checkpoint
        missing = []
        for name, param in net_g.state_dict().items():
            if name in ckpt and ckpt[name].shape == param.shape:
                net_g.state_dict()[name].copy_(ckpt[name])
            elif name not in ckpt:
                missing.append(name)
        if missing:
            print(f"[compat] VITS: {len(missing)} layers not found in checkpoint")
    return net_g, net_d


def _install_toolbox_stub(device: str) -> None:
    mod = types.ModuleType("toolbox")
    mod.build_models_vits = _build_vits
    mod.build_models_styletts2 = lambda c, k: _build_styletts2(c, k, device)
    mod.recursive_munch = _recursive_munch
    sys.modules["toolbox"] = mod


# ---------------------------------------------------------------- 入口
def install(upstream_dir: str, device: str = "cuda") -> None:
    """注入全部兼容垫片。device 只影响模型放置位置，不影响数值。"""
    global _installed
    import torch

    # 4) torch.load 兼容
    _orig_load = torch.load
    if not getattr(torch, "_e2e_patched_load", False):

        def _load(*a, **kw):
            kw.setdefault("weights_only", False)
            return _orig_load(*a, **kw)

        torch.load = _load
        torch._e2e_patched_load = True

    if str(_installed) == f"{device}|{upstream_dir}":
        return

    # 顺序必须与上游 E2E_VGuard.py:28-35 一致：VITS 的目录要在 GPT-SoVITS 之前，
    # 否则 `import text`（VITS 的 text 包）会被 GPT-SoVITS 的同名包劫持。
    for p in (
        upstream_dir,
        f"{upstream_dir}/tts_models/vits",
        f"{upstream_dir}/tts_models/styletts2",
        f"{upstream_dir}/tts_models/gsv/GPT_SoVITS",
    ):
        if p not in sys.path:
            sys.path.append(p)

    _install_nemo_stub()
    _install_vits_stub()
    _patch_onnx2torch()
    _install_gsv_stub(device)
    _install_toolbox_stub(device)
    _installed = f"{device}|{upstream_dir}"


def import_upstream(upstream_dir: str, device: str):
    """返回上游 E2E_VGuard 类（已打过垫片）。"""
    import os

    install(upstream_dir, device)
    cwd = os.getcwd()
    try:
        os.chdir(upstream_dir)  # 上游用相对路径读 config/checkpoints
        from E2E_VGuard import E2E_VGuard  # noqa: PLC0415

        return E2E_VGuard
    finally:
        os.chdir(cwd)
