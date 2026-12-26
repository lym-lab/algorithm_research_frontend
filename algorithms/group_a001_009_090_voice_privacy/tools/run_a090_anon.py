"""运行 a090 的匿名化 pipeline（先安装 ASR shim，再执行仓库的 run_anonymization.py）。

用法：
    /opt/e2e-a090-venv/bin/python tools/run_a090_anon.py --config anon_ims_sttts_vpc.yaml
"""
import os
import runpy
import sys

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# 15 GB 内存：让 glibc 及时把释放的堆还给系统，避免 whisper/Toucan 交替时 OOM
os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "100000000")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import tools.a090_asr_shim as shim  # noqa: E402

shim.install()

# 上游 ims_asr.py / ims_prosody_extraction.py 在 import 时会调用 torch.set_num_threads(1)，
# 这里强制恢复多线程，否则 8 vCPU 服务器只能吃满 1 核导致 5-6x 降速
import torch as _torch  # noqa: E402

_n_th = int(os.environ.get("A090_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8")))
if _n_th > 0:
    _torch.set_num_threads(_n_th)
    print(f"[a090] torch.set_num_threads({_n_th})", flush=True)

if os.environ.get("A090_SKIP_ASR") == "1":
    # 阶段 2：文本已由 a090_precompute_asr.py 算好，这里不创建 ASR 模型（省 4–6 GB 内存）
    from anonymization.modules.text import speech_recognition as _sr

    class _StubASR:
        output = "text"
        suppress_tokens = []
        lang = None
        cs_languages = None
        fallback_lang = "en"
        utt_start_token = ""
        utt_end_token = ""

        def recognize_speech_of_dataset(self, *a, **k):
            raise RuntimeError("ASR disabled (A090_SKIP_ASR=1)")

        def recognize_speech_of_audio(self, *a, **k):
            raise RuntimeError("ASR disabled (A090_SKIP_ASR=1)")

    _sr.SpeechRecognition._create_model_instance = lambda self, hparams, device: _StubASR()
    print("[a090] ASR disabled (precomputed texts)")

argv = sys.argv[1:]
if "--config" not in argv:
    argv = ["--config", "anon_ims_sttts_vpc.yaml"] + argv
sys.argv = [os.path.join(REPO, "run_anonymization.py")] + argv
runpy.run_path(os.path.join(REPO, "run_anonymization.py"), run_name="__main__")
