# Windows stage 3 integration validation

> **历史记录（第三阶段Windows）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../README.md)、[最终复现指南](FINAL_REPRODUCTION.md) 和[最终评估](research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

Integrated on 2026-12-18 into feature/baseline-system-B of Wuhanyu405/algorithm_research_frontend, based on bc0f3995608f42b1b225e087f8062287e32376b7.

Stage 3 archive SHA256: a9f3a05b947e3458d0ed991edcff64126c4feef5c2c94ca26140ed756114aaa8. Stage 2 preserved separately. Archive CRC verified. Original algorithms and member A interface unchanged.

Windows Python 3.13.9 in an isolated environment; Node 22.24.0; pnpm 10.12.4; FFmpeg 9.1. Dependency versions are recorded in algorithms/group_a046_discretewm/requirements-windows-lock.txt. No changes to upstream React source, package.json or pnpm-lock.yaml.

Run run_tests.bat: 32 Python tests executed, 31 passed, 1 optional PESQ test skipped, zero failures. Frontend: 6 tests passed. Vite 6.4.3 production build passed (1589 modules).

Actual Waitress HTTP and browser checks on the public real-speech input.wav:

| Condition | Actual result |
| --- | --- |
| 8-bit clean | 10100101, valid=true; downloaded, uploaded again and independently extracted |
| 32-bit clean | 00000000101001011111000011000011, valid=true; independent process verified |
| 20 dB noise, seed 46 | recovered; candidate BER=0 |
| 64 kbps MP3 | payload_failed; candidate BER=0.25, erasure rate=0.75 |
| Crop first 100 ms | payload_failed; candidate BER=0.5, erasure rate=0.625 |
| Unmarked original | valid=false |
| Too-short input | HTTP 400 with capacity explanation |
| Missing member A model | HTTP 503; health reports unavailable, no fallback |
| Upload >5 MiB | HTTP 413 |

Noise/MP3/crop all returned real original/marked/distorted WAV and JSON artifacts. Browser clicks verified 8/32-bit embedding, playback control, WAV download/reupload/extraction and all three attacks. Playback control was exercised; subjective listening quality was not scored.

PESQ 0.0.4 has no matching cp313 Windows binary distribution in the configured registry (pip --only-binary=:all:); it remains optional. No Python 3.12 environment was added because the basic system works. Matplotlib and scikit-learn installed. PyTorch/WavMark neural comparison dependencies and weights were not installed for this baseline integration; neural inference was outside this historical integration test; see the current README for later results. Do not report this as a full DiscreteWM paper reproduction.

Local corpora, large CSVs, checkpoints, environments and caches are excluded by .gitignore. Public demonstration audio, source/license notes and experiment summaries remain versioned. Local evidence/report/screenshots are outside the repository.
