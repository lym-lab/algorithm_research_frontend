// A045 · 生成 public/samples/<method_id>/ 下的演示素材（每个方法一个目录）
//
// 原始音频是 LibriSpeech dev-clean 的真实英文语音（utterance 7850-286674-0003，
// OpenSLR SLR12，CC BY 4.0），取自算法仓库 formal30 的 test positives；原始 FLAC
// 解码为 16 kHz 单声道 float WAV 后，经 libsndfile 写为 PCM_16（样本本身位于
// 16-bit 量化格点，转码解码最大误差 0）。本仓库只分发这份转码后的 WAV，并在每个
// 方法目录的 provenance.json 记录完整出处与哈希。
//
// 脚本不再合成音频：读取已提交的 public/samples/audio_seal/input.wav，先校验 SHA-256
// 与 LibriSpeech 源一致，再对 5 个方法调用正在运行的真实算法服务生成输出，写入
// public/samples/<method_id>/{input.wav,output.wav,provenance.json}。
// 脚本会拒绝 stub 模式，并把服务返回的原始分数、SNR、耗时与文件哈希写入 provenance.json。
//
//   .venv/bin/python -m backend --host 127.0.0.1 --port 8100      # 先起后端
//   A045_SERVICE_URL=http://127.0.0.1:8100/process npm run a045:samples
//
// 采样率 16 kHz、单声道、6.22 s：与后端 settings.SR / MAX_SECONDS 以及阶段 2/3 全部
// 离线测量保持同一口径。

import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const SERVICE = (process.env.A045_SERVICE_URL || 'http://127.0.0.1:8100/process');
const OUT = new URL('../public/samples/', import.meta.url);
const MASTER_INPUT = new URL('audio_seal/input.wav', OUT);

const SOURCE = {
  corpus: 'LibriSpeech dev-clean (OpenSLR SLR12)',
  license: 'CC BY 4.0',
  license_url: 'https://www.openslr.org/12/',
  citation: 'Panayotov, Chen, Povey, Khudanpur, LibriSpeech: An ASR corpus based on public domain audio books, ICASSP 2015',
  utterance_id: '7850-286674-0003',
  speaker_id: 7850,
  speaker_name: 'Jill Engle',
  gender: 'F',
  transcript: 'THEY ALWAYS ATE PLAIN FOOD AND PLENTY OF IT AND THEY NEVER ATE BETWEEN MEALS',
  source_wav: 'A045-reproduction/data/bench/test/7850-286674-0003.wav',
  source_wav_sha256: 'b622269d1bfbae831d51f38b8c2ab0955748721db43df8528846241f69745a2f',
  source_format: '16 kHz 单声道 float WAV（LibriSpeech FLAC 解码），6.22 s，398,160 B',
  transcode: '经 libsndfile 写为 PCM_16；源 float 样本位于 16-bit 量化格点，解码回 float 最大误差 0，无削波（峰值约 0.403）',
  sample_rate: 16000,
  channels: 1,
  seconds: 6.22,
  frames: 99520,
  bytes: 199084,
  sha256: '483b5583caf722f0b30de339a56c5e76f4ba0c3beac3dd444eccbdec558f2c9c',
};

const sha256 = (buffer) => createHash('sha256').update(buffer).digest('hex');

const CASES = [
  { id: 'audio_seal', label: 'AudioSeal 单路水印', parameters: {} },
  { id: 'perth', label: 'PerTh 单路水印', parameters: {} },
  { id: 'parallel_ap', label: 'Parallel A+P 直接叠加', parameters: {} },
  { id: 'masknet_at_p', label: '历史 MaskNet 自适应路由', parameters: {} },
  { id: 'patfm', label: 'PA-TFM 时频复用（本项目实现）', parameters: { rho: 0.5 } },
];

async function runMethod(service, methodId, parameters, wav, name) {
  const body = new FormData();
  body.append('audio', new Blob([wav], { type: 'audio/wav' }), name);
  body.append('method_id', methodId);
  body.append('parameters', JSON.stringify(parameters));
  const response = await fetch(service, { method: 'POST', body });
  if (!response.ok) throw new Error(`${methodId}: HTTP ${response.status} ${await response.text()}`);
  return response.json();
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`结果文件下载失败 ${url}: HTTP ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
}

async function main() {
  const healthResponse = await fetch(new URL('/healthz', SERVICE).href);
  if (!healthResponse.ok) throw new Error(`算法服务不可访问：${SERVICE}`);
  const health = await healthResponse.json();
  if (health.pipeline_mode !== 'real') {
    throw new Error(`拒绝生成演示素材：服务当前为 ${health.pipeline_mode} 模式，样例必须是真实推理产物。`);
  }

  const original = await readFile(MASTER_INPUT);
  if (original.length !== SOURCE.bytes || sha256(original) !== SOURCE.sha256) {
    throw new Error(`audio_seal/input.wav 与登记的 LibriSpeech 样例不一致（bytes=${original.length}，sha256=${sha256(original)}）。`
      + '请先从 A045-reproduction/data/bench/test/7850-286674-0003.wav 转码恢复 input.wav。');
  }
  console.log(`input.wav  ${original.length} B  ${SOURCE.sha256.slice(0, 12)}  LibriSpeech ${SOURCE.utterance_id}`);

  for (const item of CASES) {
    const dir = new URL(`${item.id}/`, OUT);
    await mkdir(dir, { recursive: true });
    await writeFile(new URL('input.wav', dir), original);

    const result = await runMethod(SERVICE, item.id, item.parameters, original, 'a045_input.wav');
    const jsonArtifact = result.artifacts.find((artifact) => artifact.kind === 'json');
    const audioArtifact = result.artifacts.find((artifact) => artifact.kind === 'audio');
    if (!jsonArtifact || !audioArtifact) throw new Error(`${item.id}: 返回的 artifacts 不完整`);
    const report = await (await fetch(jsonArtifact.url)).json();
    if (report.pipeline_mode !== 'real') throw new Error(`${item.id}: 服务端自报不是 real 模式`);
    const wav = await download(audioArtifact.url);
    await writeFile(new URL('output.wav', dir), wav);

    const provenance = {
      schema_version: '1.1',
      purpose: `A045 前端 ${item.id} 方法的演示素材；原始音频为 LibriSpeech dev-clean 真实语音（CC BY 4.0）的 PCM_16 转码副本，水印结果由真实模型推理产生。`,
      created_utc_iso: new Date().toISOString(),
      service: { url: SERVICE, pipeline_mode: health.pipeline_mode, service_version: health.service_version },
      source: SOURCE,
      caliber: {
        thresholds_used: false,
        rates_reported: false,
        note: '本文件只记录检测器原始连续分数与同请求的对照列；未使用任何阈值，未给出“检出率”。PerTh 一列为生成器自带解码器的代理分数，历史 MaskNet 权重不等于论文最终版本，PA-TFM 为本项目实现。',
      },
      files: [
        { role: 'input', file: 'input.wav', bytes: original.length, sha256: SOURCE.sha256 },
        { role: 'output', file: 'output.wav', bytes: wav.length, sha256: sha256(wav) },
      ],
      result: {
        method: item.id,
        title: item.label,
        parameters: item.parameters,
        task_id: report.task_id,
        service_message: result.message,
        selected_column: report.method.selected_column,
        scores: {
          clean: { A: report.scores.controls.clean.A, P: report.scores.controls.clean.P },
          selected: { A: report.scores.selected.A, P: report.scores.selected.P },
        },
        objective: { snr_db: report.objective.snr_db, clip_fraction: report.objective.clip_fraction },
        timings_seconds: report.timings_seconds,
        memory_mb: report.memory_mb,
        weights_sha256: report.provenance.weights_sha256,
      },
    };
    await writeFile(new URL('provenance.json', dir), `${JSON.stringify(provenance, null, 2)}\n`);

    const selected = report.scores.selected;
    const clean = report.scores.controls.clean;
    console.log(`${item.id.padEnd(13)} output.wav  snr=${report.objective.snr_db.toFixed(2)} dB  `
      + `clean(A=${clean.A.toFixed(4)},P=${clean.P.toFixed(4)}) -> `
      + `(A=${selected.A.toFixed(4)},P=${selected.P.toFixed(4)})  sha=${sha256(wav).slice(0, 12)}`);
  }

  console.log(`\nwrote ${CASES.length} method directories under ${fileURLToPath(OUT)}  (input.wav + output.wav + provenance.json each)`);
}

await main();
