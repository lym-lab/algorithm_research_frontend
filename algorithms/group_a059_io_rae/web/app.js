"use strict";

const element = (id) => document.getElementById(id);
const previews = new Map();
const downloadUrls = new Map();
const state = { original: null, protected: null, package: null, carrier: null };
let audioContext;
let busy = false;

function message(id, text, error = false) {
  const target = element(id);
  target.textContent = text;
  target.classList.toggle("error", error);
}

function draw(track) {
  const canvas = track.querySelector("canvas");
  const context = canvas.getContext("2d");
  const width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
  const height = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const entry = previews.get(track.dataset.track);
  const pcm = entry?.buffer?.getChannelData(0);
  const middle = height / 2;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#354751";
  context.fillRect(0, middle, width, Math.max(1, devicePixelRatio));
  if (!pcm) return;
  const stride = Math.ceil(pcm.length / width);
  const shown = Math.ceil(pcm.length / stride);
  context.fillStyle = getComputedStyle(track).getPropertyValue("--track-color");
  for (let column = 0; column < shown; column++) {
    const begin = column * stride;
    const end = Math.min(begin + stride, pcm.length);
    let minimum = 0;
    let maximum = 0;
    for (let index = begin; index < end; index++) {
      minimum = Math.min(minimum, pcm[index]);
      maximum = Math.max(maximum, pcm[index]);
    }
    const x = Math.floor(column * width / shown);
    context.fillRect(x, middle - maximum * middle, Math.ceil(width / shown),
                     Math.max(1, (maximum - minimum) * middle));
  }
}

function preview(name, file) {
  const track = document.querySelector('[data-track="' + name + '"]');
  const player = track.querySelector("audio");
  const old = previews.get(name);
  if (old) URL.revokeObjectURL(old.url);
  previews.delete(name);
  player.removeAttribute("src");
  track.classList.toggle("ready", Boolean(file));
  if (file) {
    const entry = { url: URL.createObjectURL(file) };
    previews.set(name, entry);
    player.src = entry.url;
    try {
      audioContext ??= new AudioContext();
      file.arrayBuffer().then((data) => audioContext.decodeAudioData(data)).then((buffer) => {
        if (previews.get(name) === entry) {
          entry.buffer = buffer;
          draw(track);
        }
      }).catch(() => {});
    } catch {
      // Native audio playback is still available if waveform decoding fails.
    }
  } else {
    player.load();
  }
  draw(track);
}

function wireDownload(id, file) {
  const link = element(id);
  if (downloadUrls.has(id)) URL.revokeObjectURL(downloadUrls.get(id));
  downloadUrls.delete(id);
  link.removeAttribute("href");
  if (file) {
    const url = URL.createObjectURL(file);
    downloadUrls.set(id, url);
    link.href = url;
  }
}

function resetRecoveryResult() {
  preview("recovered", null);
  wireDownload("download-recovered", null);
  element("recover-downloads").hidden = true;
  message("integrity", "");
  message("recover-status", "");
}

function syncRecoveryMode() {
  const single = element("recover-single").checked;
  element("recover-split").hidden = single;
  element("recover-carrier").hidden = !single;
  preview("protected", single ? state.carrier : state.protected);
  resetRecoveryResult();
}

function setRecoveryInputs(wav, bundle, carrier = null) {
  state.protected = wav;
  state.package = bundle;
  state.carrier = carrier;
  element("protected-file").value = "";
  element("package-file").value = "";
  element("carrier-file").value = "";
  element("recover-single").checked = Boolean(carrier);
  element("protected-summary").textContent = wav ? "已载入 " + wav.name : "使用生成时的保护 WAV，保留原始字节。";
  element("package-summary").textContent = bundle ? "已载入 " + bundle.name : "选择与该 WAV 配对的 .apw 文件。";
  element("carrier-summary").textContent = carrier ? "已载入 " + carrier.name : "选择原样保存的单文件载体。";
  syncRecoveryMode();
}

function setSource(file) {
  state.original = file;
  element("source-summary").textContent = file ? "已载入 " + file.name : "16 位 PCM，单声道或双声道，最大 8 MiB";
  element("start").value = "";
  element("end").value = "";
  element("phrase").value = "";
  wireDownload("download-protected", null);
  wireDownload("download-package", null);
  wireDownload("download-carrier", null);
  element("download-carrier").hidden = true;
  element("protect-downloads").hidden = true;
  setRecoveryInputs(null, null);
  message("protect-status", "");
  preview("original", file);
}

async function request(url, body) {
  const response = await fetch(url, { method: "POST", body });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error || "请求失败，请检查服务状态。");
  }
  return response;
}

async function action(status, handler) {
  if (busy) return;
  busy = true;
  const controls = [...document.querySelectorAll("button:not(:disabled), input:not(:disabled)")];
  for (const control of controls) control.disabled = true;
  try {
    await handler();
  } catch (error) {
    message(status, error.message || "请求失败。", true);
  } finally {
    for (const control of controls) control.disabled = false;
    busy = false;
  }
}

async function hash(file) {
  const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

const trackObserver = new ResizeObserver((entries) => {
  for (const entry of entries) draw(entry.target);
});
for (const track of document.querySelectorAll(".track")) trackObserver.observe(track);

element("source").addEventListener("change", (event) => setSource(event.target.files[0] || null));
element("recover-single").addEventListener("change", syncRecoveryMode);
for (const [id, name, summary, hint] of [
  ["protected-file", "protected", "protected-summary", "使用生成时的保护 WAV，保留原始字节。"],
  ["package-file", "package", "package-summary", "选择与该 WAV 配对的 .apw 文件。"],
  ["carrier-file", "carrier", "carrier-summary", "选择原样保存的单文件载体。"]
]) {
  element(id).addEventListener("change", (event) => {
    const selected = event.target.files[0] || null;
    state[name] = selected;
    element(summary).textContent = selected ? "已载入 " + selected.name : hint;
    if (name !== "package") preview("protected", selected);
    resetRecoveryResult();
  });
}

element("load-demo").addEventListener("click", () => action("protect-status", async () => {
  const [wav, timing] = await Promise.all([fetch("/demo/sample.wav"), fetch("/demo/timing")]);
  if (!wav.ok || !timing.ok) throw new Error("示例载入失败。");
  element("source").value = "";
  setSource(new File([await wav.blob()], "sample.wav", { type: "audio/wav" }));
  const settings = await timing.json();
  element("start").value = settings.start;
  element("end").value = settings.end;
  message("protect-status", "已填入示例区间。输入口令后即可生成保护音频。");
}));

fetch("/api/health").then((response) => response.json()).then((settings) => {
  element("locator").hidden = !settings.locator_enabled;
}).catch(() => message("protect-status", "无法检查自动定位状态。", true));

element("locate").addEventListener("click", () => action("protect-status", async () => {
  if (!state.original) throw new Error("请先载入原始 WAV。");
  element("start").value = "";
  element("end").value = "";
  message("protect-status", "正在定位目标短语。");
  const body = new FormData();
  body.append("original", state.original);
  body.append("phrase", element("phrase").value);
  const response = await request("/api/locate", body);
  const span = await response.json();
  if (span.status !== "located") {
    throw new Error(span.status === "ambiguous" ? "发现多处候选。请试听后手动选择区间。" :
                         "没有可用的唯一定位。请试听后手动填写区间。");
  }
  element("start").value = span.start;
  element("end").value = span.end;
  message("protect-status", "已填入候选区间，请先试听核对。");
}));

element("protect-form").addEventListener("submit", (event) => {
  event.preventDefault();
  return action("protect-status", async () => {
    if (!state.original) throw new Error("请先载入原始 WAV。");
    const body = new FormData();
    body.append("original", state.original);
    body.append("start", element("start").value);
    body.append("end", element("end").value);
    body.append("password", element("protect-password").value);
    const includeCarrier = element("include-carrier").checked;
    if (includeCarrier) body.append("include_carrier", "1");
    element("protect-password").value = "";
    message("protect-status", "正在生成保护音频。");
    const response = await request("/api/protect", body);
    const files = await response.formData();
    const wav = files.get("protected");
    const bundle = files.get("package");
    const carrier = files.get("carrier");
    if (!(wav instanceof File) || !(bundle instanceof File) || (includeCarrier && !(carrier instanceof File))) {
      throw new Error("服务器返回的文件不完整。");
    }
    setRecoveryInputs(wav, bundle, carrier);
    wireDownload("download-protected", wav);
    wireDownload("download-package", bundle);
    wireDownload("download-carrier", carrier);
    element("download-carrier").hidden = !carrier;
    element("protect-downloads").hidden = false;
    message("protect-status", carrier ? "已生成可恢复 WAV 和分开保存的文件。" : "已生成。保护 WAV 和恢复包可分别下载。");
  });
});

element("recover-form").addEventListener("submit", (event) => {
  event.preventDefault();
  return action("recover-status", async () => {
    const single = element("recover-single").checked;
    if (single && !state.carrier) throw new Error("请选择单文件载体 WAV。");
    if (!single && (!state.protected || !state.package)) throw new Error("请载入配对的保护 WAV 和恢复包。");
    resetRecoveryResult();
    const body = new FormData();
    if (single) body.append("carrier", state.carrier);
    else {
      body.append("protected", state.protected);
      body.append("package", state.package);
    }
    body.append("password", element("recover-password").value);
    element("recover-password").value = "";
    message("recover-status", "正在验证并恢复音频。");
    const response = await request("/api/recover", body);
    const restored = await response.blob();
    preview("recovered", restored);
    wireDownload("download-recovered", restored);
    element("recover-downloads").hidden = false;
    message("recover-status", "已通过认证并恢复 WAV。");
    if (state.original && crypto.subtle) {
      const [originalHash, restoredHash] = await Promise.all([hash(state.original), hash(restored)]);
      const match = originalHash === restoredHash;
      message("integrity", match ? "原始与恢复 WAV 的 SHA-256 一致" :
                                  "恢复文件与当前加载的原始 WAV 不同", !match);
    } else {
      message("integrity", "恢复 WAV 已通过认证。");
    }
  });
});
