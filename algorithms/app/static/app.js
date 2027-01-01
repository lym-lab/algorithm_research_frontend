const state = {
  methods: [],
  selectedId: null,
  protectFile: null,
  verifyFile: null,
  lastResult: null,
  audioCtx: null,
};

const $ = (sel) => document.querySelector(sel);
const methodList = $("#method-list");
const paramFields = $("#param-fields");
const protectBtn = $("#protect-btn");
const protectState = $("#protect-state");
const resultCard = $("#result-card");
const resultBody = $("#result-body");
const simulatedBadge = $("#simulated-badge");
const verifyBtn = $("#verify-btn");
const verifyState = $("#verify-state");
const verifyResult = $("#verify-result");
const dropzone = $("#dropzone");
const fileInput = $("#file-input");
const fileMeta = $("#file-meta");

function fmtSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1024 / 1024).toFixed(2) + " MB";
}

function setState(el, text, isError = false) {
  el.textContent = text || "";
  el.classList.toggle("error", Boolean(isError));
}

function currentMethod() {
  return state.methods.find((m) => m.id === state.selectedId) || null;
}

async function init() {
  wireEvents();
  try {
    const res = await fetch("/api/methods");
    const data = await res.json();
    state.methods = data.methods || [];
    const badge = $("#device-badge");
    badge.classList.add("online");
    $("#device-text").textContent = data.device || "未知设备";
    renderMethodList();
    const preferred = state.methods.find((m) => m.status === "ready") || state.methods[0];
    if (preferred) selectMethod(preferred.id);
    await restoreJob();
  } catch (err) {
    $("#device-badge").classList.add("offline");
    $("#device-text").textContent = "服务不可用";
    methodList.textContent = "无法连接后端：" + err.message;
  }
}

async function restoreJob() {
  const params = new URLSearchParams(location.search);
  const methodParam = params.get("method");
  if (methodParam && state.methods.some((m) => m.id === methodParam)) {
    selectMethod(methodParam);
  }
  if (params.get("tab") === "verify") {
    document.querySelector('.tab[data-tab="verify"]').click();
  }
  const job = params.get("job");
  if (!job) return;
  try {
    const res = await fetch("/api/jobs/" + encodeURIComponent(job));
    if (!res.ok) return;
    const data = await res.json();
    if (data.method) selectMethod(data.method);
    state.lastResult = data;
    renderResult(data);
    $("#verify-job").value = data.job_id || job;
    refreshVerify();
  } catch (err) {
    /* ignore malformed deep links */
  }
}

function renderMethodList() {
  methodList.innerHTML = "";
  for (const m of state.methods) {
    const btn = document.createElement("button");
    btn.className = "method-card";
    btn.dataset.id = m.id;
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("strong");
    name.textContent = m.name;
    const chip = document.createElement("span");
    if (m.model_present === false) {
      chip.className = "chip bad";
      chip.textContent = "缺少权重";
    } else {
      chip.className = "chip " + (m.status === "ready" ? "ok" : "warn");
      chip.textContent = m.status === "ready" ? "可用" : "待接入";
    }
    row.append(name, chip);
    const sub = document.createElement("p");
    sub.textContent = m.subtitle;
    btn.append(row, sub);
    btn.addEventListener("click", () => selectMethod(m.id));
    methodList.appendChild(btn);
  }
}

function selectMethod(id) {
  state.selectedId = id;
  const method = currentMethod();
  if (!method) return;
  document.querySelectorAll(".method-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.id === id);
  });
  $("#method-name").textContent = method.name;
  $("#method-subtitle").textContent = method.subtitle;
  $("#method-desc").textContent = method.description;

  const status = $("#method-status");
  if (method.model_present === false) {
    status.className = "chip bad";
    status.textContent = "缺少权重";
  } else {
    status.className = "chip " + (method.status === "ready" ? "ok" : "warn");
    status.textContent = method.status === "ready" ? "可用" : "待接入";
  }

  const verifyHints = {
    melshield: "使用任务内保存的原始 Mel 做非盲解码",
    pop: "重新计算代理 Mel 重构损失，判断扰动是否仍在",
    aware: "用任务内保存的检测器做盲检测，无需原始音频",
  };
  const verifyHint = $("#verify-hint");
  if (verifyHint) verifyHint.textContent = verifyHints[method.id] || "";

  renderParams(method);
  refreshProtectButton();
  setState(protectState, "");
  renderResult(null);

  state.verifyFile = null;
  $("#verify-file").value = "";
  $("#verify-job").value = "";
  verifyResult.hidden = true;
  verifyResult.innerHTML = "";
  setState(verifyState, "");
  refreshVerify();
}

function renderParams(method) {
  paramFields.innerHTML = "";
  $("#params-hint").textContent = method.model_present === false
    ? (method.weight_missing || "缺少权重，请按 WEIGHTS.md 放置后重启服务")
    : (method.status === "ready" ? "" : "该方法尚未接入推理，参数仅演示");
  for (const field of method.fields || []) {
    const wrap = document.createElement("label");
    wrap.className = "field";
    wrap.dataset.name = field.name;
    const label = document.createElement("span");
    label.textContent = field.label;
    wrap.appendChild(label);

    if (field.type === "range") {
      const row = document.createElement("div");
      row.className = "range-row";
      const input = document.createElement("input");
      input.type = "range";
      input.min = field.min;
      input.max = field.max;
      input.step = field.step || 0.001;
      input.value = field.default;
      const out = document.createElement("span");
      out.className = "range-value";
      out.textContent = field.default;
      input.addEventListener("input", () => { out.textContent = input.value; });
      row.append(input, out);
      wrap.appendChild(row);
    } else {
      const input = document.createElement("input");
      input.type = field.type === "number" ? "number" : "text";
      input.value = field.default ?? "";
      if (field.min !== undefined) input.min = field.min;
      if (field.max !== undefined) input.max = field.max;
      if (field.step !== undefined) input.step = field.step;
      if (field.placeholder) input.placeholder = field.placeholder;
      if (field.type === "text") input.style.fontFamily = "var(--mono)";
      wrap.appendChild(input);
    }
    if (field.help) {
      const help = document.createElement("span");
      help.className = "help";
      help.textContent = field.help;
      wrap.appendChild(help);
    }
    paramFields.appendChild(wrap);
  }
}

function readParams() {
  const params = {};
  for (const field of paramFields.querySelectorAll(".field")) {
    const name = field.dataset.name;
    const input = field.querySelector("input");
    if (!input) continue;
    params[name] = input.type === "number" || input.type === "range" ? Number(input.value) : input.value.trim();
  }
  return params;
}

function wireEvents() {
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) setProtectFile(fileInput.files[0]);
  });
  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); })
  );
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      setProtectFile(e.dataTransfer.files[0]);
    }
  });

  protectBtn.addEventListener("click", protect);
  verifyBtn.addEventListener("click", verify);

  $("#verify-file").addEventListener("change", (e) => {
    state.verifyFile = e.target.files[0] || null;
    refreshVerify();
  });
  $("#verify-job").addEventListener("input", refreshVerify);

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
      const isProtect = tab.dataset.tab === "protect";
      $("#tab-protect").hidden = !isProtect;
      $("#tab-verify").hidden = isProtect;
    });
  });
}

function setProtectFile(file) {
  state.protectFile = file;
  fileMeta.hidden = false;
  fileMeta.innerHTML = "";
  for (const [label, value] of [["文件", file.name], ["大小", fmtSize(file.size)], ["类型", file.type || "未知"]]) {
    const item = document.createElement("span");
    const strong = document.createElement("strong");
    strong.textContent = label + "：";
    item.append(strong, document.createTextNode(value));
    fileMeta.appendChild(item);
  }
  refreshProtectButton();
}

function currentMissingWeight() {
  const method = currentMethod();
  if (!method || method.model_present !== false) return "";
  return method.weight_missing || "缺少权重，请按 WEIGHTS.md 放置后重启服务";
}

function refreshProtectButton() {
  protectBtn.disabled = !state.protectFile || !!currentMissingWeight();
}

function refreshVerify() {
  const job = $("#verify-job").value.trim();
  verifyBtn.disabled = !(state.verifyFile && job);
}

async function protect() {
  if (!state.protectFile) return;
  const missing = currentMissingWeight();
  if (missing) {
    setState(protectState, missing, true);
    return;
  }
  protectBtn.disabled = true;
  setState(protectState, state.selectedId === "melshield"
    ? "正在嵌入并合成语音，10 秒音频约需 7 秒…"
    : "正在优化扰动，10 秒音频约需 5–15 秒…");
  const form = new FormData();
  form.append("file", state.protectFile);
  form.append("method", state.selectedId);
  form.append("params", JSON.stringify(readParams()));
  try {
    const res = await fetch("/api/protect", { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || ("请求失败：" + res.status));
    state.lastResult = data;
    renderResult(data);
    $("#verify-job").value = data.job_id || "";
    setState(protectState, "完成，用时 " + (data.elapsed_s ?? "—") + " 秒");
    refreshVerify();
  } catch (err) {
    setState(protectState, err.message, true);
  } finally {
    refreshProtectButton();
  }
}

function bitRow(title, bits, expected) {
  const block = document.createElement("div");
  block.className = "bit-block";
  const h = document.createElement("h4");
  h.textContent = title;
  const row = document.createElement("div");
  row.className = "bits";
  for (let i = 0; i < bits.length; i++) {
    const span = document.createElement("span");
    span.className = "bit";
    span.textContent = bits[i];
    if (expected && i < expected.length) {
      span.classList.add(bits[i] === expected[i] ? "ok" : "bad");
    }
    row.appendChild(span);
  }
  block.append(h, row);
  return block;
}

function metric(label, value, extra) {
  const box = document.createElement("div");
  box.className = "metric";
  const l = document.createElement("span");
  l.textContent = label;
  const v = document.createElement("strong");
  v.textContent = value;
  box.append(l, v);
  if (extra) {
    const s = document.createElement("small");
    s.textContent = extra;
    box.appendChild(s);
  }
  return box;
}

function waveBlock(title, url) {
  const wrap = document.createElement("div");
  wrap.className = "wave";
  const head = document.createElement("header");
  const t = document.createElement("span");
  t.textContent = title;
  const info = document.createElement("span");
  info.textContent = "加载中…";
  head.append(t, info);
  const canvas = document.createElement("canvas");
  wrap.append(head, canvas);
  drawWave(canvas, url, info);
  return wrap;
}

function parseWav(buffer) {
  const dv = new DataView(buffer);
  if (dv.byteLength < 44 || dv.getUint32(0, true) !== 0x46464952) throw new Error("not riff");
  let offset = 12;
  let fmt = null;
  let data = null;
  while (offset + 8 <= dv.byteLength) {
    const id = dv.getUint32(offset, true);
    const size = dv.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === 0x20746d66) {
      fmt = {
        format: dv.getUint16(body, true),
        channels: dv.getUint16(body + 2, true),
        sampleRate: dv.getUint32(body + 4, true),
        bits: dv.getUint16(body + 14, true),
      };
    } else if (id === 0x61746164) {
      data = { offset: body, size: Math.min(size, dv.byteLength - body) };
    }
    offset = body + size + (size % 2);
  }
  if (!fmt || !data || fmt.format !== 1 || fmt.bits !== 16) throw new Error("unsupported wav");
  const frames = Math.floor(data.size / 2 / fmt.channels);
  const samples = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < fmt.channels; c++) {
      sum += dv.getInt16(data.offset + (i * fmt.channels + c) * 2, true);
    }
    samples[i] = sum / fmt.channels / 32768;
  }
  return { samples, sampleRate: fmt.sampleRate, duration: frames / fmt.sampleRate };
}

async function decodeAudio(url, buffer) {
  try {
    return parseWav(buffer);
  } catch (err) {
    if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const audio = await state.audioCtx.decodeAudioData(buffer);
    return { samples: audio.getChannelData(0), sampleRate: audio.sampleRate, duration: audio.duration };
  }
}

async function drawWave(canvas, url, infoEl) {
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error("音频不可用");
    const buffer = await res.arrayBuffer();
    const audio = await decodeAudio(url, buffer);
    const data = audio.samples;
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(canvas.clientWidth, 320);
    const height = 84;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const mid = height / 2;
    ctx.strokeStyle = "#e2e6ec";
    ctx.beginPath();
    ctx.moveTo(0, mid + 0.5);
    ctx.lineTo(width, mid + 0.5);
    ctx.stroke();

    const bucket = Math.floor(data.length / width) || 1;
    ctx.fillStyle = "#0d7a6f";
    for (let x = 0; x < width; x++) {
      let min = 1, max = -1;
      const start = x * bucket;
      for (let i = 0; i < bucket; i++) {
        const v = data[start + i] || 0;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const top = mid - max * (mid - 2);
      const bottom = mid - min * (mid - 2);
      ctx.fillRect(x, top, 1, Math.max(1, bottom - top));
    }
    infoEl.textContent = audio.duration.toFixed(2) + " s · " + audio.sampleRate + " Hz";
  } catch (err) {
    infoEl.textContent = "无法解码";
  }
}

function renderResult(data) {
  if (!data) {
    resultCard.hidden = true;
    resultBody.innerHTML = "";
    return;
  }
  resultCard.hidden = false;
  simulatedBadge.hidden = !data.simulated;
  resultBody.innerHTML = "";

  if (data.simulated) {
    const notice = document.createElement("div");
    notice.className = "notice";
    notice.textContent = data.notes || "该方法推理尚未接入，结果为界面演示数据。";
    resultBody.appendChild(notice);
  }

  if (data.bits_expected) {
    resultBody.appendChild(bitRow("期望载荷", data.bits_expected));
    if (data.bits_decoded) {
      resultBody.appendChild(bitRow("解码载荷", data.bits_decoded, data.bits_expected));
    }
  } else if (!data.simulated) {
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = "该方法不携带比特载荷。";
    resultBody.appendChild(p);
  }

  const metrics = document.createElement("div");
  metrics.className = "metrics";
  const errs = data.bit_errors;
  const total = (data.bits_expected || "").length;
  if (errs !== null && errs !== undefined) {
    metrics.appendChild(metric("比特错误", errs + " / " + total, total ? "BER " + ((errs / total) * 100).toFixed(1) + "%" : ""));
  }
  const m = data.metrics || {};
  if (m.pesq !== null && m.pesq !== undefined) {
    metrics.appendChild(metric("PESQ-WB", m.pesq.toFixed ? m.pesq.toFixed(3) : m.pesq, m.reference || ""));
  }
  if (m.stoi !== null && m.stoi !== undefined) {
    metrics.appendChild(metric("STOI", m.stoi.toFixed ? m.stoi.toFixed(4) : m.stoi, "可懂度"));
  }
  if (data.elapsed_s !== undefined && !data.simulated) metrics.appendChild(metric("耗时", data.elapsed_s + " s", data.duration_s ? data.duration_s + " s 音频" : ""));
  if (Array.isArray(data.extra)) {
    for (const item of data.extra) {
      if (item && item.label !== undefined && item.value !== undefined) metrics.appendChild(metric(item.label, item.value));
    }
  }
  if (metrics.children.length) resultBody.appendChild(metrics);

  if (data.audio) {
    const waves = document.createElement("div");
    waves.className = "waves";
    waves.append(
      waveBlock("原始音频", data.audio.original),
      waveBlock("受保护音频", data.audio.watermarked)
    );
    resultBody.appendChild(waves);

    const downloads = document.createElement("div");
    downloads.className = "downloads";
    for (const [label, key] of [["下载原始音频", "original"], ["下载受保护音频", "watermarked"]]) {
      const a = document.createElement("a");
      a.href = data.audio[key] + "?download=1";
      a.textContent = label;
      a.setAttribute("download", "");
      downloads.appendChild(a);
    }
    resultBody.appendChild(downloads);
  }

  if (data.notes && !data.simulated) {
    const note = document.createElement("p");
    note.className = "hint";
    note.style.marginTop = "12px";
    note.textContent = data.notes;
    resultBody.appendChild(note);
  }
}

async function verify() {
  const job = $("#verify-job").value.trim();
  if (!state.verifyFile || !job) return;
  verifyBtn.disabled = true;
  setState(verifyState, "正在解码…");
  verifyResult.hidden = true;
  const form = new FormData();
  form.append("file", state.verifyFile);
  form.append("job_id", job);
  try {
    const res = await fetch("/api/verify", { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || ("请求失败：" + res.status));
    setState(verifyState, "完成");
    renderVerify(data);
  } catch (err) {
    setState(verifyState, err.message, true);
  } finally {
    verifyBtn.disabled = false;
  }
}

function renderVerify(data) {
  verifyResult.hidden = false;
  verifyResult.innerHTML = "";
  if (data.simulated) {
    const notice = document.createElement("div");
    notice.className = "notice";
    notice.textContent = data.notes || "该方法验证尚未接入，结果为界面演示数据。";
    verifyResult.appendChild(notice);
  }
  if (data.bits_expected) {
    verifyResult.appendChild(bitRow("原始载荷", data.bits_expected));
    verifyResult.appendChild(bitRow("恢复载荷", data.bits_decoded, data.bits_expected));
    const box = document.createElement("div");
    box.className = "metrics";
    const total = data.bits_expected.length;
    box.appendChild(metric("比特错误", data.bit_errors + " / " + total,
      "BER " + ((data.bit_errors / total) * 100).toFixed(1) + "%"));
    verifyResult.appendChild(box);
  }
  if (Array.isArray(data.extra) && data.extra.length) {
    const box = document.createElement("div");
    box.className = "metrics";
    for (const item of data.extra) {
      if (item && item.label !== undefined && item.value !== undefined) box.appendChild(metric(item.label, item.value));
    }
    verifyResult.appendChild(box);
  }
  if (data.notes && !data.simulated) {
    const note = document.createElement("p");
    note.className = "hint";
    note.textContent = data.notes;
    verifyResult.appendChild(note);
  }
}

init();