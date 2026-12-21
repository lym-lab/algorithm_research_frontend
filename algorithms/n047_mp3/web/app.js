const byId = (id) => document.getElementById(id);

const messages = {
  intact: "检测结论：登记后的 MPEG 音频完整",
  changed: "检测结论：登记后的 MPEG 音频已变化",
  unverified: "检测结论：无法验证",
};

const reasons = {
  missing_registration: "缺少本实验登记信息。原始 MP3 或转码后丢失登记的 MP3 均可能出现此结果。",
  registration_authentication_failed: "登记信息认证失败。请检查是否使用同一实例密钥。",
};

let previewUrl;

function bindSubmit(id, success) {
  const form = byId(id);
  const status = byId(`${id}-status`);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = form.elements.audio.files[0];
    if (!file) return;
    const button = form.querySelector("button");
    button.disabled = true;
    status.textContent = "处理中…";
    try {
      const response = await fetch(`/api/${id}`, {
        method: "POST",
        headers: { "Content-Type": "audio/mpeg" },
        body: file,
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || `请求失败（HTTP ${response.status}）`);
      }
      await success(response, status);
    } catch (error) {
      status.textContent = error.message;
      byId(id === "protect" ? "protected-output" : "detection-output").hidden = true;
    } finally {
      button.disabled = false;
    }
  });
}

bindSubmit("protect", async (response, status) => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(await response.blob());
  byId("preview").src = previewUrl;
  byId("download").href = previewUrl;
  byId("protected-output").hidden = false;
  const total = response.headers.get("X-N047-Frames");
  const marked = response.headers.get("X-N047-Watermarked-Frames");
  status.textContent = `已在 ${marked} / ${total} 帧中嵌入水印。`;
});

bindSubmit("detect", async (response, status) => {
  const result = await response.json();
  status.textContent = [messages[result.status], reasons[result.reason]].filter(Boolean).join("。");
  const metrics = byId("metrics");
  const timeline = byId("timeline");
  const intervals = byId("intervals");
  metrics.replaceChildren();
  timeline.replaceChildren();
  intervals.replaceChildren();
  const values = [
    ["音频帧数", result.frames],
    ["时长", `${result.duration_s.toFixed(2)} s`],
    ["已比较水印的帧数", result.frames_verified],
    ["水印 BER", result.watermark_ber == null ? null : `${(result.watermark_ber * 100).toFixed(2)}%`],
    ["疑似帧数", result.suspect_frames],
  ];
  for (const [label, value] of values) {
    if (value == null) continue;
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    metrics.append(dt, dd);
  }
  for (const interval of result.intervals) {
    const bar = document.createElement("span");
    bar.style.left = `${interval.start_s * 100 / result.duration_s}%`;
    bar.style.width = `${(interval.end_s - interval.start_s) * 100 / result.duration_s}%`;
    timeline.append(bar);
    const item = document.createElement("li");
    item.textContent = `${interval.start_s.toFixed(3)}–${interval.end_s.toFixed(3)} s`;
    intervals.append(item);
  }
  timeline.hidden = result.intervals.length === 0;
  byId("detection-output").hidden = false;
});

async function loadCases() {
  try {
    const response = await fetch("/results/summary.json");
    if (!response.ok) throw new Error();
    const { metrics, cases } = await response.json();
    byId("case-status").textContent = `${cases.length} 次实际检测，已登记编辑与原样对照的准确率为 ${(100 * metrics.accuracy).toFixed(1)}%。`;
    const lost = cases.filter((row) => row.scenario === "reencode_96k_without_tag" && row.status === "unverified").length;
    byId("case-analysis").textContent = `${lost} 次无登记重编码返回无法验证。图中比较局部替换的已知区间与疑似区间。`;
    byId("case-output").hidden = false;
  } catch {
    byId("case-status").textContent = "暂无已保存的实验记录。";
  }
}

loadCases();
