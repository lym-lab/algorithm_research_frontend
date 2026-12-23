# A045 网页方法名称、权重来源与算法身份审计

- 日期：2026-11-27
- 范围：`<本仓库根目录>/public/methods/`、`dist/methods/`、`backend/settings.py`、`backend/caliber.py`、`backend/pipeline.py`
- 目的：确保网页展示的方法名称、权重来源、算法身份和实验结论一致；不把诊断分支写成成功复现，不把独立实现写成论文官方方法。
- 结论：发现并修正 1 处身份标注问题（`audio_seal` 实际为 A_T 适配权重，原页面仅写“A 路”）；其余四方法标注基本正确。**未改算法、未改权重、未重跑分数、未覆盖历史结果。**

---

## 1. 当前网页方法总表

| 平台 ID | 页面标题 | 实际权重/实现 | 算法身份 | 结论标签 | 判定 |
|---|---|---|---|---|---|
| `audio_seal` | AudioSeal 单路神经水印 | `weights/generator.pt` + `weights/detector.pt`（step-600 适配，A_T），残差功率限制在官方基座以内 | 适配 AudioSeal，**不是官方基座 A** | 原始分数；无阈值；N=1 | 已修正文案 |
| `perth` | PerTh 隐式音频水印 | `resemble-perth 1.0.1` 生成器 + 解码器置信度 | P 分支 proxy，**不是独立检测器** | 原始代理分数；无阈值；N=1 | 正确 |
| `parallel_ap` | Parallel A+P 直接叠加 | `x + δ_A_T + δ_P`（页面用 A_T；离线基准另有官方 A 版） | 论文 Eq.1 直接并联基线 | 原始分数；无阈值；N=1 | 正确，需注意 A_T |
| `masknet_at_p` | 历史 MaskNet 自适应路由 | `weights/masknet.pt`（`v0.2.0-latent600` 历史权重） | 历史 `MaskNet_AT_P`，**不是论文 MaskNet(A,P)** | 历史权重诊断；近恒等；N=1 | 正确 |
| `patfm` | PA-TFM 时频掩码复用（本项目实现） | `scripts/patfm.py`，Eq.4 结构 + 自设常数 | 本项目独立实现，**不是论文 PA-TFM 数值** | 独立实现诊断；默认检测失败；N=1 | 正确 |
| `image_watermark` | 图像可见水印 | 浏览器端文字绘制 | 平台示例，非论文方法 | 流程样例 | 正确 |
| `audio_marker` | 音频可听标记 | 浏览器端叠加提示音 | 平台示例，非隐写/水印算法 | 流程样例 | 正确 |

---

## 2. 发现的问题与修正

### 2.1 `audio_seal` 把 A_T 写成了 A

**问题**：`backend/pipeline.py` 的 `audio_seal` 路径使用 `self.adapted_gen`（`weights/generator.pt`）与 `self.detector`（`weights/detector.pt`），即 step-600 适配权重 A_T；只有 `self.base_gen`/`self.original_detector` 才是官方基座 A。`docs/bench/METHOD_IDENTITY.md` §4.2 已记录“前端 `audio_seal` 方法当前用 A_T，而不是官方 A；A 只在基准脚本中出现”，但页面文案只写“A 路水印”，README 身份表也写成“官方 AudioSeal 生成器 + 官方检测器”。这会让读者把 A_T 结果当成官方 A 的复现。

**修正**（2026-11-27，仅文案/报告口径）：

1. 前端 `public/methods/audio_seal.json`：
   - summary 改为“用作者历史发布的 step-600 适配权重（A_T）…”；
   - description 明确“实际加载的是 step-600 适配生成器与检测器（A_T），不是官方基座 A；正式基准中的官方 A 与适配 A_T 分开报告”；
   - 示例说明标注“本页使用 A_T 适配权重；分数来自适配检测器”。
2. `dist/methods/audio_seal.json` 同步为逐字节一致。
3. `backend/settings.py` 的 `METHOD_TITLES["audio_seal"]` 改为“AudioSeal 单路水印（适配权重 A_T）”，响应摘要与产物标签随之明确。
4. `backend/caliber.py` 的 `method_caveat` 补充权重身份与“不是官方基座 A”的说明。
5. `README.md` §3、`docs/PERSONAL_MODULE_REPORT.md` §3、`BROWSER_ACCEPTANCE.md` §0/§5、`docs/bench/METHOD_IDENTITY.md` §3 同步修正。

**未改**：算法、权重、分数、样例、阈值、`audio_seal` 的 `A_only` 选中列、历史证据文件。页面参考分数仍为 0.9445 / 0.0002 / 32.20 dB，与 `provenance.json` 和历史闭环证据一致；修正只影响“这个分数属于哪个权重身份”的表述。

### 2.2 其余方法的核对结果

- `perth`：页面反复声明“P 是 decoder confidence，不是独立检测器”，正确。
- `parallel_ap`：页面写明 Eq.1、α=1、不做等 SNR 重标；未声称自适应路由，正确。页面使用的是 A_T 残差，页面未明说 A_T，但 `parallel_ap` 的 A 路来自同一 Web 管线；在 `audio_seal` 修正后，`parallel_ap` 描述中的“A 路”需按同一规则理解为 A_T。**后续如需进一步精确，可在页面加一句“本页 A 路同为 A_T 适配权重”；本轮不改算法与分数。**
- `masknet_at_p`：页面明确写出 `v0.2.0-latent600`、`masknet.pt`、作者声明“非经过验证的论文 MaskNet”、掩码均值 0.99834/0.9999995、输出与 Parallel 不可分；正确。
- `patfm`：页面明确“本项目实现”、8 项常数自设、无正式参数搜索、`power_match_to_parallel` 为项目控制项；正确。
- `image_watermark` / `audio_marker`：标注“平台示例”，未冒充论文方法；正确。

---

## 3. 结论口径检查

| 检查 | 结果 |
|---|---|
| 是否把 `masknet_at_p` 写成论文 MaskNet | 否；页面与报告均写“历史权重/不是论文 MaskNet” |
| 是否把 `patfm` 写成论文 PA-TFM 数值复现 | 否；页面与报告均写“本项目实现/自设常数” |
| 是否把 `A_T` 写成官方 A | 原页面存在此风险；2026-11-27 已修正 |
| 是否把独立 11,090 参数路由器放在网页 | 否；该路由器只用于离线 Phase 0/1/1b，不在平台五方法中 |
| 是否把诊断分支标成“复现成功” | 否；A_T、PA-TFM、MaskNet 均为诊断/负结果口径 |
| 是否在页面出现 TPR/FPR/“检出” | 否；所有页面使用原始分数、无阈值、N=1 |
| 是否把合成样例写成真人语音 | 否；页面与 provenance 明示“合成、非人声、含已知噪声” |
| 是否与 A095 方法混淆 | 否；A045 页面不包含 `a095_voice_anonymization`；A095 独立维护 |

---

## 4. 核验命令（只读）

```bash
cd <本仓库根目录>

# 五份方法 JSON 合法且 public/dist 逐字节一致
for f in audio_seal perth parallel_ap masknet_at_p patfm; do
  python3 -m json.tool public/methods/$f.json >/dev/null || echo "BAD $f"
  cmp -s public/methods/$f.json dist/methods/$f.json || echo "DIST-DIFF $f"
done

# 关键措辞
grep -o 'A_T 适配权重' public/methods/audio_seal.json | head -1
grep -o '不是论文最终 `MaskNet(A,P)`' public/methods/masknet_at_p.json | head -1
grep -o '本项目实现' public/methods/patfm.json | head -1

# 服务端口径
cd algorithms/a045
grep -n '适配权重 A_T' backend/settings.py
grep -n '不是官方基座 A' backend/caliber.py
```

预期：五份 JSON 均合法、public/dist 无差异；关键词命中；无 TPR/FPR 字样出现在方法页描述中（`grep -i 'TPR\|FPR'` 只应出现在“不输出此类比率”的否定句里）。

---

## 5. 不可声称

1. 修正文案不等于重新验证了 `audio_seal` 的分数；历史分数与证据保持原样；
2. `audio_seal` 页面的 A 分数是 A_T 适配检测器分数，不是官方基座 A 的复现；
3. `parallel_ap` 的 A 分支同样是 A_T，不能据此单独声称官方 A 的并联结果；
4. `masknet_at_p` 仍是历史权重诊断，不是论文 MaskNet；
5. `patfm` 仍是项目独立实现，不是论文 PA-TFM 数值；
6. 浏览器人工验收仍未完成。