"""R12-G: Read-only historical CSV analysis; presentation-only refinements."""
from pathlib import Path
import io
import re

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Ordered by the most useful default table. Keep pilots separate from full runs.
SECTIONS = {
    "实验总览": (
        "浏览数据集组成及各实验的原始统计。文件数不是独立实验次数。",
        ["sqam_dataset", "watermark", "transforms", "secret_sharing",
         "encryption", "single_share"],
        ["sqam_dataset/dataset_summary.csv", "sqam_dataset/dataset_manifest.csv"],
    ),
    "音频透明性": (
        "SNR 是相对原始载体的客观信号指标，不能替代主观听感或 ODG。"
        "不同载体、时长、门限和 Alpha 应分别解读。",
        ["sqam_baseline", "sqam_alpha_experiment", "alpha_experiment",
         "paper_quality_experiment", "paper_quality_pilot",
         "paper_amplitude_experiment", "paper_matrix_experiment",
         "sqam_watermark_experiment"],
        ["sqam_alpha_experiment/alpha_summary.csv",
         "sqam_baseline/category_summary.csv",
         "paper_quality_experiment/quality_summary.csv",
         "paper_matrix_experiment/matrix_summary.csv"],
    ),
    "综合鲁棒性": (
        "比较攻击类型、强度及参数时请保持实验条件一致。BER 越低越好，NC 越高越好；"
        "高 NC 不等于精确恢复。论文复现结果与先导实验分开显示。",
        ["sqam_full_robustness", "sqam_alpha_robustness",
         "paper_robustness_experiment", "paper_robustness_pilot",
         "robustness_experiment", "frequency_analysis_experiment"],
        ["sqam_full_robustness/attack_summary.csv",
         "sqam_alpha_robustness/attack_summary.csv",
         "paper_robustness_experiment/paper_comparison.csv"],
    ),
    "容量与门限": (
        "名义容量按水印有效载荷与音频时长计算；不等同于扣除辅助参数后的净容量。"
        "容量不足记录与成功记录应分别解读。",
        ["sqam_size_threshold_experiment", "size_threshold_experiment",
         "paper_matrix_experiment", "sqam_watermark_experiment"],
        ["sqam_size_threshold_experiment/size_threshold_summary.csv",
         "size_threshold_experiment/size_threshold_results.csv",
         "sqam_size_threshold_experiment/insufficient_capacity.csv"],
    ),
    "安全性与辅助参数": (
        "信息熵和像素相关性是统计证据，不等同于密码学安全证明。"
        "份额取值可含 256，不能直接与 8 位图像的信息熵上限比较。",
        ["paper_security_experiment", "metadata_experiment",
         "encryption", "secret_sharing", "single_share"],
        ["paper_security_experiment/elaine_table6.csv",
         "paper_security_experiment/security_summary.csv",
         "metadata_experiment/summary.csv",
         "metadata_experiment/precision_summary.csv"],
    ),
    "改进算法与局限": (
        "RMS 补偿仅针对全局正比例增益，依赖可信参考 RMS；"
        "削波不可通过线性补偿完全逆转。低频嵌入为探索性实验，"
        "未匹配音质的比较不应作为鲁棒性提升的充分证据。",
        ["sqam_gain_compensation", "gain_compensation_experiment",
         "clipping_experiment", "sqam_lowband_pilot",
         "frequency_analysis_experiment"],
        ["sqam_gain_compensation/gain_summary.csv",
         "sqam_gain_compensation/paired_summary.csv",
         "gain_compensation_experiment/gain_summary.csv",
         "clipping_experiment/clipping_results.csv",
         "sqam_lowband_pilot/summary.csv"],
    ),
    "全部 CSV": (
        "查看全部 CSV，包括原始记录、汇总和异常记录。每张表独立分析。",
        None,
        [],
    ),
}

X_CANDIDATES = [
    "Alpha", "ReferenceAlpha", "TrueGain", "Gain", "Attack",
    "AttackType", "AttackFamily", "Category", "Size", "WatermarkSize",
    "Duration", "Stage", "Mode", "Format", "Method", "Audio",
    "Watermark", "Reference", "K", "N",
]
GROUP_CANDIDATES = [
    "Mode", "Method", "Format", "Comparison", "Reference", "Subset",
    "K", "N", "Size", "Duration", "Alpha", "Category", "Attack",
]


def _norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _preferred(columns, candidates):
    lookup = {_norm(c): c for c in columns}
    return next((lookup[_norm(c)] for c in candidates if _norm(c) in lookup), None)


def _read_csv_file(path):
    """Read existing CSV; empty error logs are shown as empty, not zero results."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            # "None" is a literal no-attack label in this project's CSV files.
            # Retain ordinary missing-value markers, but do not erase this label.
            return pd.read_csv(
                io.BytesIO(raw), encoding=encoding, keep_default_na=False,
                na_values=["", "#N/A", "#N/A N/A", "#NA", "-1.#IND",
                           "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
                           "<NA>", "N/A", "NA", "NULL", "NaN", "n/a", "nan", "null"],
            ), raw
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            return pd.DataFrame(), raw
    raise UnicodeError("无法按 UTF-8 或 GB18030 解码该文件")


def _numeric_columns(df):
    """Include genuine numeric data and numeric text, but not IDs or booleans."""
    result = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            continue
        if _norm(col) in {"id", "audioid", "imageid", "seed", "index"}:
            continue
        values = pd.to_numeric(s, errors="coerce")
        present = s.notna() & s.astype(str).str.strip().ne("")
        if present.any() and values[present].notna().all():
            result[col] = values.replace([np.inf, -np.inf], np.nan)
    return result


def _chart_data(df, x, y, group=None, aggregation=None):
    """No implicit aggregation. Ignore nonfinite Y only for chart rendering."""
    values = pd.to_numeric(df[y], errors="coerce").replace([np.inf, -np.inf], np.nan)
    horizontal = df[x]
    if pd.api.types.is_numeric_dtype(horizontal):
        horizontal = horizontal.replace([np.inf, -np.inf], np.nan)
    plot = pd.DataFrame({"x": horizontal, "y": values})
    if group:
        plot["group"] = df[group].astype("string")
    plot = plot.dropna()
    keys = ["x", "group"] if group else ["x"]
    omitted = len(df) - len(plot)
    if plot.empty:
        return None, omitted, "没有可绘制的有限数值。"
    if plot.duplicated(keys).any():
        if aggregation is None:
            return None, omitted, "横轴与分组存在重复，请增加筛选或选择显式聚合方式。"
        plot = plot.groupby(keys, sort=False, observed=True)["y"].agg(aggregation).reset_index()
    if group:
        if plot["group"].nunique() > 15:
            return None, omitted, "分组超过 15 个，请先筛选。"
        wide = plot.pivot(index="x", columns="group", values="y")
    else:
        wide = plot.set_index("x")[["y"]].rename(columns={"y": str(y)})
    if len(wide) > 80:
        return None, omitted, "横轴超过 80 项，请先筛选或选择汇总表。"
    if _norm(x) == "stage":
        order = plot["x"].drop_duplicates().tolist()
        wide = wide.reindex(order)
    elif _norm(x) == "attack":
        # Numeric attack suffixes in ascending order within each family.
        def natural_key(label):
            return tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                         for part in re.split(r"(\d+)", str(label)))
        wide = wide.reindex(sorted(wide.index, key=natural_key))
    else:
        try:
            wide = wide.sort_index()
        except TypeError:
            pass
    wide.index.name = str(x)
    return wide, omitted, None


def _file_order(files, preferred):
    ranks = {name: i for i, name in enumerate(preferred)}
    return sorted(files, key=lambda s: (ranks.get(s, len(ranks)), s))


def _filters(df, key):
    candidates = [c for c in df.columns if 1 < df[c].nunique(dropna=True) <= 40]
    cols = st.multiselect("筛选字段", candidates, key=key + "_filter_cols")
    out = df.copy()
    for col in cols:
        # Use text labels in the UI; preserve original values and rows.
        labels = out[col].astype("string").fillna("(缺失)")
        options = sorted(labels.unique().tolist())
        selected = st.multiselect(
            f"{col}：保留值（不选表示全部）", options,
            key=key + "_filter_" + str(df.columns.get_loc(col))
        )
        if selected:
            out = out.loc[labels.isin(selected)]
    return out


def _show_chart(df, section, rel, key, condition=""):
    numbers = _numeric_columns(df)
    if not numbers:
        st.info("该表没有可绘制的数值列，仍可查看和下载数据。")
        return
    metrics = {"实验总览": ["AudioCount", "MeanDuration", "OriginalDuration"],
               "音频透明性": ["MeanSNR", "SNR", "QualityRate", "MeanBER", "BER"],
               "综合鲁棒性": ["MeanBER", "BER", "MeanNC", "ExactRate"],
               "容量与门限": ["MeanCapacity", "Capacity", "MeanSNR", "MetadataBytes"],
               "安全性与辅助参数": ["Entropy", "MeanEntropy", "MeanBER", "MeanBytes"],
               "改进算法与局限": ["MeanBER", "BER", "MeanNC", "ExactRate"]}
    y_default = _preferred(numbers, metrics.get(section, ["MeanBER", "BER", "MeanSNR", "SNR"]))
    ys = list(numbers)
    left, right = st.columns(2)
    y = left.selectbox("纵轴指标（原始字段）", ys,
                       index=ys.index(y_default) if y_default else 0, key=key+"_y")
    xs = [c for c in df.columns if c != y and df[c].nunique(dropna=True) > 0]
    if not xs:
        st.info("没有可用的横轴字段。")
        return
    # For gain comparison use gain; for security stages use Stage.
    prefs = X_CANDIDATES
    if "gain" in rel:
        prefs = ["TrueGain", "Gain", "Format", "Mode"] + X_CANDIDATES
    elif "security" in rel:
        prefs = ["Stage", "Image", "Watermark"] + X_CANDIDATES
    elif "metadata" in rel or "clipping" in rel:
        prefs = ["Mode", "Format"] + X_CANDIDATES
    x_default = _preferred(xs, prefs)
    x = right.selectbox("横轴字段", xs, index=xs.index(x_default) if x_default else 0,
                        key=key+"_x")
    groups = [c for c in xs if c != x and 1 < df[c].nunique(dropna=True) <= 15]
    group_default = _preferred(groups, GROUP_CANDIDATES)
    group_options = ["（不分组）"] + groups
    group = st.selectbox("分组字段", group_options,
                         index=group_options.index(group_default) if group_default else 0,
                         key=key+"_g")
    group = None if group == "（不分组）" else group
    a, b = st.columns(2)
    agg = a.selectbox("重复横轴值处理",
                      ["不聚合", "算术平均", "中位数", "最小值", "最大值"],
                      key=key+"_agg")
    chart_type = b.selectbox("图表类型", ["柱状图", "折线图"], key=key+"_type")
    mapping = {"不聚合": None, "算术平均": "mean", "中位数": "median",
               "最小值": "min", "最大值": "max"}
    if agg != "不聚合":
        st.warning("聚合仅对当前筛选后的表格行进行，不按 Cases 加权。"
                   "汇总表中的均值不宜再次跨条件合并。")
    wide, omitted, message = _chart_data(df, x, y, group, mapping[agg])
    if omitted:
        st.caption(f"图表排除 {omitted} 行缺失或非有限值；表格仍保留原始数据。")
    if message:
        st.info(message)
        return
    _display_plot(wide, x, y, group, chart_type, key, rel,
                  f"Aggregation: {mapping[agg] or 'none'}" + (" | " + condition if condition else ""))
    st.caption(f"纵轴：{y}；横轴：{x}；分组：{group or '无'}；重复值：{agg}。")


def render_analysis():
    st.title("📊 实验结果分析")
    st.caption("读取本地离线实验 CSV；不重新运行水印算法，也不写入实验结果。")
    root = RESULTS_DIR
    if not root.is_dir():
        st.error(f"找不到实验结果目录：{root}")
        st.info("请将本模块放在 app.py 同级，并保留原 results 目录。")
        return
    files = {p.relative_to(root).as_posix(): p
             for p in root.rglob("*.csv") if p.is_file()}
    if not files:
        st.warning("results 目录中未发现 CSV 文件。")
        return
    actual_dirs = {p.split("/")[0] for p in files if "/" in p}
    a, b = st.columns(2)
    a.metric("已发现 CSV 文件", len(files))
    b.metric("含 CSV 的实验目录", len(actual_dirs))
    st.caption("文件数量不代表独立实验样本数；汇总表和明细表可能描述同一批实验。")
    view = st.radio("展示模式", ["答辩专题图表", "自由实验分析"],
                    horizontal=True, key="r12f2_view")
    if view == "答辩专题图表":
        _render_presets(files)
        return
    section = st.radio("分析主题", list(SECTIONS), horizontal=True, key="r12f_section")
    description, directories, preferred = SECTIONS[section]
    st.info(description)
    subset = [r for r in files if directories is None or r.split("/")[0] in directories]
    if not subset:
        st.warning("当前主题中没有可用的 CSV 文件，请检查对应目录，或切换到全部 CSV。")
        return
    subset = _file_order(subset, preferred)
    rel = st.selectbox("选择实验数据文件（相对 results）", subset,
                       key="r12f_file_"+str(list(SECTIONS).index(section)))
    if "pilot" in rel.lower():
        st.warning("当前文件属于先导实验（pilot），不要与完整实验数据合并。")
    if rel.endswith("errors.csv"):
        st.caption("当前是异常日志；空表只表示没有记录，不代表实验精确恢复率。")
    try:
        df, raw = _read_csv_file(files[rel])
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
        st.error(f"读取失败：{exc}")
        return
    st.caption(f"数据来源：results/{rel}")
    st.download_button("下载原始 CSV", raw, file_name=files[rel].name,
                       mime="text/csv", key="r12f_raw_"+rel)
    if df.empty:
        st.info("该 CSV 没有数据行。")
        return
    key = "r12f_"+str(list(SECTIONS).index(section))+"_"+rel
    with st.expander("筛选实验条件", expanded=False):
        filtered = _filters(df, key)
    a, b = st.columns(2)
    a.metric("原表记录数", len(df))
    b.metric("当前筛选记录数", len(filtered))
    if filtered.empty:
        st.warning("没有符合筛选条件的记录。")
        return
    st.subheader("实验数据")
    st.dataframe(filtered, use_container_width=True)
    st.download_button("下载筛选结果 CSV",
                       filtered.to_csv(index=False).encode("utf-8-sig"),
                       file_name="filtered_"+files[rel].name,
                       mime="text/csv", key=key+"_filtered")
    st.subheader("指标可视化")
    conditions = []
    for c in df.columns:
        if filtered[c].nunique(dropna=False) == 1 and df[c].nunique(dropna=False) > 1:
            conditions.append(f"{c}={filtered[c].iloc[0]}")
    # Explicitly record multi-value restrictions as well.
    for c in df.columns:
        if 1 < filtered[c].nunique(dropna=False) < df[c].nunique(dropna=False):
            vals = filtered[c].drop_duplicates().astype(str).tolist()
            if len(vals) <= 10:
                conditions.append(f"{c}=" + "/".join(vals))
            else:
                conditions.append(f"{c}: {len(vals)} values")
    if len(filtered) != len(df):
        conditions.insert(0, f"Rows {len(filtered)}/{len(df)}")
    _show_chart(filtered, section, rel, key, " | ".join(conditions))
    st.caption("图表直接来自当前 CSV。不同实验设计不自动合并；"
               "NaN/Inf 保留在原始表格，不转换为零。")


# ---- R12-F2: grouped figures and reproducible presentation presets ----

COLORS = ["#2563EB", "#0F766E", "#D97706", "#9333EA", "#64748B",
          "#BE123C", "#0891B2", "#4D7C0F", "#A16207", "#7C3AED",
          "#0E7490", "#C2410C", "#475569", "#15803D", "#9F1239"]


def _make_figure(wide, x, y, group, chart_type, source, condition=""):
    """All groups start at zero; missing values stay missing, never zero-filled."""
    import textwrap
    count, groups = wide.shape
    horizontal = chart_type != "折线图" and (count > 12 or max(map(len, map(str, wide.index))) > 20)
    height = min(23, max(4.8, 1.8 + count * 0.38)) if horizontal else 5.3
    fig = Figure(figsize=(10.8, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    labels = [str(v) for v in wide.index]
    positions = np.arange(count, dtype=float)
    numeric_x = chart_type == "折线图" and pd.api.types.is_numeric_dtype(wide.index)
    if numeric_x:
        positions = wide.index.to_numpy(dtype=float)
    width = 0.78 / groups
    y_label = f"{y} (dB)" if _norm(y) in {"meansnr", "snr", "snrdb", "papersnr",
                                              "meanattacksnr", "meanbaselinesnr"} and "db" not in _norm(y) else str(y)
    if _norm(y) == "capacity" and source == "size_threshold_experiment/size_threshold_results.csv":
        y_label = "Capacity (bit/s)"
    def label_value(v):
        if _norm(y) in {"capacity", "meancapacity", "audiocount"} and v == int(v):
            return f"{int(v):,}"
        return f"{v:.4g}"
    for i, col in enumerate(wide.columns):
        values = pd.to_numeric(wide[col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        color = COLORS[i % len(COLORS)]
        name = str(col)
        offset = (i - (groups - 1)/2) * width
        if chart_type == "折线图":
            ax.plot(positions, values, marker="o", ms=4, lw=1.8, label=name, color=color)
            if count * groups <= 24:
                for j, (p, v) in enumerate(zip(positions[valid], values[valid])):
                    # Spread closely spaced low-alpha labels while retaining the true axis.
                    offset_xy = (0, 7)
                    arrow = None
                    if numeric_x and _norm(x) == "alpha" and p <= .1 and groups == 1:
                        offset_xy = [(-16, 12), (0, 31), (20, 10)][j % 3]
                        arrow = dict(arrowstyle="-", color=color, lw=.55, alpha=.7)
                    ax.annotate(label_value(v), (p,v), xytext=offset_xy, textcoords="offset points",
                                ha="center", fontsize=8, color=color, arrowprops=arrow)
        elif horizontal:
            ax.barh((positions+offset)[valid], values[valid], height=width*.92,
                    color=color, label=name)
        else:
            ax.bar((positions+offset)[valid], values[valid], width=width*.92,
                   color=color, label=name)
            if count * groups <= 24:
                for p, v in zip((positions+offset)[valid], values[valid]):
                    ax.annotate(label_value(v), (p,v), xytext=(0,4 if v>=0 else -4),
                                textcoords="offset points", ha="center",
                                va="bottom" if v>=0 else "top", fontsize=8, color=color)
    if horizontal:
        ax.set_yticks(positions, labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(y_label)
        ax.set_ylabel(x)
        ax.grid(axis="x", alpha=.2)
        ax.axvline(0, color="#64748B", lw=.7)
        ax.margins(x=.12)
    else:
        if not numeric_x:
            ax.set_xticks(positions, labels, rotation=35 if count>8 else 0,
                          ha="right" if count>8 else "center")
        ax.set_xlabel(x)
        ax.set_ylabel(y_label)
        ax.grid(axis="y", alpha=.2)
        if chart_type != "折线图":
            ax.axhline(0, color="#64748B", lw=.7)
        ax.margins(y=.18)
        if _norm(y) in {"exactrecoveryrate", "exactrate"}:
            finite = wide.to_numpy(dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size and finite.min() >= 0 and finite.max() <= 1:
                ax.set_ylim(0, 1.12)
                ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if groups > 1 or group:
        ax.legend(title=str(group) if group else None, loc="best", fontsize=9,
                  ncol=min(groups, 3), frameon=False)
    ax.set_title(f"{y} vs {x}", loc="left", fontsize=14, fontweight="bold", pad=12)
    subtitle = f"Source: results/{source}" + (" | " + condition if condition else "")
    fig.suptitle("\n".join(textwrap.wrap(subtitle, width=115)), fontsize=9, color="#475569")
    return fig


def _display_plot(wide, x, y, group, chart_type, key, source, condition=""):
    fig = _make_figure(wide, x, y, group, chart_type, source, condition)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    png = buffer.getvalue()
    # Display exactly the same figure that will be downloaded.
    st.image(png, use_container_width=True)
    st.download_button("下载当前图表 PNG", png, file_name=f"{Path(source).stem}_{y}.png",
                       mime="image/png", key=key+"_png")
    with st.expander("图表精确数值（空白表示无可用记录）"):
        st.dataframe(wide, use_container_width=True)
        st.download_button("下载图表数据 CSV", wide.to_csv(float_format="%.17g").encode("utf-8-sig"),
                           file_name=f"{Path(source).stem}_{y}_chart.csv",
                           mime="text/csv", key=key+"_chart_csv")


PRESETS = {
    "SQAM 数据集类别": "sqam_dataset/dataset_summary.csv",
    "Alpha 与音质、精确恢复率": "sqam_alpha_experiment/alpha_summary.csv",
    "不同 Alpha 的攻击鲁棒性": "sqam_full_robustness/attack_summary.csv",
    "RMS 增益补偿对照": "sqam_gain_compensation/gain_summary.csv",
    "水印尺寸与门限容量": "size_threshold_experiment/size_threshold_results.csv",
    "Elaine 安全性统计": "paper_security_experiment/elaine_table6.csv",
    "论文 SNR 与复现结果": "paper_quality_experiment/quality_summary.csv",
}


def _preset_data(df, x_candidates, y_candidates, group_candidates=None):
    x = _preferred(df.columns, x_candidates)
    y = _preferred(df.columns, y_candidates)
    g = _preferred(df.columns, group_candidates or [])
    if not x or not y or (group_candidates and not g):
        return None
    return x, y, g


def _preset_plot(df, x_candidates, y_candidates, g_candidates, kind, key, source,
                 condition=""):
    fields = _preset_data(df, x_candidates, y_candidates, g_candidates)
    if fields is None:
        st.warning("当前 CSV 缺少专题图表所需字段：" +
                   " / ".join([", ".join(x_candidates), ", ".join(y_candidates),
                              ", ".join(g_candidates or [])]))
        return
    x,y,g=fields
    wide, omitted, message = _chart_data(df, x,y,g)
    if omitted:
        st.caption(f"绘图排除 {omitted} 行缺失或非有限值；未将其当作零。")
    if message:
        st.info(message + " 可切换至自由实验分析进一步筛选。")
        return
    _display_plot(wide,x,y,g,kind,key,source,condition)


def _pick_filter(df, candidates, key, preferred=None):
    col = _preferred(df.columns,candidates)
    if not col:
        st.warning("缺少筛选字段：" + "/".join(candidates))
        return None, None
    opts = df[col].dropna().unique().tolist()
    if not opts:
        st.warning(f"{col} 没有可用值。")
        return None, None
    try:
        opts.sort()
    except TypeError:
        opts.sort(key=str)
    idx=next((i for i,v in enumerate(opts) if str(v)==str(preferred)),0)
    val=st.selectbox(col,opts,index=idx,key=key)
    return df.loc[df[col]==val].copy(), f"{col}={val}"


def _render_presets(files):
    st.subheader("答辩专题图表")
    st.caption("选择专题即可自动加载对应 CSV；保留必要的实验条件选择。")
    name=st.selectbox("选择专题",list(PRESETS),key="r12f2_preset")
    rel=PRESETS[name]
    key="r12f2_preset_"+str(list(PRESETS).index(name))
    if rel not in files:
        st.warning(f"找不到 results/{rel}。可切换自由实验分析查看其他文件。")
        return
    try:
        df, raw=_read_csv_file(files[rel])
    except (OSError,UnicodeError,pd.errors.ParserError,ValueError) as exc:
        st.error(f"读取失败：{exc}")
        return
    if df.empty:
        st.info("当前文件没有记录。")
        return
    st.caption(f"数据来源：results/{rel}")
    if name == "SQAM 数据集类别":
        _preset_plot(df,["Category"],["AudioCount"],None,"柱状图",key,rel)
    elif name == "Alpha 与音质、精确恢复率":
        _preset_plot(df,["Alpha"],["MeanSNR"],None,"折线图",key+"_snr",rel)
        _preset_plot(df,["Alpha"],["ExactRecoveryRate","ExactRate"],None,
                     "折线图",key+"_exact",rel)
        st.caption("精确恢复率为 0–1；SNR 是客观信号指标，不能替代 ODG。")
    elif name == "不同 Alpha 的攻击鲁棒性":
        family = _preferred(df.columns,["AttackFamily"])
        condition=""
        view=df
        if family:
            choices=["全部"]+sorted(df[family].dropna().astype(str).unique().tolist())
            val=st.selectbox("攻击类别",choices,key=key+"_fam")
            if val!="全部":
                view=df.loc[df[family].astype(str)==val]
                condition=f"{family}={val}"
        metric=st.radio("评价指标",["MeanBER","MeanNC","ExactRecoveryRate"],
                        horizontal=True,key=key+"_metric")
        _preset_plot(view,["Attack"],[metric,"ExactRate"] if metric=="ExactRecoveryRate"
                     else [metric],["Alpha"],"柱状图",key,rel,condition)
    elif name == "RMS 增益补偿对照":
        view,c1=_pick_filter(df,["Alpha"],key+"_a",0.25)
        if view is None: return
        view,c2=_pick_filter(view,["Format"],key+"_format","PCM_16")
        if view is None: return
        metric=st.radio("评价指标",["MeanBER","MeanNC","ExactRecoveryRate"],
                        horizontal=True,key=key+"_metric")
        _preset_plot(view,["TrueGain","Gain"],[metric,"ExactRate"] if metric=="ExactRecoveryRate"
                     else [metric],["Mode"],"柱状图",key,rel,c1+" | "+c2)
        st.caption("RMS 补偿依赖参考 RMS，只适用于全局正比例增益；不保证削波后精确恢复。")
    elif name == "水印尺寸与门限容量":
        view,c1=_pick_filter(df,["Duration"],key+"_d",10.0)
        if view is None: return
        status=_preferred(view.columns,["Status"])
        conditions=[c1]
        if status:
            completed=view[status].astype(str).str.casefold().eq("completed")
            st.caption(f"当前时长共 {len(view)} 条记录；只绘制 Completed 的 {int(completed.sum())} 条。")
            view=view.loc[completed]
            if view.empty:
                st.info("当前条件没有成功完成的记录。")
                return
            conditions.append("Status=Completed")
        _preset_plot(view,["Size","WatermarkSize"],["Capacity","MeanCapacity"],["K"],
                     "柱状图",key,rel," | ".join(conditions))
        st.caption("名义容量并未扣除辅助参数开销。")
    elif name == "Elaine 安全性统计":
        metric=st.radio("评价指标",["Entropy","Horizontal","Vertical","Diagonal"],
                        horizontal=True,key=key+"_metric")
        _preset_plot(df,["Stage"],[metric],None,"柱状图",key,rel)
        st.caption("相关性与信息熵是统计证据，不等于密码学安全证明。")
    elif name == "论文 SNR 与复现结果":
        a=_preferred(df.columns,["Alpha"])
        y=_preferred(df.columns,["MeanSNR"])
        p=_preferred(df.columns,["PaperSNR"])
        if not all((a,y,p)):
            st.warning("当前完整实验汇总缺少 Alpha、MeanSNR 或 PaperSNR，"
                       "请到自由分析查看实际字段；不使用 pilot 替代正式数据。")
        else:
            long=df[[a,y,p]].melt(id_vars=a,value_vars=[y,p],
                                  var_name="Source",value_name="SNR_dB")
            _preset_plot(long,[a],["SNR_dB"],["Source"],"折线图",key,rel)
            st.caption("仅比较 CSV 已记录的论文与本地 SNR；实验条件差异仍需说明。")
    with st.expander("查看专题原始数据"):
        st.dataframe(df,use_container_width=True)
        st.download_button("下载专题原始 CSV",raw,file_name=Path(rel).name,
                           mime="text/csv",key=key+"_raw")
