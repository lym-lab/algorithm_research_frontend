"""正式表汇总:5 片段 × 三维指标(音色 drop / CER 差 / 旋律差)。
用法:python scripts/summarize_formal.py
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
print("片段   音色drop        CER差    旋律差")
drops, cerdiffs, meldiffs = [], [], []
for i in range(1, 6):
    tag = f"f{i:02d}"
    d = ROOT / "experiments/main" / tag
    line = [tag]
    vj = d / "variance.json"
    if vj.exists():
        v = json.loads(vj.read_text())
        drops.append(v["drop_mean"])
        line.append(f"{v['drop_mean']:+.3f}±{v['drop_std']:.3f}")
    else:
        line.append("缺")
    uj = d / "usability_variance.json"
    if uj.exists():
        u = json.loads(uj.read_text())
        r, a = u.get("CER_raw"), u.get("CER_adv")
        if r and a:
            diff = st.mean(a) - st.mean(r)
            cerdiffs.append(diff)
            line.append(f"{diff:+.3f}")
        else:
            line.append("缺")
    else:
        line.append("缺")
    mj = d / "melody_variance.json"
    if mj.exists():
        m = json.loads(mj.read_text())
        r, a = m.get("melody_dev_raw"), m.get("melody_dev_adv")
        if r and a:
            diff = st.mean(a) - st.mean(r)
            meldiffs.append(diff)
            line.append(f"{diff:+.0f}音分")
        else:
            line.append("缺")
    else:
        line.append("缺")
    print("  ".join(line))

print(f"\n音色 pooled mean={st.mean(drops):+.4f} (n={len(drops)}, "
      f"显著为正的片段数={sum(1 for d in drops if d > 0)})")
if cerdiffs:
    print(f"CER差 pooled mean={st.mean(cerdiffs):+.4f} (n={len(cerdiffs)})")
if meldiffs:
    print(f"旋律差 pooled mean={st.mean(meldiffs):+.1f}音分 (n={len(meldiffs)})")
