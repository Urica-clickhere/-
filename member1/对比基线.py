# -*- coding: utf-8 -*-
"""把最终自评结果与官方基线表逐项对照，并说明两个口径

口径说明（由 baseline_react2025 官方代码 + 复现实验确认）：
  * FRCorr  : 官方脚本与论文表均为「对 K=10 条候选求和」（论文 GT 行 FRCorr=10，即每条 CCC=1）
  * FRdist  : 论文/赛题基线表为「单条候选平均」（论文 GT=0，B_Mime≈206，B_MeanFr≈206，B_Random≈475）；
              而官方自评脚本 eval_emotion_metrics.py 是对 K 求和（= 单条均值 × 10）
  验证：val 50 条子集上复现 B_Mime / B_MeanFr / B_Random 的 FRdist 单条均值 = 281.8 / 301.1 / 687.6，
        与论文表 206.02 / 205.65 / 474.68 同量级（1.4 倍左右，数据集更"硬"）；若按求和口径则是 10 倍差距。
  * FRDiv/FRDvs/FRVar : 表内数字 = 脚本原始值 ×100
  * FRSyn   : 官方脚本对 K 取平均，表内直接可比
"""
import json
import os


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    res = json.load(open(os.path.join(here, "输出", "官方指标_主结果.json"), encoding="utf-8"))
    K = 10
    base = {
        "FRCorr": ("FRCorr", ">=", 0.5680),
        "FRdist": ("FRdist_per", "<=", 199.56),
        "FRDiv": ("FRDiv(table)", ">=", 15.03),
        "FRDvs": ("FRDvs(table)", ">=", 8.67),
        "FRVar": ("FRVar(table)", ">=", 8.67),
        "FRSyn": ("FRSyn", "<=", 47.65),
    }
    own = {
        "FRCorr": res["FRCorr"],
        "FRdist_per": res["FRdist"] / K,
        "FRdist_raw": res["FRdist"],
        "FRDiv(table)": res["FRDiv(table)"],
        "FRDvs(table)": res["FRDvs(table)"],
        "FRVar(table)": res["FRVar(table)"],
        "FRSyn": res["FRSyn"],
    }
    rows = []
    print("%-8s %12s %12s %10s %6s" % ("指标", "本队", "基线", "相对", "判定"))
    for m, (key, sgn, b) in base.items():
        v = own[key]
        rel = (v - b) / b * 100
        ok = (v >= b) if sgn == ">=" else (v <= b)
        rows.append({"metric": m, "ours": v, "baseline": b, "rel_pct": round(rel, 1), "pass": bool(ok)})
        print("%-8s %12.3f %12.3f %+9.1f%% %6s" % (m, v, b, rel, "达标" if ok else "未达"))
    print("\n注：FRCorr 为对 K 求和口径（基线 0.568 同口径）；FRdist 单条均值 = 官方脚本值 %.2f ÷ 10 = %.2f"
          % (res["FRdist"], res["FRdist"] / K))
    json.dump({"baseline": {m: b[2] for m, b in base.items()},
               "ours": {k: round(v, 4) for k, v in own.items()},
               "compare": rows}, open(os.path.join(here, "输出", "对比基线.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("已写 输出/对比基线.json")


if __name__ == "__main__":
    main()
