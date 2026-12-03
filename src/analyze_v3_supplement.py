"""TASK v3 보조 분석 (4-2 반박 단계용). 1·2단계 CSV와 기존 혼합 학습 CSV만 읽는다 (특징 행렬·predictions 안 씀).

  python src/analyze_v3_supplement.py

출력: results/analysis_v3/supplement_*.csv
- within_condition_rho: 같은 (모델, 조건) 안에서 클래스 10개 사이의 Spearman ρ(P, F1 하락) — 강도 효과를 뺀 H2 점검
- preservation_rank: 조건별 P, Top-1 1위 모델과 ResNet50 vs CLIP 순서
- concentration: 강한 손상에서 NCM·LR 최다 클래스 비율 (끌려가는 정도)
- margin_scale_free: 크기에 덜 민감한 마진 지표(마진<0 비율 = NCM 오류율, Clean 대비 마진 비율) 순위
- mixed_link: 혼합 학습 정확도 향상과 특징 지표의 관계 (모델×손상 조건 33점)
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v3_common import MODELS, CORRUPT_NAMES, project_dir

OUT = project_dir / "results" / "analysis_v3"
STRONG = ["noise15", "noise25", "blur5", "blur7"]


def main():
    pv = pd.read_csv(OUT / "preservation_vs_f1.csv", encoding="utf-8-sig")
    rows = []
    for (m, c), g in pv.groupby(["model", "condition"], sort=False):
        r, _ = spearmanr(g.P_mean, g.f1_drop)
        rows.append({"model": m, "condition": c, "n": len(g), "rho": r})
    w = pd.DataFrame(rows)
    w.to_csv(OUT / "supplement_within_condition_rho.csv", index=False, encoding="utf-8-sig")
    ws = w.groupby("model").agg(median_rho=("rho", "median"), n_le_m03=("rho", lambda s: int((s <= -0.3).sum())),
                                n_cond=("rho", "size")).reindex(MODELS).reset_index()
    ws.to_csv(OUT / "supplement_within_condition_rho_summary.csv", index=False, encoding="utf-8-sig")

    pres = pd.read_csv(OUT / "feature_preservation.csv", encoding="utf-8-sig").set_index(["model", "condition"])
    rk = []
    for c in CORRUPT_NAMES:
        P = {m: pres.loc[(m, c), "P_mean"] for m in MODELS}
        T = {m: pres.loc[(m, c), "top1"] for m in MODELS}
        rk.append({"condition": c, "P_order": ">".join(sorted(MODELS, key=P.get, reverse=True)),
                   "top1_order": ">".join(sorted(MODELS, key=T.get, reverse=True)),
                   "P_DINOv2_first": max(P, key=P.get) == "DINOv2",
                   "top1_DINOv2_first_or_tied": T["DINOv2"] >= max(T.values()) - 1e-9,
                   "P_ResNet_gt_CLIP": P["ResNet50"] > P["CLIP"], "top1_ResNet_gt_CLIP": T["ResNet50"] > T["CLIP"],
                   "P_CLIP_minus_ResNet": P["CLIP"] - P["ResNet50"]})
    rk = pd.DataFrame(rk)
    rk.to_csv(OUT / "supplement_preservation_rank.csv", index=False, encoding="utf-8-sig")

    d = pd.read_csv(OUT / "drift_direction.csv", encoding="utf-8-sig")
    conc = d[d.condition.isin(["noise25", "blur5", "blur7"])].groupby(["model", "condition"], sort=False).agg(
        ncm_top_share_mean=("ncm_top_share", "mean"), lr_top_share_mean=("lr_top_share", "mean"),
        ncm_top_classes=("ncm_top_class", lambda s: "/".join(s)),
        lr_top_classes=("lr_top_class", lambda s: "/".join(s))).reset_index()
    conc.to_csv(OUT / "supplement_concentration.csv", index=False, encoding="utf-8-sig")

    mg = pd.read_csv(OUT / "class_margin.csv", encoding="utf-8-sig").set_index(["model", "condition"])
    ms = []
    for c in CORRUPT_NAMES:
        neg = {m: mg.loc[(m, c), "margin_neg_percent"] for m in MODELS}
        rat = {m: mg.loc[(m, c), "margin_ratio_to_clean"] for m in MODELS}
        ms.append({"condition": c, "strong": c in STRONG,
                   **{f"neg_{m}": neg[m] for m in MODELS}, **{f"ratio_{m}": rat[m] for m in MODELS},
                   "neg_lowest": min(neg, key=neg.get), "ratio_highest": max(rat, key=rat.get),
                   "neg_CLIP_minus_ResNet": neg["CLIP"] - neg["ResNet50"]})
    ms = pd.DataFrame(ms)
    ms.to_csv(OUT / "supplement_margin_scale_free.csv", index=False, encoding="utf-8-sig")

    acc = pd.read_csv(project_dir / "results" / "analysis_mixed_train20000_test10000" / "accuracy_per_seed.csv",
                      encoding="utf-8-sig")
    acc["cond"] = acc.condition + acc.level.astype(str)
    a = acc.groupby(["variant", "model", "cond"]).accuracy.mean().unstack("variant").reset_index()
    a["gain"] = a.mixed_trained - a.clean_trained
    link = []
    for m in MODELS:
        base_clean = a[(a.model == m) & (a.cond == "clean0")].clean_trained.iloc[0]
        for c in CORRUPT_NAMES:
            r = a[(a.model == m) & (a.cond == c)].iloc[0]
            drop = base_clean - r.clean_trained
            link.append({"model": m, "condition": c, "base_acc": r.clean_trained, "mixed_acc": r.mixed_trained,
                         "gain_pp": r.gain, "base_drop_pp": drop,
                         "recovered_fraction": r.gain / drop if drop > 1 else np.nan,
                         "P_mean": pres.loc[(m, c), "P_mean"], "top5": pres.loc[(m, c), "top5"],
                         "self_closer_than_class": pres.loc[(m, c), "self_closer_than_class"],
                         "margin_neg_percent": mg.loc[(m, c), "margin_neg_percent"]})
    link = pd.DataFrame(link)
    link.to_csv(OUT / "supplement_mixed_link.csv", index=False, encoding="utf-8-sig")
    corr = []
    for col in ["P_mean", "margin_neg_percent", "base_drop_pp"]:
        r, p = spearmanr(link[col], link.gain_pp)
        corr.append({"x": col, "y": "gain_pp", "n": len(link), "spearman_rho": r, "p_reference_only": p})
    pd.DataFrame(corr).to_csv(OUT / "supplement_mixed_link_rho.csv", index=False, encoding="utf-8-sig")

    # 표4-a(recall 기준 가장 많이 떨어진 클래스)를 F1 기준으로 다시 계산: Clean F1 − 유형 평균 F1 (Seed 평균 F1 사용)
    f1 = pd.read_csv(OUT / "class_f1.csv", encoding="utf-8-sig")
    f1["type"] = f1.condition.str.rstrip("0123456789")
    t = f1.groupby(["model", "type", "class"]).f1_mean.mean().unstack("type")
    md = []
    for m in MODELS:
        tm = t.loc[m]
        for k in ["noise", "blur", "dark"]:
            d = (tm["clean"] - tm[k]).sort_values(ascending=False)
            md.append({"model": m, "type": k, "most_dropped_f1": d.index[0], "drop_pp": d.iloc[0],
                       "second": d.index[1], "second_drop_pp": d.iloc[1], "least_dropped_f1": d.index[-1],
                       "least_drop_pp": d.iloc[-1]})
    md = pd.DataFrame(md)
    old = pd.read_csv(project_dir / "results" / "analysis_robustness_train20000_test10000" / "most_dropped_class.csv",
                      encoding="utf-8-sig")
    md = md.merge(old[["model", "type", "most_dropped_class", "drop_pp"]].rename(
        columns={"most_dropped_class": "most_dropped_recall", "drop_pp": "recall_drop_pp"}), on=["model", "type"])
    md["same_class"] = md.most_dropped_f1 == md.most_dropped_recall
    md.to_csv(OUT / "supplement_most_dropped_f1.csv", index=False, encoding="utf-8-sig")
    print(md.round(2).to_string())

    print(ws.to_string())
    print(rk.to_string())
    print(conc.to_string())
    print(ms.round(3).to_string())
    print(link.round(3).to_string())
    print(pd.DataFrame(corr).to_string())


if __name__ == "__main__":
    main()
