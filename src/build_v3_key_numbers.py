"""TASK v3: 슬라이드·보고서에 쓰는 수치를 CSV에서 직접 뽑아 results/analysis_v3/key_numbers.md와 key_numbers.csv로 저장.

  python src/build_v3_key_numbers.py

check_v3_consistency.py가 이 표(key_numbers.csv)를 기준으로 보고서 수치를 대조한다.
"""
import numpy as np
import pandas as pd

from v3_common import MODELS, project_dir

A = project_dir / "results" / "analysis_v3"
OLD = project_dir / "results" / "analysis_robustness_train20000_test10000"
MIX = project_dir / "results" / "analysis_mixed_train20000_test10000"
rows = []


def rd(name):
    p = A / name if (A / name).exists() else name
    return pd.read_csv(p, encoding="utf-8-sig")


def add(key, desc, value, dec, src, where):
    txt = f"{value:.{dec}f}" if isinstance(value, (float, np.floating)) else str(value)
    rows.append({"id": key, "설명": desc, "값": txt, "출처": src, "행/조건": where})


def main():
    # ---- 기존 결과 (1부, 개선 실험)
    ms = pd.read_csv(OLD / "mca_summary.csv", encoding="utf-8-sig")
    ms = ms[ms.classifier == "cv_C"].set_index("model")
    for m in MODELS:
        add(f"clean_{m}", f"{m} Clean 정확도(%)", ms.loc[m, "clean_mean"], 2, "analysis_robustness_.../mca_summary.csv", f"cv_C, {m}")
        add(f"mca_{m}", f"{m} mCA(%)", ms.loc[m, "mCA_mean"], 2, "analysis_robustness_.../mca_summary.csv", f"cv_C, {m}")
    ba = pd.read_csv(MIX / "before_after_summary.csv", encoding="utf-8-sig").set_index("model")
    for m in MODELS:
        add(f"mix_dmca_{m}", f"{m} 혼합 학습 ΔmCA(pp)", ba.loc[m, "delta_mCA_mean"], 2, "analysis_mixed_.../before_after_summary.csv", m)

    # ---- 1-1
    s = rd("mca_nb_summary.csv").set_index("model")
    for m in MODELS:
        add(f"mcanb_{m}", f"{m} mCA_NB(%)", s.loc[m, "mCA_NB_mean"], 2, "mca_nb_summary.csv", m)
        add(f"mcanb_sd_{m}", f"{m} mCA_NB SD", s.loc[m, "mCA_NB_sd"], 2, "mca_nb_summary.csv", m)
    g = rd("mca_nb_gaps.csv").set_index("pair")
    for p in g.index:
        add(f"gap_mca_{p}", f"{p} mCA 격차(pp)", g.loc[p, "gap_mCA"], 2, "mca_nb_gaps.csv", p)
        add(f"gap_nb_{p}", f"{p} mCA_NB 격차(pp)", g.loc[p, "gap_mCA_NB"], 2, "mca_nb_gaps.csv", p)
    pb = rd("mca_nb_pairs_bootstrap.csv")
    nb = pb[pb.metric == "mCA_NB"]
    add("nb_ci_min_low", "mCA_NB 차이 CI 하한의 최솟값(9개 쌍×Seed)", nb.ci95_low.min(), 2, "mca_nb_pairs_bootstrap.csv", "metric=mCA_NB")

    # ---- 1-2
    rv = rd("robustness_vs_carryover_summary.csv")
    for (a, b), q in rv.groupby(["model_a", "model_b"], sort=False):
        vc = q.final_judgment.value_counts()
        for j in ["강건성 우위", "Clean 우위 이월", "불확정", "반대"]:
            add(f"judg_{a}-{b}_{j}", f"{a}−{b} '{j}' 조건 수(/11)", int(vc.get(j, 0)), 0, "robustness_vs_carryover_summary.csv", f"{a}−{b}")
        for r in q.itertuples():
            add(f"dropdiff_{a}-{b}_{r.condition}", f"{a}−{b} {r.condition} Drop 차이(pp)", r.drop_diff_mean, 1,
                "robustness_vs_carryover_summary.csv", f"{a}−{b}, {r.condition}")
            add(f"accdiff_{a}-{b}_{r.condition}", f"{a}−{b} {r.condition} 정확도 차이(pp)", r.acc_diff_mean, 1,
                "robustness_vs_carryover_summary.csv", f"{a}−{b}, {r.condition}")

    # ---- 1-3
    w = rd("class_winner_recall_vs_f1.csv")
    add("rev_recall", "recall 기준 전체 순위 역전 칸", int(w.recall_reversed.sum()), 0, "class_winner_recall_vs_f1.csv", "recall_reversed")
    add("rev_both", "그중 F1에서도 역전", int((w.recall_reversed & w.f1_reversed).sum()), 0, "class_winner_recall_vs_f1.csv", "recall&f1_reversed")
    add("rev_f1_only", "F1에서만 역전", int((~w.recall_reversed & w.f1_reversed).sum()), 0, "class_winner_recall_vs_f1.csv", "f1_reversed only")
    add("win_recall_notD", "recall 1위가 DINOv2가 아닌 칸", int((w.recall_winner != "DINOv2").sum()), 0, "class_winner_recall_vs_f1.csv", "recall_winner")
    add("win_f1_D", "F1 1위가 DINOv2인 칸(/120)", int((w.f1_winner == "DINOv2").sum()), 0, "class_winner_recall_vs_f1.csv", "f1_winner")
    gc = rd("class_f1_gap_by_class.csv")
    for r in gc.itertuples():
        add(f"f1gap_CR_{r._1}", f"{r._1} 평균 F1 격차 CLIP−ResNet50(pp)", r.gap_CLIP_minus_ResNet50, 1, "class_f1_gap_by_class.csv", r._1)
        add(f"f1gap_DC_{r._1}", f"{r._1} 평균 F1 격차 DINOv2−CLIP(pp)", r.gap_DINOv2_minus_CLIP, 1, "class_f1_gap_by_class.csv", r._1)
    add("f1gap_CR_artifact", "CLIP−ResNet50 F1 격차 인공물 4클래스 평균", gc[gc.artifact].gap_CLIP_minus_ResNet50.mean(), 1, "class_f1_gap_by_class.csv", "artifact=True 평균")
    add("f1gap_CR_animal", "CLIP−ResNet50 F1 격차 동물 6클래스 평균", gc[~gc.artifact].gap_CLIP_minus_ResNet50.mean(), 1, "class_f1_gap_by_class.csv", "artifact=False 평균")

    md = rd("supplement_most_dropped_f1.csv")
    add("md_same", "표4-a 가장 많이 떨어진 클래스가 recall·F1에서 같은 칸(/9)", int(md.same_class.sum()), 0, "supplement_most_dropped_f1.csv", "same_class")
    for r in md.itertuples():
        add(f"mdf1_{r.model}_{r.type}", f"{r.model} {r.type} F1 기준 최대 하락 클래스 {r.most_dropped_f1}(pp)", r.drop_pp, 1,
            "supplement_most_dropped_f1.csv", f"{r.model}, {r.type}")

    # ---- 1-4
    ins = rd("instability.csv")
    add("unstable_n", "Seed 일치율 80% 미만 칸 수(/36)", int(ins.unstable_lt80.sum()), 0, "instability.csv", "unstable_lt80")
    for r in ins[ins.unstable_lt80].itertuples():
        add(f"agree_{r.model}_{r.condition}", f"{r.model} {r.condition} Seed 일치율(%)", r.seed_agreement_percent, 1, "instability.csv", f"{r.model}, {r.condition}")
    add("agree_DINOv2_min", "DINOv2 Seed 일치율 최솟값(%)", ins[ins.model == "DINOv2"].seed_agreement_percent.min(), 1, "instability.csv", "DINOv2 min")
    for m in MODELS:
        add(f"entropy_{m}_blur7", f"{m} blur7 예측 엔트로피(bit)", ins[(ins.model == m) & (ins.condition == "blur7")].entropy_bits_mean.iloc[0], 2, "instability.csv", f"{m}, blur7")

    # ---- 2-A
    p = rd("feature_preservation.csv").set_index(["model", "condition"])
    for m in MODELS:
        for c in ["noise5", "noise25", "blur3", "blur7", "dark80"]:
            add(f"P_{m}_{c}", f"{m} {c} 평균 P", p.loc[(m, c), "P_mean"], 2, "feature_preservation.csv", f"{m}, {c}")
            add(f"top1_{m}_{c}", f"{m} {c} 자기 원본 Top-1(%)", p.loc[(m, c), "top1"], 1, "feature_preservation.csv", f"{m}, {c}")
        add(f"srand_{m}", f"{m} Clean s_rand(평균 코사인)", p.loc[(m, "clean0"), "s_rand_mean"], 2, "feature_preservation.csv", f"{m}, clean0")
        sc = p.loc[m].drop("clean0").self_closer_than_class
        add(f"selfclass_min_{m}", f"{m} s_self>s_class 비율 최솟값(%)", sc.min(), 1, "feature_preservation.csv", f"{m}, {sc.idxmin()}")
    rk = rd("supplement_preservation_rank.csv")
    add("P_D_first", "DINOv2 평균 P 1위 조건 수(/11)", int(rk.P_DINOv2_first.sum()), 0, "supplement_preservation_rank.csv", "P_DINOv2_first")
    add("P_R_gt_C", "ResNet50 P > CLIP P 조건 수(/11)", int(rk.P_ResNet_gt_CLIP.sum()), 0, "supplement_preservation_rank.csv", "P_ResNet_gt_CLIP")
    add("top1_R_gt_C", "ResNet50 Top-1 > CLIP Top-1 조건 수(/11)", int(rk.top1_ResNet_gt_CLIP.sum()), 0, "supplement_preservation_rank.csv", "top1_ResNet_gt_CLIP")
    blur = rk[rk.condition.str.startswith("blur")].P_CLIP_minus_ResNet
    noise = rk[rk.condition.str.startswith("noise")].P_CLIP_minus_ResNet
    add("Pdiff_CR_blur", "CLIP−ResNet50 P 차이 Blur 평균", blur.mean(), 3, "supplement_preservation_rank.csv", "blur 3조건 평균")
    add("Pdiff_CR_noise", "CLIP−ResNet50 P 차이 Noise 평균", noise.mean(), 3, "supplement_preservation_rank.csv", "noise 4조건 평균")

    # ---- 2-B
    am = rd("alt_classifiers_mca.csv").set_index(["classifier", "model"])
    for clf in ["LogReg_cvC", "NCM", "kNN10"]:
        for m in MODELS:
            add(f"{clf}_mca_{m}", f"{clf} {m} mCA(%)", am.loc[(clf, m), "mCA_mean"], 1, "alt_classifiers_mca.csv", f"{clf}, {m}")
            add(f"{clf}_nb_{m}", f"{clf} {m} mCA_NB(%)", am.loc[(clf, m), "mCA_NB_mean"], 1, "alt_classifiers_mca.csv", f"{clf}, {m}")
            add(f"{clf}_clean_{m}", f"{clf} {m} Clean(%)", am.loc[(clf, m), "clean_mean"], 1, "alt_classifiers_mca.csv", f"{clf}, {m}")
    dd = rd("drift_direction.csv")
    sub = dd[dd.condition.isin(["noise25", "blur5", "blur7"])]
    add("h3_same", "NCM 최다 = LR 최다 (사례 수)", int(sub.same_top.sum()), 0, "drift_direction.csv", "noise25/blur5/blur7")
    add("h3_total", "H3 사례 총수", len(sub), 0, "drift_direction.csv", "noise25/blur5/blur7")
    co = rd("supplement_concentration.csv").set_index(["model", "condition"])
    for m in MODELS:
        for c in ["noise25", "blur5", "blur7"]:
            add(f"ncmtop_{m}_{c}", f"{m} {c} NCM 최다 클래스 비율(%)", co.loc[(m, c), "ncm_top_share_mean"], 1, "supplement_concentration.csv", f"{m}, {c}")
            add(f"lrtop_{m}_{c}", f"{m} {c} LR 최다 클래스 비율(%)", co.loc[(m, c), "lr_top_share_mean"], 1, "supplement_concentration.csv", f"{m}, {c}")
    mg = rd("class_margin.csv").set_index(["model", "condition"])
    for m in MODELS:
        for c in ["clean0", "noise15", "noise25", "blur3", "blur5", "blur7"]:
            add(f"mneg_{m}_{c}", f"{m} {c} 마진<0 비율(%) (=NCM 오류율)", mg.loc[(m, c), "margin_neg_percent"], 1, "class_margin.csv", f"{m}, {c}")
        for c in ["clean0", "noise25", "blur7"]:
            add(f"margin_{m}_{c}", f"{m} {c} 평균 마진", mg.loc[(m, c), "margin_mean"], 3, "class_margin.csv", f"{m}, {c}")
    sf = rd("supplement_margin_scale_free.csv")
    add("neg_D_lowest", "마진<0 비율이 DINOv2에서 가장 낮은 조건 수(/11)", int((sf.neg_lowest == "DINOv2").sum()), 0, "supplement_margin_scale_free.csv", "neg_lowest")
    add("ratio_D_highest", "Clean 대비 마진 비율이 DINOv2에서 가장 높은 조건 수(/11)", int((sf.ratio_highest == "DINOv2").sum()), 0, "supplement_margin_scale_free.csv", "ratio_highest")

    # ---- 2-D
    rho = rd("preservation_vs_f1_spearman.csv").set_index("model")
    for m in MODELS + ["ALL"]:
        add(f"rho_{m}", f"Spearman ρ(P, F1 하락) {m}", rho.loc[m, "spearman_rho"], 2, "preservation_vs_f1_spearman.csv", m)
    wr = rd("supplement_within_condition_rho_summary.csv").set_index("model")
    for m in MODELS:
        add(f"wrho_med_{m}", f"{m} 조건 내 ρ 중앙값", wr.loc[m, "median_rho"], 2, "supplement_within_condition_rho_summary.csv", m)
        add(f"wrho_n_{m}", f"{m} 조건 내 ρ ≤ −0.3인 조건 수(/11)", int(wr.loc[m, "n_le_m03"]), 0, "supplement_within_condition_rho_summary.csv", m)
    au = rd("auc_preservation_margin.csv")
    add("auc_margin_better", "마진 AUC > P AUC (/33)", int(au.margin_better.sum()), 0, "auc_preservation_margin.csv", "margin_better")
    add("aucP_min", "P AUC 최솟값", au.auc_P.min(), 2, "auc_preservation_margin.csv", "min")
    add("aucP_max", "P AUC 최댓값", au.auc_P.max(), 2, "auc_preservation_margin.csv", "max")
    add("aucM_min", "마진 AUC 최솟값", au.auc_margin.min(), 2, "auc_preservation_margin.csv", "min")
    add("aucM_max", "마진 AUC 최댓값", au.auc_margin.max(), 2, "auc_preservation_margin.csv", "max")
    ml = rd("supplement_mixed_link.csv").set_index(["model", "condition"])
    for m in MODELS:
        for c in ["noise25", "blur7"]:
            add(f"recov_{m}_{c}", f"{m} {c} 혼합 학습 회복 비율(향상/하락)", ml.loc[(m, c), "recovered_fraction"], 2, "supplement_mixed_link.csv", f"{m}, {c}")
            add(f"gain_{m}_{c}", f"{m} {c} 혼합 학습 향상(pp)", ml.loc[(m, c), "gain_pp"], 2, "supplement_mixed_link.csv", f"{m}, {c}")
    mr = rd("supplement_mixed_link_rho.csv").set_index("x")
    add("rho_gain_drop", "ρ(혼합 향상, 원래 하락)", mr.loc["base_drop_pp", "spearman_rho"], 2, "supplement_mixed_link_rho.csv", "base_drop_pp")
    add("rho_gain_P", "ρ(혼합 향상, P)", mr.loc["P_mean", "spearman_rho"], 2, "supplement_mixed_link_rho.csv", "P_mean")

    # ---- 가설 판정
    hj = rd("hypothesis_judgments.csv")
    for r in hj.itertuples():
        add(f"judg_{r.id}", f"{r.id} 판정", r.판정, 0, "hypothesis_judgments.csv", r.id)

    df = pd.DataFrame(rows)
    df.to_csv(A / "key_numbers.csv", index=False, encoding="utf-8-sig")
    lines = ["# key_numbers (TASK v3)", "",
             "슬라이드·보고서에 쓰는 수치와 출처. `build_v3_key_numbers.py`가 CSV에서 직접 만든 표이므로 손으로 고치지 않는다.",
             "출처 경로는 `results/analysis_v3/` 기준(‘analysis_robustness_...’, ‘analysis_mixed_...’은 기존 폴더).", "",
             "| ID | 설명 | 값 | 출처 CSV | 행/조건 |", "|---|---|---|---|---|"]
    lines += [f"| {r.id} | {r.설명} | {r.값} | {r.출처} | {r._5} |" for r in df.itertuples()]
    (A / "key_numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.to_string())


if __name__ == "__main__":
    main()
