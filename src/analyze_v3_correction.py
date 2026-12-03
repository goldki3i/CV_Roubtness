"""TASK v3 1단계: 기존 결과 보정 (predictions.csv만 사용, cv_C).

  python src/analyze_v3_correction.py --quick   # 테스트 1,000장, Seed 42만 → results/analysis_v3_quick/
  python src/analyze_v3_correction.py           # 본 실행 → results/analysis_v3/

1-1 mCA_NB (Dark 제외) — Ha
1-2 정확도 우위 vs 강건성 우위 (Drop 차이 paired bootstrap) — Hb
1-3 클래스별 precision/recall/F1, F1 1위 vs recall 1위 — Hc
1-4 예측 엔트로피, Seed 일치율 (불안정 구간)
bootstrap: analyze_robustness.py와 같은 방식(테스트 이미지 재표집 B=2000, rng seed 2026, Seed별, 95% 백분위 CI).
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

from v3_common import (SEVERITIES, MODELS, CLASSES, B, BOOT_SEED, COND_NAMES, CORRUPT_NAMES, COLORS, MARKERS,
                       LINESTYLES, project_dir, out_dirs, load_predictions, mca_parts, mean_sd, update_judgments,
                       savefig)

# 비교 방향: A = Clean이 더 높은 모델 (A − B)
PAIRS = [("CLIP", "ResNet50"), ("DINOv2", "CLIP"), ("DINOv2", "ResNet50")]
ARTIFACT = ["airplane", "automobile", "ship", "truck"]
STANDARD_RANK = "DINOv2>CLIP>ResNet50"


def boot_weights(n, n_boot=B, seed=BOOT_SEED):
    """analyze_robustness.bootstrap_diff와 같은 난수열의 재표집을 (B, n) 횟수 행렬로 표현."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n), dtype=np.float32)
    for b in range(n_boot):
        w[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w / n


def ci_excludes0(lo, hi):
    return bool(lo > 0 or hi < 0)


def entropy_bits(pred_ids):
    p = np.bincount(pred_ids, minlength=10) / len(pred_ids)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out, fig_dir = out_dirs(args.quick)
    arrays, y, seeds = load_predictions(args.quick)
    n = len(y)
    print(f"images={n}, seeds={seeds}", flush=True)
    cidx = {c: i for i, c in enumerate(COND_NAMES)}

    # ---------------- 1-1 mCA_NB ----------------
    rows = []
    for m in MODELS:
        for s in seeds:
            acc = {c: arrays[(m, s, c)][1].mean() * 100 for c in COND_NAMES}
            mca, mca_nb, tn, tb, td = mca_parts(acc)
            rows.append({"model": m, "seed": s, "clean": acc["clean0"], "mCA": mca, "mCA_NB": mca_nb,
                         "mean_noise": tn, "mean_blur": tb, "mean_dark": td})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "mca_nb_per_seed.csv", index=False, encoding="utf-8-sig")
    summ = []
    for m in MODELS:
        g = per_seed[per_seed.model == m]
        r = {"model": m}
        for col in ["clean", "mCA", "mCA_NB", "mean_noise", "mean_blur", "mean_dark"]:
            r[f"{col}_mean"], r[f"{col}_sd"] = mean_sd(g[col])
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "mca_nb_summary.csv", index=False, encoding="utf-8-sig")

    # paired bootstrap: 조건별 정확도 차이, Drop 차이, mCA, mCA_NB 차이
    W = boot_weights(n)
    lin = {}  # 지표 이름 -> 12개 조건에 대한 선형 결합 계수
    for c in COND_NAMES:
        lin[f"acc_{c}"] = np.eye(12)[cidx[c]]
    for c in CORRUPT_NAMES:
        lin[f"drop_{c}"] = np.eye(12)[cidx["clean0"]] - np.eye(12)[cidx[c]]
    tmean = {k: np.mean([np.eye(12)[cidx[f"{k}{v}"]] for v in vs], axis=0) for k, vs in SEVERITIES.items()}
    lin["mCA"] = (tmean["noise"] + tmean["blur"] + tmean["dark"]) / 3
    lin["mCA_NB"] = (tmean["noise"] + tmean["blur"]) / 2
    names = list(lin)
    L = np.stack([lin[k] for k in names])  # (지표, 12)
    pair_rows = []
    for a, b in PAIRS:
        for s in seeds:
            da = np.stack([arrays[(a, s, c)][1] for c in COND_NAMES]).astype(np.float32)
            db = np.stack([arrays[(b, s, c)][1] for c in COND_NAMES]).astype(np.float32)
            diff = da - db  # (12, n)
            boot = (W @ diff.T) * 100  # (B, 12)
            boot_m = boot @ L.T  # (B, 지표)
            point = (diff.mean(axis=1) * 100) @ L.T
            lo, hi = np.percentile(boot_m, [2.5, 97.5], axis=0)
            for j, k in enumerate(names):
                pair_rows.append({"model_a": a, "model_b": b, "seed": s, "metric": k, "diff_pp": point[j],
                                  "ci95_low": lo[j], "ci95_high": hi[j],
                                  "ci_excludes_0": ci_excludes0(lo[j], hi[j])})
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(out / "paired_bootstrap_all_metrics.csv", index=False, encoding="utf-8-sig")
    nb = pairs_df[pairs_df.metric.isin(["mCA", "mCA_NB"])]
    nb.to_csv(out / "mca_nb_pairs_bootstrap.csv", index=False, encoding="utf-8-sig")

    # Ha 판정
    rank_same = []
    for s in seeds:
        g = per_seed[per_seed.seed == s].set_index("model")
        rank_same.append(list(g.sort_values("mCA_NB", ascending=False).index) == ["DINOv2", "CLIP", "ResNet50"])
    sm = summ.set_index("model")
    gap_rows = []
    for a, b in PAIRS:
        g_mca = sm.loc[a, "mCA_mean"] - sm.loc[b, "mCA_mean"]
        g_nb = sm.loc[a, "mCA_NB_mean"] - sm.loc[b, "mCA_NB_mean"]
        gap_rows.append({"pair": f"{a}-{b}", "gap_mCA": g_mca, "gap_mCA_NB": g_nb, "nb_larger": g_nb > g_mca})
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(out / "mca_nb_gaps.csv", index=False, encoding="utf-8-sig")
    ha_ok = all(rank_same) and bool(gaps.nb_larger.all())
    ha_meas = (f"mCA_NB 순위 D>C>R Seed {sum(rank_same)}/{len(seeds)}; 격차 mCA→mCA_NB "
               + ", ".join(f"{r.pair} {r.gap_mCA:.2f}→{r.gap_mCA_NB:.2f}" for r in gaps.itertuples()))

    # ---------------- 1-2 강건성 우위 vs Clean 우위 이월 ----------------
    rv = []
    for a, b in PAIRS:
        for c in CORRUPT_NAMES:
            per = []
            for s in seeds:
                q = pairs_df[(pairs_df.model_a == a) & (pairs_df.model_b == b) & (pairs_df.seed == s)]
                acc_r = q[q.metric == f"acc_{c}"].iloc[0]
                dr = q[q.metric == f"drop_{c}"].iloc[0]
                # Drop 차이 = Drop_A − Drop_B. (diff 행렬이 A−B 정확도라서 drop_ 지표 = (cleanA−cleanB) − (condA−condB))
                drop_sig = ci_excludes0(dr.ci95_low, dr.ci95_high)
                acc_sig = ci_excludes0(acc_r.ci95_low, acc_r.ci95_high)
                if drop_sig and dr.diff_pp < 0:
                    j = "강건성 우위"
                elif acc_sig and not drop_sig:
                    j = "Clean 우위 이월"
                elif acc_r.diff_pp > 0 and drop_sig and dr.diff_pp > 0:
                    j = "반대"
                else:
                    j = "기타"
                per.append(j)
                rv.append({"model_a": a, "model_b": b, "condition": c, "seed": s,
                           "acc_diff_pp": acc_r.diff_pp, "acc_ci_low": acc_r.ci95_low, "acc_ci_high": acc_r.ci95_high,
                           "drop_diff_pp": dr.diff_pp, "drop_ci_low": dr.ci95_low, "drop_ci_high": dr.ci95_high,
                           "seed_judgment": j})
            final = per[0] if len(set(per)) == 1 else "불확정"
            for r in rv[-len(seeds):]:
                r["final_judgment"] = final
    rv = pd.DataFrame(rv)
    rv.to_csv(out / "robustness_vs_carryover.csv", index=False, encoding="utf-8-sig")
    rv_final = rv.groupby(["model_a", "model_b", "condition"], sort=False).agg(
        acc_diff_mean=("acc_diff_pp", "mean"), drop_diff_mean=("drop_diff_pp", "mean"),
        final_judgment=("final_judgment", "first")).reset_index()
    rv_final.to_csv(out / "robustness_vs_carryover_summary.csv", index=False, encoding="utf-8-sig")
    cr = rv_final[(rv_final.model_a == "CLIP") & (rv_final.model_b == "ResNet50")].set_index("condition")
    noise_c = [f"noise{v}" for v in SEVERITIES["noise"]]
    blur_c = [f"blur{v}" for v in SEVERITIES["blur"]]
    hb_noise = int((cr.loc[noise_c, "final_judgment"] == "Clean 우위 이월").sum())
    hb_blur = int((cr.loc[blur_c, "final_judgment"] == "강건성 우위").sum())
    hb_ok = hb_noise >= 3 and hb_blur == 3
    hb_meas = (f"CLIP−ResNet50 Noise 이월 {hb_noise}/4 ("
               + ", ".join(f"{c}:{cr.loc[c, 'final_judgment']}" for c in noise_c)
               + f"); Blur 강건성 우위 {hb_blur}/3 (" + ", ".join(f"{c}:{cr.loc[c, 'final_judgment']}" for c in blur_c) + ")")

    # ---------------- 1-3 클래스별 F1 ----------------
    f1_rows = []
    for m in MODELS:
        for s in seeds:
            for c in COND_NAMES:
                p = arrays[(m, s, c)][0].astype(np.int64)
                cm = np.bincount(y.astype(np.int64) * 10 + p, minlength=100).reshape(10, 10)
                tp = np.diag(cm).astype(float)
                pc, tc = cm.sum(axis=0), cm.sum(axis=1)
                prec = np.divide(tp, pc, out=np.zeros(10), where=pc > 0) * 100
                rec = tp / tc * 100
                f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(10), where=(prec + rec) > 0)
                for k in range(10):
                    f1_rows.append({"model": m, "seed": s, "condition": c, "class": CLASSES[k],
                                    "precision": prec[k], "recall": rec[k], "f1": f1[k],
                                    "pred_share": pc[k] / n * 100})
    f1s = pd.DataFrame(f1_rows)
    f1s.to_csv(out / "class_f1_per_seed.csv", index=False, encoding="utf-8-sig")
    f1a = f1s.groupby(["model", "condition", "class"], sort=False).agg(
        precision_mean=("precision", "mean"), precision_sd=("precision", "std"),
        recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"), pred_share_mean=("pred_share", "mean")).reset_index()
    f1a.to_csv(out / "class_f1.csv", index=False, encoding="utf-8-sig")
    macro = f1s.groupby(["model", "seed", "condition"], sort=False)["f1"].mean().reset_index()
    macro = macro.groupby(["model", "condition"], sort=False)["f1"].agg(["mean", "std"]).reset_index()
    macro.columns = ["model", "condition", "macro_f1_mean", "macro_f1_sd"]
    macro.to_csv(out / "macro_f1.csv", index=False, encoding="utf-8-sig")

    win_rows = []
    fi = f1a.set_index(["model", "condition", "class"])
    for c in COND_NAMES:
        for k in CLASSES:
            f = {m: fi.loc[(m, c, k), "f1_mean"] for m in MODELS}
            r = {m: fi.loc[(m, c, k), "recall_mean"] for m in MODELS}
            fo = sorted(MODELS, key=f.get, reverse=True)
            ro = sorted(MODELS, key=r.get, reverse=True)
            win_rows.append({"condition": c, "class": k, "is_corrupt": c != "clean0",
                             "f1_winner": fo[0], "f1_second": fo[1], "f1_gap_1st_2nd": f[fo[0]] - f[fo[1]],
                             "f1_rank": ">".join(fo), "recall_winner": ro[0], "recall_rank": ">".join(ro),
                             "winner_differs": fo[0] != ro[0],
                             "recall_reversed": ">".join(ro) != STANDARD_RANK,
                             "f1_reversed": ">".join(fo) != STANDARD_RANK,
                             **{f"f1_{m}": f[m] for m in MODELS}, **{f"recall_{m}": r[m] for m in MODELS}})
    win = pd.DataFrame(win_rows)
    win.to_csv(out / "class_winner_recall_vs_f1.csv", index=False, encoding="utf-8-sig")
    n_rrev = int(win.recall_reversed.sum())
    n_both = int((win.recall_reversed & win.f1_reversed).sum())
    n_rwin = int((win.recall_winner != "DINOv2").sum())
    n_rwin_f1 = int(((win.recall_winner != "DINOv2") & (win.f1_winner != "DINOv2")).sum())
    hc_ok = n_rrev > 0 and n_both <= n_rrev / 3
    hc_meas = (f"recall 기준 역전(전체 순위≠D>C>R) {n_rrev}칸 중 F1에서도 역전 {n_both}칸 "
               f"({n_both / max(n_rrev, 1):.2f}); F1에서만 새로 역전 {int((~win.recall_reversed & win.f1_reversed).sum())}칸; "
               f"보조: recall 1위≠DINOv2 {n_rwin}칸 중 F1 1위≠DINOv2 {n_rwin_f1}칸")
    # 클래스별 손상 11조건 평균 F1 격차
    gap_cls = []
    for k in CLASSES:
        w = win[(win["class"] == k) & win.is_corrupt]
        gap_cls.append({"class": k, "artifact": k in ARTIFACT,
                        "gap_CLIP_minus_ResNet50": (w.f1_CLIP - w.f1_ResNet50).mean(),
                        "gap_DINOv2_minus_CLIP": (w.f1_DINOv2 - w.f1_CLIP).mean(),
                        "gap_DINOv2_minus_ResNet50": (w.f1_DINOv2 - w.f1_ResNet50).mean(),
                        "clip_f1_wins_over_resnet_n11": int((w.f1_CLIP > w.f1_ResNet50).sum()),
                        "f1_winner_CLIP_n11": int((w.f1_winner == "CLIP").sum()),
                        "f1_winner_ResNet50_n11": int((w.f1_winner == "ResNet50").sum())})
    gap_cls = pd.DataFrame(gap_cls)
    gap_cls.to_csv(out / "class_f1_gap_by_class.csv", index=False, encoding="utf-8-sig")

    # ---------------- 1-4 불안정 구간 ----------------
    inst = []
    for m in MODELS:
        for c in COND_NAMES:
            ents = [entropy_bits(arrays[(m, s, c)][0]) for s in seeds]
            preds = np.stack([arrays[(m, s, c)][0] for s in seeds])
            agree = float((preds == preds[0]).all(axis=0).mean() * 100) if len(seeds) > 1 else float("nan")
            top = [int(np.bincount(arrays[(m, s, c)][0], minlength=10).argmax()) for s in seeds]
            share = [float(np.bincount(arrays[(m, s, c)][0], minlength=10).max() / n * 100) for s in seeds]
            e_m, e_sd = mean_sd(ents)
            inst.append({"model": m, "condition": c, "entropy_bits_mean": e_m, "entropy_bits_sd": e_sd,
                         "entropy_pooled_bits": entropy_bits(preds.ravel()),
                         "seed_agreement_percent": agree,
                         "unstable_lt80": bool(agree < 80) if len(seeds) > 1 else False,
                         "top_pred_class_by_seed": "/".join(CLASSES[t] for t in top),
                         "top_pred_share_by_seed": "/".join(f"{v:.1f}" for v in share)})
    inst = pd.DataFrame(inst)
    inst.to_csv(out / "instability.csv", index=False, encoding="utf-8-sig")
    # 시범 계산(results/analysis_extra/)과 대조
    cmp_lines = []
    ex = project_dir / "results" / "analysis_extra"
    if not args.quick and (ex / "seed_prediction_agreement.csv").exists():
        ea = pd.read_csv(ex / "seed_prediction_agreement.csv", encoding="utf-8-sig").set_index("cond")
        ee = pd.read_csv(ex / "prediction_entropy.csv", encoding="utf-8-sig").set_index("cond")
        ii = inst.set_index(["model", "condition"])
        da = max(abs(ea.loc[c, m] - ii.loc[(m, c), "seed_agreement_percent"]) for m in MODELS for c in COND_NAMES)
        de_mean = max(abs(ee.loc[c, m] - ii.loc[(m, c), "entropy_bits_mean"]) for m in MODELS for c in COND_NAMES)
        de_pool = max(abs(ee.loc[c, m] - ii.loc[(m, c), "entropy_pooled_bits"]) for m in MODELS for c in COND_NAMES)
        cmp_lines = [f"analysis_extra 대조: Seed 일치율 최대 차이 {da:.3f}pp, "
                     f"엔트로피 최대 차이(Seed별 평균 {de_mean:.3f} / 3 Seed 합산 {de_pool:.3f} bit)"]
        (out / "instability_vs_analysis_extra.txt").write_text("\n".join(cmp_lines) + "\n", encoding="utf-8")

    # ---------------- 그림 ----------------
    # fig1
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    x = np.arange(len(MODELS))
    for j, (col, lab, hatch) in enumerate([("mCA", "mCA (noise+blur+dark)", ""), ("mCA_NB", "mCA_NB (noise+blur)", "//")]):
        vals = [sm.loc[m, f"{col}_mean"] for m in MODELS]
        sds = [sm.loc[m, f"{col}_sd"] for m in MODELS]
        bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, yerr=sds, capsize=5, color=[COLORS[m] for m in MODELS],
                      edgecolor="black", hatch=hatch, alpha=1.0 if j == 0 else 0.65, label=lab)
        for xi, v in zip(x + (j - 0.5) * 0.38, vals):
            ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=14)
    ax.set_xticks(x, MODELS)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(handles=[Patch(facecolor="white", edgecolor="black", label="mCA (with dark)"),
                       Patch(facecolor="white", edgecolor="black", hatch="//", label="mCA_NB (noise+blur only)")],
              loc="upper left")
    gtxt = "  ".join(f"{r.pair}: {r.gap_mCA:.1f}→{r.gap_mCA_NB:.1f}pp" for r in gaps.itertuples())
    ax.set_title("Removing Dark keeps the ranking and widens every gap\n" + gtxt, fontsize=13)
    savefig(fig, fig_dir / "fig1_mca_vs_mca_nb.png")

    # fig2
    sym = {"강건성 우위": "R", "Clean 우위 이월": "C", "반대": "X", "기타": "-", "불확정": "?"}
    mat = np.array([[rv_final[(rv_final.model_a == a) & (rv_final.model_b == b) & (rv_final.condition == c)].drop_diff_mean.iloc[0]
                     for c in CORRUPT_NAMES] for a, b in PAIRS])
    jm = [[rv_final[(rv_final.model_a == a) & (rv_final.model_b == b) & (rv_final.condition == c)].final_judgment.iloc[0]
           for c in CORRUPT_NAMES] for a, b in PAIRS]
    vmax = np.abs(mat).max()
    fig, ax = plt.subplots(figsize=(16, 5.2), layout="constrained")
    im = ax.imshow(mat, cmap="PuOr", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(PAIRS)):
        for j in range(len(CORRUPT_NAMES)):
            ax.text(j, i, f"{sym[jm[i][j]]}\n{mat[i, j]:+.1f}", ha="center", va="center", fontsize=14,
                    color="white" if abs(mat[i, j]) > 0.6 * vmax else "black", fontweight="bold")
    ax.set_xticks(range(len(CORRUPT_NAMES)), CORRUPT_NAMES, rotation=0)
    ax.set_yticks(range(len(PAIRS)), [f"{a} − {b}" for a, b in PAIRS])
    for xl in (3.5, 6.5):
        ax.axvline(xl, color="black", lw=2)
    fig.colorbar(im, ax=ax, label="Drop_A − Drop_B (pp)\n(negative = A loses less)")
    ax.set_title("Where is the advantage real robustness (R) vs. carried-over clean accuracy (C)?\n"
                 "R: Drop diff CI<0 · C: accuracy diff sig., Drop diff CI∋0 · X: opposite · ?: seeds disagree",
                 fontsize=14)
    savefig(fig, fig_dir / "fig2_drop_diff_heatmap.png")

    # fig3
    fig, ax = plt.subplots(figsize=(17, 9), layout="constrained")
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(11.5, -0.5)
    for i, c in enumerate(COND_NAMES):
        for j, k in enumerate(CLASSES):
            w = win[(win.condition == c) & (win["class"] == k)].iloc[0]
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=COLORS[w.f1_winner], alpha=0.85,
                                   edgecolor="black" if w.winner_differs else "white",
                                   lw=3.5 if w.winner_differs else 1))
            ax.text(j, i, f"{w.f1_winner[0]} +{w.f1_gap_1st_2nd:.1f}", ha="center", va="center", fontsize=12,
                    color="black")
    ax.set_xticks(range(10), CLASSES, rotation=30)
    ax.set_yticks(range(12), COND_NAMES)
    ax.legend(handles=[Patch(facecolor=COLORS[m], label=f"{m} ({m[0]})") for m in MODELS]
              + [Patch(facecolor="white", edgecolor="black", lw=3, label="F1 winner ≠ recall winner")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    ax.set_title(f"Per-class F1 winner (cell: winner initial, F1 gap to 2nd in pp). "
                 f"Recall-based rank reversals {n_rrev} → also reversed in F1: {n_both}", fontsize=14)
    savefig(fig, fig_dir / "fig3_class_f1_winner.png")

    # fig3b
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    x = np.arange(10)
    ax.bar(x - 0.2, gap_cls.gap_CLIP_minus_ResNet50, 0.4, color=COLORS["CLIP"], edgecolor="black",
           label="CLIP − ResNet50")
    ax.bar(x + 0.2, gap_cls.gap_DINOv2_minus_CLIP, 0.4, color=COLORS["DINOv2"], edgecolor="black", hatch="//",
           label="DINOv2 − CLIP")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x, [f"{k}*" if k in ARTIFACT else k for k in CLASSES], rotation=30)
    ax.set_ylabel("Mean F1 gap over 11 corruptions (pp)")
    ax.legend()
    ax.set_title("Per-class F1 gap averaged over 11 corrupted conditions (* = man-made object class)")
    savefig(fig, fig_dir / "fig3b_class_f1_gap.png")

    # fig4
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), layout="constrained")
    for m in MODELS:
        t = inst[inst.model == m].set_index("condition").loc[COND_NAMES]
        kw = dict(color=COLORS[m], marker=MARKERS[m], ls=LINESTYLES[m], lw=2.2, ms=8, label=m)
        axes[0].plot(range(12), t.entropy_bits_mean, **kw)
        axes[1].plot(range(12), t.seed_agreement_percent, **kw)
    axes[0].axhline(np.log2(10), color="gray", ls=":", lw=1.5)
    axes[0].text(0, np.log2(10) + 0.02, "max log2(10)=3.32", fontsize=12, color="gray")
    axes[0].set_ylabel("Prediction entropy (bit)")
    axes[0].set_title("Prediction distribution entropy (lower = collapse)")
    axes[1].axhline(80, color="crimson", ls=":", lw=2)
    axes[1].text(0, 80.8, "80% = unstable threshold", fontsize=12, color="crimson")
    axes[1].set_ylabel("Same prediction in all 3 seeds (%)")
    axes[1].set_title("Seed agreement of the linear classifier")
    for ax in axes:
        ax.set_xticks(range(12), COND_NAMES, rotation=45)
        for xl in (0.5, 4.5, 7.5):
            ax.axvline(xl, color="black", lw=1, alpha=0.4)
        ax.grid(alpha=0.3)
    axes[1].legend()
    savefig(fig, fig_dir / "fig4_instability.png")

    # ---------------- 가설 기록 ----------------
    jr = [
        {"id": "Ha", "기준": "3 Seed 모두 mCA_NB 순위 D>C>R, 모델 쌍 3개 모두 mCA_NB 격차 > mCA 격차(Seed 평균)",
         "측정값": ha_meas, "판정": "지지" if ha_ok else "기각", "근거 파일": "mca_nb_summary.csv; mca_nb_gaps.csv; fig1_mca_vs_mca_nb.png"},
        {"id": "Hb", "기준": "CLIP−ResNet50: Noise 4조건 중 ≥3 'Clean 우위 이월', Blur 3조건 모두 '강건성 우위'(3 Seed 일치 판정)",
         "측정값": hb_meas, "판정": "지지" if hb_ok else "기각", "근거 파일": "robustness_vs_carryover.csv; fig2_drop_diff_heatmap.png"},
        {"id": "Hc", "기준": "recall 기준 역전 칸 중 F1에서도 역전인 칸 ≤ 1/3",
         "측정값": hc_meas, "판정": "지지" if hc_ok else "기각", "근거 파일": "class_winner_recall_vs_f1.csv; fig3_class_f1_winner.png"},
    ]
    if args.quick:
        for r in jr:
            r["판정"] += " (quick)"
    update_judgments(out, jr)

    print(summ.to_string())
    print(gaps.to_string())
    print(rv_final.to_string())
    print(gap_cls.to_string())
    print(inst[["model", "condition", "entropy_bits_mean", "seed_agreement_percent", "top_pred_class_by_seed",
                "top_pred_share_by_seed"]].to_string())
    for r in jr:
        print(r["id"], r["판정"], "|", r["측정값"])
    for l in cmp_lines:
        print(l)


if __name__ == "__main__":
    main()
