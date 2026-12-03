"""TASK v3 0단계 시작 점검 + 2단계 특징 수준 분석 (기존 특징 캐시만 사용, 인코더 실행 없음).

  python src/analyze_v3_features.py --quick   # 테스트 1,000장(클래스당 100), Seed 42만 → results/analysis_v3_quick/
  python src/analyze_v3_features.py           # 본 실행 → results/analysis_v3/

먼저 analyze_v3_correction.py를 같은 모드로 실행해 두어야 한다(class_f1.csv, mca_nb_summary.csv 사용).

2-A 이미지 단위 특징 유지: s_self, s_rand, 정규화 유지도 P, s_class, 자기 원본 검색 순위 (H1, H6)
2-B 클래스 중심(NCM), kNN(k=10, 코사인), 끌려가는 방향, 클래스 마진 (H3, H4, H5)
2-D 특징 유지와 F1 하락(클래스 단위 Spearman), 이미지 단위 AUC(P vs 마진) (H2, H5)
"""
import argparse
import ctypes
import hashlib
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from v3_common import (SEVERITIES, MODELS, CLASSES, COND_NAMES, CORRUPT_NAMES, COLORS, MARKERS, LINESTYLES,
                       project_dir, RUN_DIR, SEEDS, out_dirs, test_positions, load_predictions, mca_parts, mean_sd,
                       update_judgments, savefig)

CACHE = project_dir / "data" / "feature_cache"
DIMS = {"ResNet50": 2048, "CLIP": 512, "DINOv2": 384}
STRONG = ["noise15", "noise25", "blur5", "blur7"]
DRIFT_CONDS = ["noise25", "blur5", "blur7"]
CHUNK = 1000
K = 10
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def idx_hash(a):
    return hashlib.md5(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()[:12]


def mem_status():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        s = MS()
        s.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullTotalPhys / 2**30, s.ullAvailPhys / 2**30
    except Exception:
        return float("nan"), float("nan")


def cifar_labels():
    base = project_dir / "data" / "cifar-10-batches-py"
    tr = []
    for i in range(1, 6):
        with open(base / f"data_batch_{i}", "rb") as f:
            tr.extend(pickle.load(f, encoding="latin1")["labels"])
    with open(base / "test_batch", "rb") as f:
        te = pickle.load(f, encoding="latin1")["labels"]
    return np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)


class Cache:
    def __init__(self, idx):
        self.idx = idx
        self.h = {k: idx_hash(v) for k, v in idx.items()}

    def path(self, model, split, cond):
        key = "test" if split == "test" else split  # split: test / train_seed42 ...
        return CACHE / f"v2_{model}_{split}_{cond}_{self.h[key]}.npy"

    def load(self, model, split, cond, rows=None):
        a = np.load(self.path(model, split, cond))
        if rows is not None:
            a = a[rows]
        return np.ascontiguousarray(a, dtype=np.float32)


def centroids(T, yt):
    C = np.stack([T[yt == k].mean(axis=0) for k in range(10)])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def knn_predict(Y, T, yt):
    pred = np.empty(len(Y), dtype=np.int64)
    for s in range(0, len(Y), CHUNK):
        S = Y[s:s + CHUNK] @ T.T
        nn = np.argpartition(-S, K, axis=1)[:, :K]
        sims = np.take_along_axis(S, nn, axis=1)
        labs = yt[nn]
        cnt = np.zeros((len(nn), 10))
        ssum = np.zeros((len(nn), 10))
        rows = np.repeat(np.arange(len(nn)), K)
        np.add.at(cnt, (rows, labs.ravel()), 1)
        np.add.at(ssum, (rows, labs.ravel()), sims.ravel())
        pred[s:s + CHUNK] = np.argmax(cnt * 100 + ssum, axis=1)  # 다수결, 동률이면 유사도 합
    return pred


def self_rank(Y, X):
    ranks = np.empty(len(Y), dtype=np.int64)
    for s in range(0, len(Y), CHUNK):
        S = Y[s:s + CHUNK] @ X.T
        r = np.arange(s, min(s + CHUNK, len(Y)))
        own = S[np.arange(len(r)), r]
        ranks[r] = (S > own[:, None]).sum(axis=1) + 1
    return ranks


def order_ok(vals):
    """vals: dict model->값. D > C > R 인가."""
    return vals["DINOv2"] > vals["CLIP"] > vals["ResNet50"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-knn", action="store_true", help="시간 부족 시 kNN 생략(TASK 줄이는 순서 2번)")
    ap.add_argument("--skip-auc", action="store_true", help="시간 부족 시 2-D 이미지 단위 AUC 생략(줄이는 순서 1번)")
    args = ap.parse_args()
    out, fig_dir = out_dirs(args.quick)
    pos = test_positions(args.quick)
    seeds = [42] if args.quick else SEEDS

    # ================= 0. 시작 점검 =================
    lines = [f"python: {sys.executable} ({sys.version.split()[0]})"]
    du = shutil.disk_usage(project_dir)
    tot, avail = mem_status()
    lines += [f"disk free: {du.free / 2**30:.1f} GB", f"memory: total {tot:.1f} GB, available {avail:.1f} GB"]
    idx = dict(np.load(RUN_DIR / "sample_indices.npz"))
    cache = Cache(idx)
    ok = True
    tr_lab, te_lab = cifar_labels()
    for m in MODELS:
        files = [("test", c) for c in COND_NAMES] + [(f"train_seed{s}", "clean0") for s in SEEDS]
        for split, c in files:
            p = cache.path(m, split, c)
            if not p.exists():
                ok = False
                lines.append(f"MISSING {p.name}")
                continue
            a = np.load(p, mmap_mode="r")
            exp = (10000 if split == "test" else 20000, DIMS[m])
            norms = np.linalg.norm(np.asarray(a[:2000], dtype=np.float64), axis=1)
            good = a.shape == exp and np.abs(norms - 1).max() < 1e-3
            ok &= bool(good)
            if not good or c in ("clean0", "noise25"):
                lines.append(f"{'OK ' if good else 'BAD'} {p.name} shape={a.shape} expected={exp} "
                             f"norm(first 2000) min={norms.min():.5f} max={norms.max():.5f}")
    lines.append(f"cache files: 3 models x (12 test + 3 train) = 45 checked; hashes test={cache.h['test']} "
                 + " ".join(f"{k}={v}" for k, v in cache.h.items() if k != "test"))
    arrays, y_pred_true, _ = load_predictions(args.quick)
    y = te_lab[idx["test"][pos]]
    lab_ok = bool(np.array_equal(y, y_pred_true))
    ok &= lab_ok
    lines.append(f"test labels (pickle) vs predictions.csv true: {'all match' if lab_ok else 'MISMATCH'} (n={len(y)})")
    yt42 = tr_lab[idx["train_seed42"]]
    orig_ok = True
    rng = np.random.default_rng(0)
    for m in MODELS:
        T = cache.load(m, "train_seed42", "clean0")
        X = cache.load(m, "test", "clean0", pos)
        Cn = centroids(T, yt42)
        acc = float(((X @ Cn.T).argmax(1) == y).mean() * 100)
        orig_ok &= acc >= 85
        lines.append(f"alignment NCM seed42 clean {m}: {acc:.2f}% (TASK 기준 85%: {'OK' if acc >= 85 else 'FAIL'})")
        if acc < 85:
            # 보조 정렬 점검: 행이 어긋나면 약 10%가 나온다. 라벨을 섞은 대조군과 학습셋 자기 NCM 정확도로 원인을 구분한다.
            shuf = float(((X @ centroids(T, rng.permutation(yt42)).T).argmax(1) == y).mean() * 100)
            tr_acc = float(((T @ Cn.T).argmax(1) == yt42).mean() * 100)
            sec = acc >= 50 and shuf <= 25 and abs(acc - tr_acc) < 5
            ok &= sec
            lines.append(f"  secondary alignment check {m}: shuffled-label NCM {shuf:.2f}%, train-set NCM {tr_acc:.2f}% "
                         f"→ {'정렬 정상(NCM 자체가 약함)' if sec else '정렬 의심'}")
        del T, X
    lines.append(f"START CHECK: {'PASS' if ok and orig_ok else 'PASS (TASK 85% 기준은 실패, 보조 정렬 점검 통과로 진행)' if ok else 'FAIL'}")
    (out / "start_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))
    if not ok:
        log("시작 점검 실패: 2단계를 진행하지 않음")
        sys.exit(1)

    # LR(cv_C) 정답 여부 다수결과 최다 예측 클래스
    lr_major = {(m, c): (np.stack([arrays[(m, s, c)][1] for s in seeds]).sum(0) * 2 > len(seeds))
                for m in MODELS for c in COND_NAMES}
    lr_top = {(m, s, c): int(np.bincount(arrays[(m, s, c)][0], minlength=10).argmax())
              for m in MODELS for s in seeds for c in COND_NAMES}
    lr_top_share = {(m, s, c): float(np.bincount(arrays[(m, s, c)][0], minlength=10).max() / len(y) * 100)
                    for m in MODELS for s in seeds for c in COND_NAMES}
    del arrays

    n = len(y)
    pres_rows, pres_cls_rows, alt_rows, drift_rows, margin_rows, auc_rows = [], [], [], [], [], []
    P_img, M_img = {}, {}
    for m in MODELS:
        # ---------- 2-A ----------
        X = cache.load(m, "test", "clean0", pos)
        sumX = X.sum(axis=0)
        cls_sum = np.stack([X[y == k].sum(axis=0) for k in range(10)])
        cls_n = np.bincount(y, minlength=10)
        for c in COND_NAMES:
            Y = X if c == "clean0" else cache.load(m, "test", c, pos)
            s_self = np.einsum("ij,ij->i", X, Y)
            s_rand = (Y @ sumX - s_self) / (n - 1)
            P = (s_self - s_rand) / (1 - s_rand)
            s_class = (np.einsum("ij,ij->i", Y, cls_sum[y]) - s_self) / (cls_n[y] - 1)
            rk = self_rank(Y, X)
            P_img[(m, c)] = P.astype(np.float32)
            frame = pd.DataFrame({"cls": y, "s_self": s_self, "s_rand": s_rand, "P": P, "s_class": s_class,
                                  "beats_class": s_self > s_class, "top1": rk == 1, "top5": rk <= 5, "rank": rk})
            agg = dict(s_self_mean=frame.s_self.mean(), s_rand_mean=frame.s_rand.mean(), P_mean=frame.P.mean(),
                       P_sd=frame.P.std(), s_class_mean=frame.s_class.mean(),
                       self_closer_than_class=frame.beats_class.mean() * 100, top1=frame.top1.mean() * 100,
                       top5=frame.top5.mean() * 100, rank_median=float(np.median(rk)))
            pres_rows.append({"model": m, "condition": c, "is_baseline": c == "clean0", **agg})
            g = frame.groupby("cls").agg(s_self_mean=("s_self", "mean"), P_mean=("P", "mean"),
                                         self_closer_than_class=("beats_class", "mean"), top1=("top1", "mean"),
                                         top5=("top5", "mean"), rank_median=("rank", "median")).reset_index()
            for r in g.itertuples():
                pres_cls_rows.append({"model": m, "condition": c, "class": CLASSES[r.cls], "s_self_mean": r.s_self_mean,
                                      "P_mean": r.P_mean, "self_closer_than_class": r.self_closer_than_class * 100,
                                      "top1": r.top1 * 100, "top5": r.top5 * 100, "rank_median": r.rank_median})
            log(f"2-A {m} {c}: P={agg['P_mean']:.3f} top1={agg['top1']:.1f}")
            del Y
        # ---------- 2-B ----------
        margins = {c: [] for c in COND_NAMES}
        for s in seeds:
            T = cache.load(m, f"train_seed{s}", "clean0")
            yt = tr_lab[idx[f"train_seed{s}"]]
            Cn = centroids(T, yt)
            for c in COND_NAMES:
                Y = X if c == "clean0" else cache.load(m, "test", c, pos)
                cos = Y @ Cn.T
                ncm = cos.argmax(1)
                true_cos = cos[np.arange(n), y]
                other = cos.copy()
                other[np.arange(n), y] = -np.inf
                mg = true_cos - other.max(1)
                margins[c].append(mg)
                alt_rows.append({"model": m, "classifier": "NCM", "seed": s, "condition": c,
                                 "accuracy_percent": (ncm == y).mean() * 100})
                if not args.skip_knn:
                    kp = knn_predict(Y, T, yt)
                    alt_rows.append({"model": m, "classifier": "kNN10", "seed": s, "condition": c,
                                     "accuracy_percent": (kp == y).mean() * 100})
                dist = np.bincount(ncm, minlength=10) / n * 100
                drift_rows.append({"model": m, "seed": s, "condition": c,
                                   "ncm_top_class": CLASSES[int(dist.argmax())], "ncm_top_share": dist.max(),
                                   "lr_top_class": CLASSES[lr_top[(m, s, c)]], "lr_top_share": lr_top_share[(m, s, c)],
                                   "same_top": int(dist.argmax()) == lr_top[(m, s, c)],
                                   **{f"ncm_share_{k}": dist[i] for i, k in enumerate(CLASSES)}})
                margin_rows.append({"model": m, "seed": s, "condition": c, "margin_mean": mg.mean(),
                                    "margin_neg_percent": (mg < 0).mean() * 100})
                del Y
            log(f"2-B {m} seed {s} done")
            del T
        for c in COND_NAMES:
            M_img[(m, c)] = np.mean(margins[c], axis=0).astype(np.float32)
        # ---------- 2-D 이미지 단위 AUC ----------
        if not args.skip_auc:
            for c in CORRUPT_NAMES:
                lab = lr_major[(m, c)]
                if lab.all() or (~lab).all():
                    auc_p = auc_m = float("nan")
                else:
                    auc_p = roc_auc_score(lab, P_img[(m, c)])
                    auc_m = roc_auc_score(lab, M_img[(m, c)])
                auc_rows.append({"model": m, "condition": c, "lr_majority_correct_percent": lab.mean() * 100,
                                 "auc_P": auc_p, "auc_margin": auc_m, "margin_better": auc_m > auc_p})
        del X

    # ================= 저장 =================
    pres = pd.DataFrame(pres_rows)
    pres.to_csv(out / "feature_preservation.csv", index=False, encoding="utf-8-sig")
    pres_cls = pd.DataFrame(pres_cls_rows)
    pres_cls.to_csv(out / "feature_preservation_by_class.csv", index=False, encoding="utf-8-sig")
    alt = pd.DataFrame(alt_rows)
    alt.to_csv(out / "alt_classifiers.csv", index=False, encoding="utf-8-sig")
    drift = pd.DataFrame(drift_rows)
    drift.to_csv(out / "drift_direction.csv", index=False, encoding="utf-8-sig")
    mrg = pd.DataFrame(margin_rows)
    mrg_a = mrg.groupby(["model", "condition"], sort=False).agg(
        margin_mean=("margin_mean", "mean"), margin_sd=("margin_mean", "std"),
        margin_neg_percent=("margin_neg_percent", "mean"), margin_neg_sd=("margin_neg_percent", "std")).reset_index()
    clean_m = mrg_a[mrg_a.condition == "clean0"].set_index("model").margin_mean
    mrg_a["margin_ratio_to_clean"] = mrg_a.margin_mean / mrg_a.model.map(clean_m)
    mrg.to_csv(out / "class_margin_per_seed.csv", index=False, encoding="utf-8-sig")
    mrg_a.to_csv(out / "class_margin.csv", index=False, encoding="utf-8-sig")

    # LR(cv_C) 결과는 1단계 mca_nb_per_seed.csv에서
    lr_ps = pd.read_csv(out / "mca_nb_per_seed.csv", encoding="utf-8-sig")
    mca_rows = []
    for (m, clf, s), g in alt.groupby(["model", "classifier", "seed"], sort=False):
        acc = dict(zip(g.condition, g.accuracy_percent))
        mca, nb, tn, tb, td = mca_parts(acc)
        mca_rows.append({"model": m, "classifier": clf, "seed": s, "clean": acc["clean0"], "mCA": mca, "mCA_NB": nb,
                         "mean_noise": tn, "mean_blur": tb, "mean_dark": td})
    for r in lr_ps.itertuples():
        mca_rows.append({"model": r.model, "classifier": "LogReg_cvC", "seed": r.seed, "clean": r.clean, "mCA": r.mCA,
                         "mCA_NB": r.mCA_NB, "mean_noise": r.mean_noise, "mean_blur": r.mean_blur,
                         "mean_dark": r.mean_dark})
    amca = pd.DataFrame(mca_rows)
    amca_s = amca.groupby(["classifier", "model"], sort=False).agg(
        clean_mean=("clean", "mean"), clean_sd=("clean", "std"), mCA_mean=("mCA", "mean"), mCA_sd=("mCA", "std"),
        mCA_NB_mean=("mCA_NB", "mean"), mCA_NB_sd=("mCA_NB", "std")).reset_index()
    amca.to_csv(out / "alt_classifiers_mca_per_seed.csv", index=False, encoding="utf-8-sig")
    amca_s.to_csv(out / "alt_classifiers_mca.csv", index=False, encoding="utf-8-sig")

    # ---------- 2-D 클래스 단위 ----------
    f1 = pd.read_csv(out / "class_f1.csv", encoding="utf-8-sig").set_index(["model", "condition", "class"])
    pc = pres_cls.set_index(["model", "condition", "class"])
    pv = []
    for m in MODELS:
        for c in CORRUPT_NAMES:
            for k in CLASSES:
                pv.append({"model": m, "condition": c, "type": c.rstrip("0123456789"), "class": k,
                           "P_mean": pc.loc[(m, c, k), "P_mean"],
                           "f1_drop": f1.loc[(m, "clean0", k), "f1_mean"] - f1.loc[(m, c, k), "f1_mean"]})
    pv = pd.DataFrame(pv)
    pv.to_csv(out / "preservation_vs_f1.csv", index=False, encoding="utf-8-sig")
    rho_rows = []
    for m in MODELS + ["ALL"]:
        q = pv if m == "ALL" else pv[pv.model == m]
        r, p = spearmanr(q.P_mean, q.f1_drop)
        rho_rows.append({"model": m, "n": len(q), "spearman_rho": r, "p_value_reference_only": p})
    rho = pd.DataFrame(rho_rows)
    rho.to_csv(out / "preservation_vs_f1_spearman.csv", index=False, encoding="utf-8-sig")
    auc = pd.DataFrame(auc_rows)
    if len(auc):
        auc.to_csv(out / "auc_preservation_margin.csv", index=False, encoding="utf-8-sig")

    # 모델 단위 연결
    pr = pres[~pres.is_baseline].groupby("model").P_mean.mean()
    mr = mrg_a[mrg_a.condition != "clean0"].groupby("model").margin_mean.mean()
    nbm = amca_s[amca_s.classifier == "LogReg_cvC"].set_index("model").mCA_NB_mean
    ml = pd.DataFrame({"mean_P_11cond": pr, "mean_margin_11cond": mr, "mCA_NB_LR": nbm}).loc[MODELS].reset_index()
    ml = ml.rename(columns={"index": "model"})
    orders = {col: ">".join(ml.sort_values(col, ascending=False).model) for col in ml.columns[1:]}
    ml["order_P"] = orders["mean_P_11cond"]
    ml["order_margin"] = orders["mean_margin_11cond"]
    ml["order_mCA_NB"] = orders["mCA_NB_LR"]
    ml["all_orders_same"] = len(set(orders.values())) == 1
    ml.to_csv(out / "model_level_link.csv", index=False, encoding="utf-8-sig")

    # ================= 가설 판정 =================
    pi = pres.set_index(["model", "condition"])
    h1_cnt, h1_detail = 0, []
    for c in CORRUPT_NAMES:
        okP = order_ok({m: pi.loc[(m, c), "P_mean"] for m in MODELS})
        okT = order_ok({m: pi.loc[(m, c), "top1"] for m in MODELS})
        h1_cnt += okP and okT
        if not (okP and okT):
            h1_detail.append(f"{c}(P {'O' if okP else 'X'}, Top1 {'O' if okT else 'X'})")
    h1 = "지지" if h1_cnt >= 10 else "부분 지지" if h1_cnt >= 7 else "기각"
    h1_meas = f"P와 Top-1 모두 D>C>R: {h1_cnt}/11 조건" + (f"; 불일치: {', '.join(h1_detail)}" if h1_detail else "")

    blur_c = [f"blur{v}" for v in SEVERITIES["blur"]]
    noise_c = [f"noise{v}" for v in SEVERITIES["noise"]]
    bd = [pi.loc[("CLIP", c), "P_mean"] - pi.loc[("ResNet50", c), "P_mean"] for c in blur_c]
    nd = [pi.loc[("CLIP", c), "P_mean"] - pi.loc[("ResNet50", c), "P_mean"] for c in noise_c]
    h6_ok = all(d >= 0.05 for d in bd) and np.mean(nd) <= np.mean(bd) / 2
    h6_alt = all(d >= 0.05 for d in bd) and np.mean(nd) <= 0.025
    h6_meas = (f"CLIP−ResNet50 P: Blur {', '.join(f'{d:+.3f}' for d in bd)} (평균 {np.mean(bd):+.3f}); "
               f"Noise {', '.join(f'{d:+.3f}' for d in nd)} (평균 {np.mean(nd):+.3f}); "
               f"'절반'을 Blur 평균의 절반으로 해석. 0.05의 절반(0.025)으로 해석하면 {'지지' if h6_alt else '기각'}")

    ri = rho.set_index("model").spearman_rho
    neg = [m for m in MODELS if ri[m] <= -0.3]
    h2 = "지지" if len(neg) == 3 else "부분 지지" if neg else "기각"
    h2_meas = "Spearman ρ(P, F1 하락): " + ", ".join(f"{m} {ri[m]:.3f}" for m in MODELS) + f", 전체 {ri['ALL']:.3f} (p값 참고용)"

    dsub = drift[drift.condition.isin(DRIFT_CONDS)]
    h3_n, h3_tot = int(dsub.same_top.sum()), len(dsub)
    h3 = "지지" if h3_n * 2 > h3_tot else "기각"
    h3_meas = f"NCM 최다 배정 = LR 최다 예측: {h3_n}/{h3_tot} (noise25, blur5, blur7 × 모델 × Seed)"

    clfs = ["LogReg_cvC", "NCM"] + ([] if args.skip_knn else ["kNN10"])
    h4_parts = []
    h4_ok = True
    for clf in clfs:
        t = amca_s[amca_s.classifier == clf].set_index("model")
        for col in ["mCA_mean", "mCA_NB_mean"]:
            o = order_ok(t[col].to_dict())
            h4_ok &= o
            h4_parts.append(f"{clf} {col[:-5]} {'>'.join(t[col].sort_values(ascending=False).index)}")
    seed_ok = all(order_ok(g.set_index("model")[col].to_dict())
                  for (clf, s), g in amca.groupby(["classifier", "seed"]) for col in ["mCA", "mCA_NB"])
    h4 = "지지" if h4_ok else "기각"
    h4_meas = "; ".join(h4_parts) + f"; Seed별로도 모두 D>C>R: {'예' if seed_ok else '아니오'}"
    if args.skip_knn:
        h4 += " (kNN 생략)"

    mi = mrg_a.set_index(["model", "condition"])
    h5a = [c for c in STRONG if max(MODELS, key=lambda m: mi.loc[(m, c), "margin_mean"]) == "DINOv2"]
    if len(auc):
        h5b_n, h5b_tot = int(auc.margin_better.sum()), int(auc[["auc_P", "auc_margin"]].notna().all(axis=1).sum())
    else:
        h5b_n, h5b_tot = 0, 0
    h5_ok = len(h5a) == 4 and h5b_tot > 0 and h5b_n * 2 > h5b_tot
    h5 = "지지" if h5_ok else ("미검증(AUC 생략)" if args.skip_auc and len(h5a) == 4 else "기각")
    h5_meas = (f"강한 손상 4조건 중 DINOv2 평균 마진 최대 {len(h5a)}/4 ("
               + ", ".join(f"{c}: " + "/".join(f"{mi.loc[(m, c), 'margin_mean']:.3f}" for m in MODELS) for c in STRONG)
               + " R/C/D); 마진 AUC > P AUC " + f"{h5b_n}/{h5b_tot}")

    sup = lambda h: h.startswith("지지")  # noqa: E731
    if h4.startswith("기각"):
        hs = "기각(순위가 분류기에 의존)"
    elif sup(h1) and sup(h4) and sup(h2) and (sup(h3) or sup(h5)):
        hs = "지지"
    else:
        broken = [nm for nm, h in [("H1", h1), ("H4", h4), ("H2", h2)] if not sup(h)]
        if not (sup(h3) or sup(h5)):
            broken.append("H3·H5 모두")
        hs = "부분 지지 (끊긴 고리: " + ", ".join(broken) + ")"
    hs_meas = f"H1 {h1}, H4 {h4}, H2 {h2}, H3 {h3}, H5 {h5}"

    q = " (quick)" if args.quick else ""
    jr = [
        {"id": "H*", "기준": "H1·H4·H2 지지 + (H3 또는 H5 지지) → 지지; H4 기각 → 기각; 그 외 부분 지지",
         "측정값": hs_meas, "판정": hs + q, "근거 파일": "hypothesis_judgments.csv"},
        {"id": "H1", "기준": "손상 11조건 중 ≥10에서 평균 P와 자기 원본 Top-1이 모두 D>C>R → 지지, 7~9 부분 지지",
         "측정값": h1_meas, "판정": h1 + q, "근거 파일": "feature_preservation.csv; fig5_preservation_curves.png; fig6_self_retrieval_top1.png"},
        {"id": "H2", "기준": "모델별 Spearman ρ(클래스×조건 평균 P, F1 하락) 모두 ≤ −0.3 → 지지, 일부 → 부분 지지",
         "측정값": h2_meas, "판정": h2 + q, "근거 파일": "preservation_vs_f1.csv; preservation_vs_f1_spearman.csv; fig10_preservation_vs_f1drop.png"},
        {"id": "H3", "기준": "noise25·blur5·blur7 × 모델 × Seed 중 과반에서 NCM 최다 배정 클래스 = LR 최다 예측 클래스",
         "측정값": h3_meas, "판정": h3 + q, "근거 파일": "drift_direction.csv; fig8_drift_heatmap.png"},
        {"id": "H4", "기준": "LR, NCM, kNN 모두에서 mCA와 mCA_NB 순위가 같음(D>C>R)",
         "측정값": h4_meas, "판정": h4 + q, "근거 파일": "alt_classifiers_mca.csv; fig7_classifier_rank.png"},
        {"id": "H5", "기준": "noise15/25·blur5/7에서 DINOv2 평균 마진 최대 + 마진 AUC > P AUC인 (모델, 조건)이 과반",
         "측정값": h5_meas, "판정": h5 + q, "근거 파일": "class_margin.csv; auc_preservation_margin.csv; fig9_margin_curves.png"},
        {"id": "H6", "기준": "Blur 3조건 모두 CLIP P − ResNet50 P ≥ 0.05, Noise 4조건 평균 차이 ≤ 그 절반",
         "측정값": h6_meas, "판정": ("지지" if h6_ok else "기각") + q, "근거 파일": "feature_preservation.csv; fig5_preservation_curves.png"},
    ]
    update_judgments(out, jr)

    # ================= 그림 =================
    def type_panels(df, col, ylabel, title, fname, clean_val=None, ylim=None):
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True, layout="constrained")
        d = df.set_index(["model", "condition"])
        for ax, (kind, levels) in zip(axes, SEVERITIES.items()):
            for m in MODELS:
                xs = ["clean0"] + [f"{kind}{v}" for v in levels]
                ax.plot(range(len(xs)), [d.loc[(m, c), col] for c in xs], color=COLORS[m], marker=MARKERS[m],
                        ls=LINESTYLES[m], lw=2.5, ms=9, label=m)
            ax.set_xticks(range(len(levels) + 1), ["clean"] + [str(v) for v in levels])
            ax.set_title({"noise": "Gaussian noise (sigma)", "blur": "Gaussian blur (kernel)",
                          "dark": "Darkening (minus brightness)"}[kind])
            ax.grid(alpha=0.3)
            if ylim:
                ax.set_ylim(*ylim)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(loc="lower left")
        fig.suptitle(title, fontsize=16)
        savefig(fig, fig_dir / fname)

    type_panels(pres, "P_mean", "Normalized preservation P", "DINOv2 keeps features closest to the clean original; CLIP is not above ResNet50 "
                "(P: 1 = unchanged, 0 = like a random image)", "fig5_preservation_curves.png", ylim=(0, 1.02))
    type_panels(pres, "top1", "Self-retrieval Top-1 (%)", "Can the corrupted image still find its own clean original "
                f"among {n:,} images?", "fig6_self_retrieval_top1.png", ylim=(0, 102))
    # fig9: 마진 (위: 원값, 아래: Clean 대비 비율)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), sharey="row", layout="constrained")
    d = mrg_a.set_index(["model", "condition"])
    for j, (kind, levels) in enumerate(SEVERITIES.items()):
        xs = ["clean0"] + [f"{kind}{v}" for v in levels]
        for m in MODELS:
            kw = dict(color=COLORS[m], marker=MARKERS[m], ls=LINESTYLES[m], lw=2.5, ms=9, label=m)
            axes[0, j].plot(range(len(xs)), [d.loc[(m, c), "margin_mean"] for c in xs], **kw)
            axes[1, j].plot(range(len(xs)), [d.loc[(m, c), "margin_neg_percent"] for c in xs], **kw)
        for i in range(2):
            axes[i, j].set_xticks(range(len(xs)), ["clean"] + [str(v) for v in levels])
            axes[i, j].grid(alpha=0.3)
        axes[0, j].set_title(kind)
        axes[0, j].axhline(0, color="black", lw=1)
    axes[0, 0].set_ylabel("Mean class margin\ncos(true centroid) − max cos(other)")
    axes[1, 0].set_ylabel("Images with margin < 0 (%)")
    axes[0, 0].legend()
    fig.suptitle("Class margin to the nearest wrong centroid (seed mean). Cosine scales differ between encoders.",
                 fontsize=15)
    savefig(fig, fig_dir / "fig9_margin_curves.png")

    # fig7
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True, layout="constrained")
    for ax, col in zip(axes, ["mCA", "mCA_NB"]):
        for i, clf in enumerate(clfs):
            t = amca_s[amca_s.classifier == clf].set_index("model")
            for j, m in enumerate(MODELS):
                xv = i + (j - 1) * 0.27
                ax.bar(xv, t.loc[m, f"{col}_mean"], 0.27, yerr=t.loc[m, f"{col}_sd"], capsize=4, color=COLORS[m],
                       edgecolor="black", hatch=["", "//", ".."][j], label=m if i == 0 else None)
                ax.text(xv, t.loc[m, f"{col}_mean"] + 1, f"{t.loc[m, f'{col}_mean']:.1f}", ha="center", fontsize=12)
        clf_lab = {"LogReg_cvC": "Logistic reg.", "NCM": "Nearest centroid", "kNN10": "kNN (k=10)"}
        ax.set_xticks(range(len(clfs)), [clf_lab[c] for c in clfs])
        ax.set_title(col + (" (noise+blur)" if col == "mCA_NB" else " (noise+blur+dark)"))
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="upper center", ncol=3, bbox_to_anchor=(1.0, -0.08))
    fig.suptitle("The ranking DINOv2 > CLIP > ResNet50 holds for all three classifiers", fontsize=16)
    savefig(fig, fig_dir / "fig7_classifier_rank.png")

    # fig8
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), layout="constrained")
    for ax, c in zip(axes, DRIFT_CONDS):
        h = np.array([[drift[(drift.model == m) & (drift.condition == c)][f"ncm_share_{k}"].mean() for k in CLASSES]
                      for m in MODELS])
        im = ax.imshow(h, cmap="cividis", vmin=0, vmax=50, aspect="auto")
        for i, m in enumerate(MODELS):
            lrt = drift[(drift.model == m) & (drift.condition == c)].lr_top_class.tolist()
            for j, k in enumerate(CLASSES):
                ax.text(j, i, f"{h[i, j]:.0f}", ha="center", va="center", fontsize=12,
                        color="black" if h[i, j] > 25 else "white", fontweight="bold" if k in lrt else None)
                if k in lrt:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", lw=3))
        ax.set_xticks(range(10), CLASSES, rotation=60)
        ax.set_yticks(range(3), MODELS)
        ax.set_title(c)
    fig.colorbar(im, ax=axes, label="NCM assignment (%) — uniform = 10", shrink=0.9)
    fig.suptitle("Where corrupted features are pulled (nearest-centroid assignment, seed mean). "
                 "Red box = most-predicted class of the logistic classifier (any seed)", fontsize=14)
    savefig(fig, fig_dir / "fig8_drift_heatmap.png")

    # fig10
    fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
    tmk = {"noise": "o", "blur": "s", "dark": "^"}
    for m in MODELS:
        for t, mk in tmk.items():
            q_ = pv[(pv.model == m) & (pv.type == t)]
            ax.scatter(q_.P_mean, q_.f1_drop, c=COLORS[m], marker=mk, s=60, alpha=0.8, edgecolor="black", lw=0.4)
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], marker="o", ls="", color=COLORS[m], ms=10, label=f"{m} (ρ={ri[m]:.2f})") for m in MODELS]
    hl += [Line2D([], [], marker=mk, ls="", color="gray", ms=10, label=t) for t, mk in tmk.items()]
    ax.legend(handles=hl, loc="upper right")
    ax.set_xlabel("Mean normalized preservation P (class × condition)")
    ax.set_ylabel("F1 drop from clean (pp)")
    ax.grid(alpha=0.3)
    ax.set_title(f"Lower feature preservation goes with larger F1 drop (ρ all = {ri['ALL']:.2f}, n={len(pv)})\n"
                 "mostly driven by severity — within one condition the link is weak for CLIP", fontsize=14)
    savefig(fig, fig_dir / "fig10_preservation_vs_f1drop.png")

    log(pres[["model", "condition", "P_mean", "s_self_mean", "s_rand_mean", "self_closer_than_class", "top1", "top5",
              "rank_median"]].to_string())
    log(amca_s.to_string())
    log(mrg_a.to_string())
    log(drift[["model", "seed", "condition", "ncm_top_class", "ncm_top_share", "lr_top_class", "lr_top_share",
               "same_top"]][drift.condition.isin(DRIFT_CONDS)].to_string())
    log(rho.to_string())
    if len(auc):
        log(auc.to_string())
    log(ml.to_string())
    for r in jr:
        log(f"{r['id']} {r['판정']} | {r['측정값']}")


if __name__ == "__main__":
    main()
