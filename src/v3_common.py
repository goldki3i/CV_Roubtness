"""TASK v3 공통 도우미: 경로, 상수, predictions.csv 적재, 가설 판정 기록, 그림 스타일."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_robustness import SEVERITIES, CONDITIONS, MODELS, CLASSES, B, BOOT_SEED, DPI, mean_sd  # noqa: F401

project_dir = Path(__file__).resolve().parent.parent  # src/의 상위 = 저장소 루트
RUN = "robustness_train20000_test10000"
RUN_DIR = project_dir / "results" / RUN
SEEDS = [42, 43, 44]
CORRUPT = CONDITIONS[1:]  # 손상 조건 11개
COND_NAMES = [f"{k}{v}" for k, v in CONDITIONS]
CORRUPT_NAMES = COND_NAMES[1:]
# 기존 그림(analyze_robustness.py)과 같은 모델 색. 색약 대비를 위해 모델별 마커·선 모양도 다르게 둔다.
COLORS = {"ResNet50": "#4C72B0", "CLIP": "#DD8452", "DINOv2": "#55A868"}
MARKERS = {"ResNet50": "o", "CLIP": "s", "DINOv2": "^"}
LINESTYLES = {"ResNet50": "-", "CLIP": "--", "DINOv2": "-."}
HYP_ORDER = ["H*", "Ha", "Hb", "Hc", "H1", "H2", "H3", "H4", "H5", "H6"]

plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                     "legend.fontsize": 13, "xtick.labelsize": 13, "ytick.labelsize": 13})


def out_dirs(quick):
    out = project_dir / "results" / ("analysis_v3_quick" if quick else "analysis_v3")
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    return out, fig


def test_positions(quick):
    """테스트 행 위치. sample_indices의 test는 클래스 순서로 1,000장씩 묶여 있으므로 quick은 10장마다 1장(클래스당 100장)."""
    return np.arange(0, 10000, 10) if quick else np.arange(10000)


def test_order(quick):
    order = np.load(RUN_DIR / "sample_indices.npz")["test"]
    return order[test_positions(quick)]


def load_predictions(quick):
    """predictions.csv -> dict[(model, seed, cond_name)] = (pred_id[n], correct[n]), true_id[n] (image_order 순서)."""
    order = test_order(quick)
    seeds = [42] if quick else SEEDS
    usecols = ["model", "seed", "condition", "level", "image_index", "true", "predicted", "correct"]
    pred = pd.read_csv(RUN_DIR / "predictions.csv", encoding="utf-8-sig", usecols=usecols)
    pred = pred[pred.seed.isin(seeds) & pred.image_index.isin(order)]
    cid = {c: i for i, c in enumerate(CLASSES)}
    pred["cond"] = pred.condition + pred.level.astype(str)
    pred["pred_id"] = pred.predicted.map(cid).astype(np.int16)
    pred["true_id"] = pred.true.map(cid).astype(np.int16)
    arrays = {}
    true_ref = None
    for (m, s, c), g in pred.groupby(["model", "seed", "cond"], sort=False):
        g = g.set_index("image_index").loc[order]
        arrays[(m, int(s), c)] = (g.pred_id.to_numpy(), g.correct.to_numpy().astype(bool))
        t = g.true_id.to_numpy()
        if true_ref is None:
            true_ref = t
        elif not np.array_equal(true_ref, t):
            raise RuntimeError(f"true label mismatch in {(m, s, c)}")
    return arrays, true_ref, seeds


def mca_parts(acc):
    """acc: dict[cond_name] -> 정확도. (mCA, mCA_NB, noise평균, blur평균, dark평균)."""
    t = {k: float(np.mean([acc[f"{k}{v}"] for v in vs])) for k, vs in SEVERITIES.items()}
    return (t["noise"] + t["blur"] + t["dark"]) / 3, (t["noise"] + t["blur"]) / 2, t["noise"], t["blur"], t["dark"]


def update_judgments(out, rows):
    """hypothesis_judgments.csv에서 같은 id를 바꾸고 고정 순서로 저장."""
    path = out / "hypothesis_judgments.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        old = old[~old.id.isin(new.id)]
        new = pd.concat([old, new], ignore_index=True)
    new["_o"] = new.id.map({h: i for i, h in enumerate(HYP_ORDER)})
    new = new.sort_values("_o").drop(columns="_o")
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return new


def savefig(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
