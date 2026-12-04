"""발표용 데모: 같은 사진을 망가뜨렸을 때 ResNet50 / CLIP / DINOv2가 각각 무엇으로 읽는지 보여준다.

본 실험과 같은 방식으로 동작한다.
  - 인코더는 고정(사전학습 가중치 그대로), 특징은 L2 정규화
  - 분류기는 Clean 학습 이미지 20,000장(Seed 42)으로 학습한 로지스틱 회귀
    (C는 본 실험의 5-fold CV가 고른 값: ResNet50 10, CLIP 10, DINOv2 1)
  - 손상 함수는 step5_robustness.py의 corrupt()를 그대로 사용

실행 예시
  python demo.py --prepare                     # 발표 전에 한 번: 분류기 준비(특징 캐시가 있으면 수십 초)
  python demo.py                               # 대화형 모드: 손상 종류·강도·이미지를 입력하며 시연
  python demo.py --preset                      # 준비된 예시 4장(blur 7)을 바로 보여줌
  python demo.py --sweep --kind blur --index 168   # 한 장을 강도별로 망가뜨리며 비교
  python demo.py --kind noise --level 25 --index 639 3330
  python demo.py --kind blur --level 7 --random 4
  python demo.py --fast ...                    # 인코더를 돌리지 않고 저장된 특징 캐시로 즉시 예측(백업용)

결과 그림은 results/demo/에 저장되고 창으로도 표시된다(--no-show로 끄기).
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

project_dir = Path(__file__).resolve().parent
CACHE_DIR = project_dir / "data" / "feature_cache"
DEMO_DIR = project_dir / "data" / "demo"
OUT_DIR = project_dir / "results" / "demo"

MODELS = ["ResNet50", "CLIP", "DINOv2"]
SELECTED_C = {"ResNet50": 10.0, "CLIP": 10.0, "DINOv2": 1.0}  # 본 실험 Seed 42에서 CV가 고른 C
TRAIN_SEED = 42
TRAIN_PER_CLASS = 2000
TEST_SEED = 43            # step5_robustness.py: select_indices(test_data, 1000, SEED + 1)
CACHE_VERSION = "v2"
SEVERITIES = {"noise": [5, 10, 15, 25], "blur": [3, 5, 7], "dark": [20, 40, 60, 80]}
# 본 실험(Seed 42)에서 blur7일 때 ResNet50은 bird 등으로 틀리고 CLIP·DINOv2는 맞힌 예시
PRESET = {"kind": "blur", "level": 7, "indices": [168, 216, 235, 1081]}
MODEL_COLORS = {"ResNet50": "#4C72B0", "CLIP": "#DD8452", "DINOv2": "#55A868"}


def log(msg):
    print(msg, flush=True)


def index_hash(indices):
    return hashlib.md5(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:12]


def cache_path(model, split, kind, level, indices):
    return CACHE_DIR / f"{CACHE_VERSION}_{model}_{split}_{kind}{level}_{index_hash(indices)}.npy"


# ---------------------------------------------------------------- 데이터

_datasets = {}


def cifar(train):
    if train not in _datasets:
        from torchvision.datasets import CIFAR10
        _datasets[train] = CIFAR10(root=str(project_dir / "data"), train=train, download=True)
    return _datasets[train]


def classes():
    return cifar(False).classes


# ---------------------------------------------------------------- 분류기

def classifier_path(model):
    return DEMO_DIR / f"classifier_{model}.joblib"


def prepare_classifier(model, fallback_per_class, encoders):
    """Clean 학습 특징으로 로지스틱 회귀를 학습해 저장. 특징 캐시가 있으면 그대로 쓴다."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from step3_evaluate import select_indices

    train = cifar(True)
    idx = select_indices(train, TRAIN_PER_CLASS, TRAIN_SEED)
    path = cache_path(model, f"train_seed{TRAIN_SEED}", "clean", 0, idx)
    if path.exists():
        x = np.load(path)
        source = f"본 실험 특징 캐시 ({path.name}, {len(idx):,}장)"
    else:
        idx = select_indices(train, fallback_per_class, TRAIN_SEED)
        log(f"  [{model}] 특징 캐시가 없어 학습 이미지 {len(idx):,}장의 특징을 새로 추출합니다 (시간이 걸립니다).")
        x = encode(model, [train[int(i)][0] for i in idx], encoders)
        source = f"새로 추출한 특징 ({len(idx):,}장, 본 실험보다 적음)"
    y = np.asarray(train.targets)[idx]
    t0 = time.time()
    clf = LogisticRegression(C=SELECTED_C[model], max_iter=5000, solver="lbfgs").fit(x, y)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "source": source, "C": SELECTED_C[model]}, classifier_path(model))
    log(f"  [{model}] 분류기 준비 완료 (C={SELECTED_C[model]}, {time.time() - t0:.0f}초) — {source}")


def load_classifiers(args, encoders):
    import joblib
    out = {}
    for m in args.models:
        if not classifier_path(m).exists():
            log(f"[{m}] 저장된 분류기가 없어 지금 준비합니다.")
            prepare_classifier(m, args.fallback_train_per_class, encoders)
        out[m] = joblib.load(classifier_path(m))
    return out


# ---------------------------------------------------------------- 특징

def get_encoder(model, encoders):
    if model not in encoders:
        import torch
        from step3_evaluate import load_encoder
        t0 = time.time()
        log(f"  {model} 인코더 불러오는 중...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoders[model] = load_encoder(model, device)
        log(f"  {model} 준비 ({time.time() - t0:.0f}초)")
    return encoders[model]


def encode(model, images, encoders, batch_size=16):
    import torch
    from sklearn.preprocessing import normalize
    enc = get_encoder(model, encoders)
    chunks = []
    for s in range(0, len(images), batch_size):
        with torch.inference_mode():
            chunks.append(enc(images[s:s + batch_size]).cpu().numpy())
    return normalize(np.concatenate(chunks), norm="l2")


_test_pos = {}


def cached_test_features(model, kind, level, indices):
    """--fast: 본 실험이 저장한 테스트 특징 캐시에서 해당 이미지 행만 꺼낸다."""
    from step3_evaluate import select_indices
    if "order" not in _test_pos:
        order = select_indices(cifar(False), 1000, TEST_SEED)
        _test_pos["order"] = order
        _test_pos["pos"] = {int(v): i for i, v in enumerate(order)}
    path = cache_path(model, "test", kind, level, _test_pos["order"])
    if not path.exists():
        raise FileNotFoundError(f"테스트 특징 캐시가 없습니다: {path.name} (--fast 없이 실행하세요)")
    feats = np.load(path, mmap_mode="r")
    return np.asarray(feats[[_test_pos["pos"][int(i)] for i in indices]])


# ---------------------------------------------------------------- 예측

def corrupt_images(indices, kind, level):
    from step5_robustness import corrupt
    test = cifar(False)
    return [corrupt(test[int(i)][0], kind, level, int(i)) for i in indices]


def predict(cases, classifiers, encoders, fast):
    """cases: [(image_index, kind, level)] → 각 case의 {model: (pred, prob, probs)}"""
    results = [dict() for _ in cases]
    for m, pack in classifiers.items():
        clf = pack["clf"]
        if fast:
            x = np.concatenate([cached_test_features(m, k, l, [i]) for i, k, l in cases])
        else:
            imgs = [corrupt_images([i], k, l)[0] for i, k, l in cases]
            x = encode(m, imgs, encoders)
        probs = clf.predict_proba(x)
        for r, p in zip(results, probs):
            j = int(np.argmax(p))
            r[m] = (int(clf.classes_[j]), float(p[j]), p)
    return results


# ---------------------------------------------------------------- 출력

def print_table(cases, results, titles):
    names = classes()
    test = cifar(False)
    log("")
    log(f"{'':<16}" + "".join(f"{m:<22}" for m in results[0]))
    for (i, k, l), res, t in zip(cases, results, titles):
        true = names[test.targets[int(i)]]
        cells = []
        for m, (pred, prob, _) in res.items():
            mark = "O" if names[pred] == true else "X"
            cells.append(f"{mark} {names[pred]} ({prob * 100:.0f}%)")
        log(f"{t:<16}" + "".join(f"{c:<22}" for c in cells) + f"   정답: {true}")
    log("")


def draw(cases, results, titles, header, out_name, show):
    import matplotlib.pyplot as plt
    names = classes()
    test = cifar(False)
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 0.6, 4.6), squeeze=False)
    for ax, (i, k, l), res, t in zip(axes[0], cases, results, titles):
        img = corrupt_images([i], k, l)[0]
        ax.imshow(np.asarray(img), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        true = names[test.targets[int(i)]]
        ax.set_title(f"{t}\ntrue: {true}", fontsize=12)
        for row, (m, (pred, prob, _)) in enumerate(res.items()):
            ok = names[pred] == true
            ax.text(0.5, -0.10 - 0.13 * row, f"{m}: {names[pred]} {prob * 100:.0f}%",
                    transform=ax.transAxes, ha="center", va="top", fontsize=11,
                    color="#1a7f37" if ok else "#cf222e", fontweight="bold" if not ok else "normal")
    fig.suptitle(header, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.subplots_adjust(bottom=0.33)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / out_name
    fig.savefig(path, dpi=150)
    log(f"그림 저장: {path.relative_to(project_dir)}")
    if show:
        plt.show()
    plt.close(fig)


def run_condition(indices, kind, level, classifiers, encoders, args):
    cases = [(int(i), kind, level) for i in indices]
    t0 = time.time()
    results = predict(cases, classifiers, encoders, args.fast)
    titles = [f"#{i} {kind}{level}" for i in indices]
    print_table(cases, results, titles)
    log(f"(예측 {time.time() - t0:.1f}초)")
    draw(cases, results, titles, f"{kind} {level}: green = correct, red = wrong",
         f"demo_{kind}{level}_{'_'.join(map(str, indices))}.png", not args.no_show)


def run_sweep(index, kind, classifiers, encoders, args):
    cases = [(int(index), "clean", 0)] + [(int(index), kind, l) for l in SEVERITIES[kind]]
    results = predict(cases, classifiers, encoders, args.fast)
    titles = ["clean"] + [f"{kind} {l}" for l in SEVERITIES[kind]]
    print_table(cases, results, titles)
    draw(cases, results, titles, f"image #{index}: {kind} from weak to strong",
         f"demo_sweep_{kind}_{index}.png", not args.no_show)


def pick_random(n, seed=None):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(len(cifar(False)), size=n, replace=False).tolist())


def interactive(classifiers, encoders, args):
    log("\n대화형 데모. 예시 입력:")
    log("  blur 7 168 216      → blur 7로 이미지 168, 216 비교")
    log("  noise 25 random 4   → noise 25로 무작위 4장")
    log("  sweep blur 168      → 이미지 168을 blur 3/5/7로 점점 망가뜨리기")
    log("  preset              → 준비된 예시")
    log("  q                   → 종료\n")
    while True:
        try:
            line = input("demo> ").strip().split()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        try:
            if line[0] in ("q", "quit", "exit"):
                break
            if line[0] == "preset":
                run_condition(PRESET["indices"], PRESET["kind"], PRESET["level"], classifiers, encoders, args)
            elif line[0] == "sweep":
                run_sweep(int(line[2]), line[1], classifiers, encoders, args)
            else:
                kind, level = line[0], int(line[1])
                if kind not in SEVERITIES or level not in SEVERITIES[kind]:
                    log(f"강도는 {SEVERITIES} 중에서 고르세요.")
                    continue
                if line[2] == "random":
                    idx = pick_random(int(line[3]) if len(line) > 3 else 4)
                else:
                    idx = [int(v) for v in line[2:]]
                run_condition(idx, kind, level, classifiers, encoders, args)
        except (IndexError, ValueError, KeyError, FileNotFoundError) as e:
            log(f"입력을 확인하세요: {e}")


def main():
    p = argparse.ArgumentParser(description="손상 이미지에서 세 인코더의 예측 비교 데모")
    p.add_argument("--prepare", action="store_true", help="분류기만 준비하고 종료")
    p.add_argument("--preset", action="store_true", help="준비된 예시(blur 7, 4장)")
    p.add_argument("--sweep", action="store_true", help="한 이미지를 강도별로 비교 (--index 1개)")
    p.add_argument("--kind", choices=list(SEVERITIES))
    p.add_argument("--level", type=int)
    p.add_argument("--index", type=int, nargs="+", help="CIFAR-10 테스트 이미지 번호(0~9999)")
    p.add_argument("--random", type=int, help="무작위로 고를 이미지 수")
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--fast", action="store_true", help="인코더 대신 저장된 테스트 특징 캐시 사용(백업용)")
    p.add_argument("--no-show", action="store_true", help="그림 창을 띄우지 않음(파일만 저장)")
    p.add_argument("--fallback-train-per-class", type=int, default=200,
                   help="특징 캐시가 없을 때 새로 추출할 클래스당 학습 이미지 수")
    args = p.parse_args()

    encoders = {}
    if args.prepare:
        for m in args.models:
            prepare_classifier(m, args.fallback_train_per_class, encoders)
        log("준비 완료. 이제 python demo.py 로 시연하세요.")
        return

    classifiers = load_classifiers(args, encoders)
    for m, pack in classifiers.items():
        log(f"[{m}] 분류기: {pack['source']}, C={pack['C']}")
    if not args.fast:
        for m in args.models:  # 시연 중 지연을 줄이려고 인코더를 미리 불러둔다
            get_encoder(m, encoders)

    if args.preset:
        run_condition(PRESET["indices"], PRESET["kind"], PRESET["level"], classifiers, encoders, args)
    elif args.sweep:
        if not (args.kind and args.index):
            p.error("--sweep에는 --kind와 --index가 필요합니다.")
        run_sweep(args.index[0], args.kind, classifiers, encoders, args)
    elif args.kind:
        if args.level not in SEVERITIES[args.kind]:
            p.error(f"--level은 {SEVERITIES[args.kind]} 중 하나여야 합니다.")
        idx = args.index or pick_random(args.random or 4)
        run_condition(idx, args.kind, args.level, classifiers, encoders, args)
    else:
        interactive(classifiers, encoders, args)


if __name__ == "__main__":
    sys.exit(main())
