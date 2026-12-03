"""TASK v3: 보고서 수치가 CSV와 일치하는지 코드로 확인 → results/analysis_v3/consistency_check.txt

  python check_v3_consistency.py

대상 문서: REPORT.md의 v3 절(“# 추가 분석 (TASK v3” 이후), PRESENTATION_BRIEF.md, MORNING_REPORT.md의 v3 요약(첫 '---' 전).
방법:
 1) 문서의 숫자 토큰(식별자 안의 숫자 fig1, noise25, H1 등은 제외)을 뽑는다.
 2) A: key_numbers.csv(코드가 CSV에서 만든 값)와 같은 문자열(부호 무시)이면 일치.
    B: 아니면 results/analysis_v3/*.csv, start_check.txt와 기존 분석 CSV의 모든 수치 중, 같은 소수 자릿수로 반올림해 같은 값이 있으면 일치.
    C: 소수 토큰이 A·B 모두 아니면 '불일치'. 정수 토큰은 구조값(장수, Seed, 차원 등)일 수 있어 '정수 미대조'로 따로 나열.
 3) REPORT의 가설 판정표가 hypothesis_judgments.csv와 같은지(ID·판정) 확인.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
A = P / "results" / "analysis_v3"
OLD_DIRS = [P / "results" / "analysis_robustness_train20000_test10000",
            P / "results" / "analysis_mixed_train20000_test10000", P / "results" / "analysis_extra"]
TOK = re.compile(r"(?<![\w.\-/])[-−+]?\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")
STRUCT = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "14", "15", "16", "20", "25", "27",
          "30", "32", "33", "36", "40", "42", "43", "44", "45", "50", "60", "70", "80", "85", "95", "100", "110",
          "120", "200", "224", "330", "384", "512", "2026", "2048", "2,000", "1,000", "10,000", "20,000", "01", "03",
          "04", "00", "02", "05", "06", "07", "08", "09", "13"}


def texts():
    r = (P / "REPORT.md").read_text(encoding="utf-8")
    r = r[r.index("# 추가 분석 (TASK v3"):]
    b = (P / "PRESENTATION_BRIEF.md").read_text(encoding="utf-8")
    m = (P / "MORNING_REPORT.md").read_text(encoding="utf-8")
    m = m[:m.index("\n---\n")]
    return {"REPORT.md(v3)": r, "PRESENTATION_BRIEF.md": b, "MORNING_REPORT.md(v3)": m}


def norm(t):
    return t.replace("−", "-").lstrip("+-").replace(",", "")


def main():
    kn = pd.read_csv(A / "key_numbers.csv", encoding="utf-8-sig")
    reg = {norm(str(v)) for v in kn["값"]}
    pool_vals = []
    files = list(A.glob("*.csv")) + [f for d in OLD_DIRS for f in d.glob("*.csv")]
    for f in files:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy(dtype=float)
            pool_vals.append(v)
    # 시작 점검 결과(start_check.txt)는 CSV가 아니므로 그 안의 숫자도 출처로 쓴다
    sc = (A / "start_check.txt").read_text(encoding="utf-8")
    pool_vals.append(np.array([float(x) for x in re.findall(r"\d+\.\d+", sc)]))
    pool_vals = np.abs(np.concatenate(pool_vals))
    pool = {k: {f"{x:.{k}f}" for x in pool_vals} for k in range(4)}
    # 비율 표기(예: 0.28)를 %로, %를 비율로 쓰는 경우는 따로 맞추지 않는다.

    out = [f"대상 CSV {len(files)}개, key_numbers {len(kn)}개", ""]
    total_bad = 0
    for name, txt in texts().items():
        toks = TOK.findall(txt)
        a = b = 0
        bad, ints = [], []
        for t in toks:
            n = norm(t)
            dec = len(n.split(".")[1]) if "." in n else 0
            if n in reg:
                a += 1
            elif dec <= 3 and n in pool[dec]:
                b += 1
            elif dec == 0:
                if n not in STRUCT:
                    ints.append(t)
            else:
                bad.append(t)
        total_bad += len(bad)
        out += [f"== {name}: 숫자 토큰 {len(toks)}개 / A(key_numbers) {a} / B(CSV 값) {b} / 소수 불일치 {len(bad)} / 정수 미대조 {len(ints)}",
                f"   소수 불일치: {sorted(set(bad)) if bad else '없음'}",
                f"   정수 미대조(구조값·개수 여부 수동 확인): {sorted(set(ints), key=lambda x: float(norm(x))) if ints else '없음'}", ""]

    # 가설 판정표 대조
    hj = pd.read_csv(A / "hypothesis_judgments.csv", encoding="utf-8-sig")
    rep = texts()["REPORT.md(v3)"]
    miss = [r.id for r in hj.itertuples() if f"| {r.id} | **{r.판정}** | {r.측정값} |" not in rep]
    out.append(f"가설 판정표(REPORT) vs hypothesis_judgments.csv: {'모두 일치' if not miss else '불일치 ' + str(miss)}")
    brief = texts()["PRESENTATION_BRIEF.md"]
    mor = texts()["MORNING_REPORT.md(v3)"]
    for h in ["H1", "H3", "H6", "Hb"]:
        j = hj.set_index("id").loc[h, "판정"]
        out.append(f"  {h} 판정 '{j}' — MORNING 요약에 '{h} {j}' 또는 '{h}' 근처 표기 확인: {'예' if (h + ' ' + j) in mor or (h + ' 기각') in mor or (h + '(') in mor else '수동 확인'}")
    out.append("")
    out.append(f"결론: 소수 불일치 {total_bad}개" + (" — 모든 소수 수치가 CSV와 일치" if total_bad == 0 else " — 위 목록 확인 필요"))
    (A / "consistency_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
