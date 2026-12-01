"""
make_figures_extra.py
-------------------------------------------------------------
보고서 보완용 그림 2장

[그림 1] 피처와 타겟의 상관계수 (2.2.3절)
    입력 : processed_data.pkl (data_process_full.py 가 만든 파일)

[그림 9] 초반 강세형 vs 후반 강세형 챌린저의 승률 (4.3절)
    입력 : player_summary.csv (extra_analysis.py 가 만든 파일)
    방법 :
      1) 한 라인에서 30경기 이상 치른 챌린저마다 초반(0~10분)·후반(20분~)의
         '1분당 우위 증가량' 평균이 있다.
      2) 같은 라인 챌린저들 사이에서 각각을 표준화한다.
         (표준화 = 평균을 빼고 표준편차로 나눔 → "다른 챌린저보다 얼마나 앞서나")
      3) 초반 값이 후반 값보다 크면 '초반 강세형', 아니면 '후반 강세형'으로 나눈다.
         → 그림 8의 선수 A(초반 강세)와 선수 B(후반 강세)를 가르는 기준을 모든 선수에게 적용
      4) 두 유형이 몇 명 대 몇 명인지 세고, 각 유형이 치른 경기 전체의 승률을 비교한다.
      5) 두 유형의 승률 차이가 우연인지 카이제곱 검정으로 확인한다.

출력 : 화면 출력, player_type.csv,
       figures/fig_feature_corr.png, figures/fig_player_type_winrate.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import chi2_contingency

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
ACCENT, GRAY, GRAY_DARK, GRID = "#1F3A5F", "#B8B8B8", "#6B6B6B", "#E6E6E6"

# ---- 글꼴 (Windows: 맑은 고딕 / 그 외: Noto Sans CJK) ----
for f in font_manager.findSystemFonts():
    if "malgun" in f.lower() or "notosanscjk" in f.lower():
        font_manager.fontManager.addfont(f)
names = {f.name for f in font_manager.fontManager.ttflist}
for n in ["Malgun Gothic", "Noto Sans CJK KR"]:
    if n in names:
        plt.rcParams["font.family"] = n
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})

# =============================================================
# 그림 1 : 피처와 타겟의 상관계수
# =============================================================
FEATURE_KR = {
    "minionDiff": "미니언", "dmgDoneDiff": "가한 피해", "dmgTakenDiff": "받은 피해",
    "soloKillDiff": "솔로킬", "deathDiff": "데스", "jungleMinionDiff": "정글 몬스터",
    "epicMonsterDiff": "에픽 몬스터", "wardPlacedDiff": "와드 설치", "plateDiff": "방패 파괴",
    "roamDiff": "로밍 시간", "adcDmgDoneDiff": "ADC 가한 피해", "duoTakedownDiff": "듀오 킬관여",
    "duoDeathDiff": "듀오 데스",
}
LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]

tables = pd.read_pickle("processed_data.pkl")["tables"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
print("[피처와 타겟의 상관계수]")
for ax, lane in zip(axes, LANES):
    df = tables[lane]
    df = df[df.minute > 0]                      # 0분은 모든 값이 0이라 제외
    feats = [c for c in df.columns if c.endswith("Diff") and not c.startswith("T_")]
    corr = df[feats].corrwith(df["y"]).sort_values()
    print(f"  {lane:<7}: " + ", ".join(f"{FEATURE_KR[k]} {v:+.2f}" for k, v in corr.items()))

    colors = [ACCENT if v > 0 else GRAY for v in corr.values]
    ax.barh([FEATURE_KR[k] for k in corr.index], corr.values, color=colors, height=0.6)
    for i, v in enumerate(corr.values):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.axvline(0, color=GRAY_DARK, lw=0.8)
    ax.set_xlim(-0.9, 0.9)
    ax.set_title(lane)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("상관계수 (+ 같이 오름 / - 반대로 움직임)", fontsize=8.5)
fig.suptitle("그림 1. 라인별 피처와 타겟의 상관계수 (남색: 우위를 만드는 플레이, 회색: 손해를 나타내는 플레이)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIG}/fig_feature_corr.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# =============================================================
# 그림 9 : 초반 강세형 vs 후반 강세형 챌린저의 승률
# =============================================================
players = pd.read_csv("player_summary.csv")
GROUPS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM-ADC", "BOTTOM-SPT"]
GROUP_KR = {"TOP": "TOP", "JUNGLE": "JUNGLE", "MIDDLE": "MIDDLE",
            "BOTTOM-ADC": "BOTTOM\n(원딜)", "BOTTOM-SPT": "BOTTOM\n(서포터)"}

rows = []
for g in GROUPS:
    p = players[players.group == g].copy()
    early_z = (p["초반"] - p["초반"].mean()) / p["초반"].std()
    late_z = (p["후반"] - p["후반"].mean()) / p["후반"].std()
    p["type"] = np.where(early_z > late_z, "초반 강세형", "후반 강세형")
    p["wins"] = p["winrate"] * p["games"]

    counts = []          # 카이제곱 검정용 [이긴 경기, 진 경기]
    for t in ["초반 강세형", "후반 강세형"]:
        s = p[p.type == t]
        wins, games = s.wins.sum(), s.games.sum()
        counts.append([wins, games - wins])
        rows.append({"라인": g, "유형": t, "선수 수": len(s), "경기 수": int(games),
                     "승률": wins / games, "평균 TCI": s.meanTCI.mean()})
    pval = chi2_contingency(np.array(counts))[1]
    rows[-1]["p값"] = rows[-2]["p값"] = pval

result = pd.DataFrame(rows)
result.to_csv("player_type.csv", index=False, encoding="utf-8-sig")
print("\n[초반 강세형 vs 후반 강세형 챌린저]")
print(result.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(GROUPS))
w = 0.36
for k, (t, color) in enumerate([("초반 강세형", GRAY), ("후반 강세형", ACCENT)]):
    r = result[result["유형"] == t].set_index("라인").loc[GROUPS]
    bars = ax.bar(x + (k - 0.5) * w, r["승률"] * 100, w, color=color, label=t)
    for b, (_, row) in zip(bars, r.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                f"{row['승률'] * 100:.1f}%\n({row['선수 수']}명)", ha="center", va="bottom", fontsize=8)
labels = []                 # x축 이름 아래에 p값(차이가 우연일 가능성)을 함께 표시
for g in GROUPS:
    pv = result[result["라인"] == g]["p값"].iloc[0]
    mark = "p < 0.001" if pv < 0.001 else f"p = {pv:.3f}"
    labels.append(f"{GROUP_KR[g]}\n{mark}")
ax.axhline(50, color=GRAY_DARK, lw=0.8, ls="--")
ax.set_ylim(50, 59)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("승률 (%)")
ax.grid(axis="y", color=GRID)
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("그림 9. 초반 강세형과 후반 강세형 챌린저의 승률 (30경기 이상, 해당 유형 선수들의 전체 경기 기준)",
             loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_player_type_winrate.png", dpi=200, bbox_inches="tight")
print("\n저장 : player_type.csv, figures/fig_feature_corr.png, figures/fig_player_type_winrate.png")