"""
extra_analysis.py
-------------------------------------------------------------
보고서 보완용 추가 분석 (두 가지)

[A] 3.2.1절 보완 : 모델 오차가 경기 시간대별로 어떻게 달라지는가
      초반(1~10분) / 중반(11~20분) / 후반(21분~) 구간마다
      RMSE(예측 오차)와 정답의 평균 크기를 비교한다.

[B] 4.4절 추가 : 한 라인 안에서 챌린저끼리 우열 가리기
      1) 경기 기록에서 "어느 경기, 어느 라인, 어느 진영에 어떤 챌린저가 있었는지" 표를 만든다.
      2) 챌린저 한 명마다 그 라인에서 치른 경기들의 평균 TCI, 승률, 시간대별 우위를 구한다.
      3) 승률 순위와 TCI 순위를 비교하고,
         "경기를 반으로 나눴을 때 앞 절반과 뒤 절반의 값이 얼마나 비슷한가"(일관성)를
         승률과 TCI 중 어느 쪽이 더 높은지 본다.
         → 일관성이 높을수록 운보다 실력을 잘 나타내는 지표이다.
      4) 시간대별 우위로 선수 유형(초반형/중반형/후반형)을 나눈다.

입력 : tci_result.csv, match_data 폴더(match_N.json), match_0.json, puuid_challengers.txt
출력 : 화면 출력, error_by_phase.csv, player_summary.csv,
       figures/fig7_player_scatter.png, figures/fig8_player_profile.png
※ 소환사 이름은 보고서에 쓰지 않고 "선수 A, B"처럼 익명으로 표시한다.
"""
import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
PHASES = ["초반", "중반", "후반"]
MIN_GAMES = 30          # 한 라인에서 이 경기 수 이상 치른 챌린저만 분석 (경기가 적으면 평균이 운에 흔들림)
FOCUS_LANE = "TOP"      # 그림 8(선수 프로필 예시)에 쓸 라인
MAP_FILE = "challenger_map.csv"   # 챌린저 위치 표 (한 번 만들면 다음부터는 다시 읽지 않음)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("figures", exist_ok=True)

# -------------------------------------------------------------
# 0. TCI 결과 읽기
#    한 행 = 한 경기 · 한 라인 · 한 진영 · 한 분
# -------------------------------------------------------------
print("tci_result.csv 읽는 중... (1~2분)")
tci = pd.read_csv("tci_result.csv",
                  usecols=["matchId", "lane", "side", "minute", "y", "TCI", "win"])


# =============================================================
# [A] 시간대별 모델 오차
# =============================================================
def phase_of(minute):
    return np.where(minute <= 10, "초반", np.where(minute <= 20, "중반", "후반"))

tci["phase"] = phase_of(tci["minute"].values)
rows = []
for lane in LANES:
    for ph in PHASES:
        s = tci[(tci.lane == lane) & (tci.phase == ph)]
        err = s.y - s.TCI
        rows.append({"라인": lane, "구간": ph,
                     "RMSE": np.sqrt((err ** 2).mean()),
                     "정답 크기(평균 |y|)": s.y.abs().mean(),
                     "R2": 1 - (err ** 2).sum() / ((s.y - s.y.mean()) ** 2).sum()})
err_tab = pd.DataFrame(rows)
err_tab.to_csv("error_by_phase.csv", index=False, encoding="utf-8-sig")
print("\n[A] 시간대별 오차 (MLP, 처음 보는 경기 기준)")
print(err_tab.round(3).to_string(index=False))


# =============================================================
# [B] 한 라인 안에서 챌린저끼리 우열 가리기
# =============================================================
# -------------------------------------------------------------
# B-1. 챌린저 위치 표 : matchId, lane, side, role, puuid
#      경기 파일(match_N.json)만 읽는다. 타임라인은 필요 없다.
# -------------------------------------------------------------
def build_challenger_map():
    with open("puuid_challengers.txt", "r", encoding="utf-8") as f:
        challengers = set(f.read().splitlines())
    files = ["match_0.json"] if os.path.exists("match_0.json") else []
    for name in os.listdir("match_data"):
        if re.fullmatch(r"match_\d+\.json", name):
            files.append(os.path.join("match_data", name))

    out = []
    for i, path in enumerate(files, 1):
        with open(path, "r", encoding="utf-8") as f:
            matches = json.load(f)
        for m in matches:
            mid = m["metadata"]["matchId"]
            for p in m["info"]["participants"]:
                if p["puuid"] not in challengers:
                    continue
                pos = p["teamPosition"]
                if pos in ("TOP", "JUNGLE", "MIDDLE"):
                    lane, role = pos, pos
                elif pos == "BOTTOM":
                    lane, role = "BOTTOM", "ADC"
                elif pos == "UTILITY":
                    lane, role = "BOTTOM", "SPT"
                else:
                    continue
                side = "blue" if p["teamId"] == 100 else "red"
                out.append((mid, lane, side, role, p["puuid"]))
        if i % 100 == 0:
            print(f"  경기 파일 {i}/{len(files)} 읽음")
    cmap = pd.DataFrame(out, columns=["matchId", "lane", "side", "role", "puuid"]).drop_duplicates()
    cmap.to_csv(MAP_FILE, index=False, encoding="utf-8-sig")
    return cmap

if os.path.exists(MAP_FILE):
    cmap = pd.read_csv(MAP_FILE)
else:
    print("\n챌린저 위치 표 만드는 중... (경기 파일 전체를 읽어서 몇 분 걸림, 처음 한 번만)")
    cmap = build_challenger_map()

# -------------------------------------------------------------
# B-2. 한 경기 · 한 라인 · 한 진영마다 평균 TCI와 시간대별 1분당 우위 증가량
#      (phase_analysis.py 와 같은 방법)
# -------------------------------------------------------------
wide = tci.pivot_table(index=["matchId", "lane", "side"], columns="minute", values="TCI")
last_minute = wide.notna().iloc[:, ::-1].idxmax(axis=1)
last_tci = wide.ffill(axis=1).iloc[:, -1]
game = pd.DataFrame(index=wide.index)
game["meanTCI"] = wide.mean(axis=1)
game["초반"] = wide[10] / 10
game["중반"] = (wide[20] - wide[10]) / 10
late_len = last_minute - 20
game["후반"] = ((last_tci - wide[20]) / late_len).where(late_len > 0)
game = game.reset_index()
win = tci.groupby(["matchId", "lane", "side"]).win.first().reset_index()
game = game.merge(win, on=["matchId", "lane", "side"])

# 챌린저가 있었던 칸만 남기고 누구인지 붙인다
pg = game.merge(cmap, on=["matchId", "lane", "side"])      # 한 행 = 한 챌린저의 한 경기
pg["group"] = np.where(pg.lane == "BOTTOM", "BOTTOM-" + pg.role, pg.lane)

# -------------------------------------------------------------
# B-3. 선수별 요약 + 일관성 비교
#      일관성 : 선수마다 경기를 홀수번째/짝수번째로 반씩 나눠 각각 평균을 구하고,
#               선수들 사이에서 두 절반 값의 상관계수를 본다.
#               1에 가까우면 "어느 경기를 골라 봐도 그 선수의 값이 비슷하다" = 운에 덜 흔들림
# -------------------------------------------------------------
GROUPS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM-ADC", "BOTTOM-SPT"]
summary_rows = []
players_all = []
print(f"\n[B] 한 라인에서 {MIN_GAMES}경기 이상 치른 챌린저 분석")
for g in GROUPS:
    d = pg[pg.group == g].sort_values("matchId").copy()
    cnt = d.groupby("puuid").matchId.transform("count")
    d = d[cnt >= MIN_GAMES]
    d["half"] = d.groupby("puuid").cumcount() % 2

    players = d.groupby("puuid").agg(games=("matchId", "count"), winrate=("win", "mean"),
                                     meanTCI=("meanTCI", "mean"), 초반=("초반", "mean"),
                                     중반=("중반", "mean"), 후반=("후반", "mean")).reset_index()
    players["group"] = g
    halves = d.groupby(["puuid", "half"])[["meanTCI", "win"]].mean().unstack("half")
    rel_tci = halves["meanTCI"][0].corr(halves["meanTCI"][1])
    rel_win = halves["win"][0].corr(halves["win"][1])
    spearman = players.winrate.rank().corr(players.meanTCI.rank())

    # 선수 유형 : 같은 라인 선수들의 평균과 비교해, 가장 많이 앞선 구간 (표준화해서 비교)
    z = (players[PHASES] - players[PHASES].mean()) / players[PHASES].std()
    players["유형"] = z.idxmax(axis=1) + "형"
    players_all.append(players)

    summary_rows.append({"라인": g, "선수 수": len(players), "평균 경기 수": players.games.mean(),
                         "일관성_TCI": rel_tci, "일관성_승률": rel_win,
                         "승률-TCI 순위 상관": spearman,
                         "유형 분포": players["유형"].value_counts().to_dict()})

summary = pd.DataFrame(summary_rows)
players_all = pd.concat(players_all, ignore_index=True)
players_all.drop(columns="puuid").to_csv("player_summary.csv", index=False, encoding="utf-8-sig")
print(summary.round(3).to_string(index=False))

# 라인별 TCI 상위 10명 : 승률로는 몇 위인지 함께 출력
for g in GROUPS:
    p = players_all[players_all.group == g].copy()
    p["TCI 순위"] = p.meanTCI.rank(ascending=False).astype(int)
    p["승률 순위"] = p.winrate.rank(ascending=False, method="min").astype(int)
    top = p.sort_values("TCI 순위").head(10)
    print(f"\n[{g}] TCI 상위 10명 (전체 {len(p)}명)")
    print(top[["TCI 순위", "승률 순위", "games", "winrate", "meanTCI", "초반", "중반", "후반", "유형"]]
          .round(3).to_string(index=False))

# -------------------------------------------------------------
# B-4. 그림 7 : 선수별 승률 vs 평균 TCI (라인별)
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, g in zip(axes, ["TOP", "JUNGLE", "MIDDLE", "BOTTOM-ADC"]):
    p = players_all[players_all.group == g]
    ax.scatter(p.winrate * 100, p.meanTCI, s=14, color="#1F3A5F", alpha=0.7)
    ax.axhline(0, color="#6B6B6B", lw=0.8)
    ax.axvline(50, color="#6B6B6B", lw=0.8, ls="--")
    r = summary.loc[summary["라인"] == g, "승률-TCI 순위 상관"].iloc[0]
    ax.set_title(f"{g}  (순위 상관 {r:.2f})", fontweight="bold")
    ax.set_xlabel("승률 (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#E6E6E6")
axes[0].set_ylabel("선수 평균 TCI")
fig.suptitle(f"그림 10. 챌린저 한 명 = 점 하나 : 승률과 평균 TCI ({MIN_GAMES}경기 이상)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig("figures/fig7_player_scatter.png", dpi=200, bbox_inches="tight")

# -------------------------------------------------------------
# B-5. 그림 8 : FOCUS_LANE 상위 선수 중, 평균 TCI는 비슷하지만 유형이 다른 두 선수
#      TCI 상위 20명 안에서 '초반 z가 가장 큰 선수'와 '후반 z가 가장 큰 선수'를 고른다.
# -------------------------------------------------------------
p = players_all[players_all.group == FOCUS_LANE].copy()
z = (p[PHASES] - p[PHASES].mean()) / p[PHASES].std()
top20 = p.meanTCI.rank(ascending=False) <= 20
a = (z["초반"] - z["후반"])[top20].idxmax()
b = (z["후반"] - z["초반"])[top20].idxmax()
lane_avg = p[PHASES].mean()

fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.plot(range(3), lane_avg.values, color="#B8B8B8", marker="o", lw=2, label="같은 라인 챌린저 평균")
ax.plot(range(3), p.loc[a, PHASES].values, color="#1F3A5F", marker="o", lw=2.4,
        label=f"선수 A (평균 TCI {p.loc[a, 'meanTCI']:+.2f}, 승률 {p.loc[a, 'winrate']:.0%})")
ax.plot(range(3), p.loc[b, PHASES].values, color="#1F3A5F", marker="s", lw=2.4, ls="--",
        label=f"선수 B (평균 TCI {p.loc[b, 'meanTCI']:+.2f}, 승률 {p.loc[b, 'winrate']:.0%})")
ax.axhline(0, color="#6B6B6B", lw=0.8)
ax.set_xticks(range(3))
ax.set_xticklabels(["초반\n0~10분", "중반\n10~20분", "후반\n20분~"])
ax.set_ylabel("1분당 우위 증가량 (TCI)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#E6E6E6")
ax.legend(frameon=False, fontsize=8)
ax.set_title(f"그림 8. {FOCUS_LANE} 상위 챌린저 두 명의 시간대별 프로필", loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig("figures/fig8_player_profile.png", dpi=200, bbox_inches="tight")

print(f"\n[그림 8 선수] ({FOCUS_LANE})")
print(p.loc[[a, b], ["games", "winrate", "meanTCI", "초반", "중반", "후반", "유형"]].round(4).to_string())
print("\n저장 : error_by_phase.csv, player_summary.csv, figures/fig7_player_scatter.png, figures/fig8_player_profile.png")