import glob
import os
import re

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="채널 마케팅 대시보드", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHANNEL_DIR = os.path.join(BASE_DIR, "data", "channel")
APPSFLYER_DIR = os.path.join(BASE_DIR, "data", "appsflyer")
BUDGET_PATH = os.path.join(BASE_DIR, "data", "budget_targets.csv")

# 채널 데이터의 채널명 <-> 앱스플라이어 미디어소스 매핑 (CLAUDE.md §3-1)
CHANNEL_TO_MEDIASOURCE = {
    "구글": "googleadwords_int",
    "메타": "Facebook Ads",
    "네이버": "naver_search",
}
MEDIASOURCE_TO_CHANNEL = {v: k for k, v in CHANNEL_TO_MEDIASOURCE.items()}

# CLAUDE.md §4: 채널 리포트 vs AF 구매수 격차 임시 허용 범위
GAP_THRESHOLD = 0.20

# CLAUDE.md §5: {소재타입}_{혜택/테마}_{시즌}_{AB옵션}_{버전}
CREATIVE_PATTERN = re.compile(
    r"^(?P<type>[A-Z]+)_(?P<theme>.+?)_(?P<season>[^_]+?)(?:_(?P<ab>[AB]))?_(?P<version>v\d+)$"
)


def parse_creative(name: str) -> dict:
    m = CREATIVE_PATTERN.match(str(name))
    if not m:
        return {"소재타입": "기타", "혜택": name, "시즌": "", "ab": None, "버전": "", "base_key": name}
    d = m.groupdict()
    base_key = f"{d['type']}_{d['theme']}_{d['season']}_{d['version']}"
    return {
        "소재타입": d["type"],
        "혜택": d["theme"],
        "시즌": d["season"],
        "ab": d["ab"],
        "버전": d["version"],
        "base_key": base_key,
    }


def _files_signature(folder: str):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    return tuple((f, os.path.getmtime(f)) for f in files)


@st.cache_data
def load_folder(folder: str, signature: tuple) -> pd.DataFrame:
    files = [f for f, _ in signature]
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_csv(f, encoding="utf-8-sig") for f in files]
    return pd.concat(dfs, ignore_index=True)


@st.cache_data
def load_budget_targets(mtime_key: float):
    if not os.path.exists(BUDGET_PATH):
        return None
    return pd.read_csv(BUDGET_PATH, encoding="utf-8-sig")


@st.cache_data
def build_merged(channel_sig: tuple, af_sig: tuple):
    channel_df = load_folder(CHANNEL_DIR, channel_sig)
    af_df = load_folder(APPSFLYER_DIR, af_sig)

    if channel_df.empty or af_df.empty:
        return channel_df, af_df, pd.DataFrame()

    channel_df = channel_df.rename(columns={"일": "날짜"})
    af_df = af_df.rename(columns={"일": "날짜", "미디어소스": "채널_원본"})

    af_df["채널"] = af_df["채널_원본"].map(MEDIASOURCE_TO_CHANNEL).fillna(af_df["채널_원본"])

    join_keys = ["날짜", "채널", "캠페인", "그룹", "소재"]

    merged = pd.merge(
        channel_df,
        af_df,
        on=join_keys,
        how="outer",
        suffixes=("_채널", "_AF"),
        indicator=True,
    )

    merged["날짜"] = pd.to_datetime(merged["날짜"])

    # 파생 지표
    merged["CTR(%)"] = (merged["클릭_채널"] / merged["노출"] * 100).round(2)
    merged["CVR_채널(%)"] = (merged["구매_채널"] / merged["클릭_채널"] * 100).round(2)
    merged["CPA_채널"] = (merged["비용"] / merged["구매_채널"]).round(0)
    merged["ROAS_채널(%)"] = (merged["구매매출_채널"] / merged["비용"] * 100).round(1)

    merged["CPA_AF"] = (merged["비용"] / merged["구매_AF"]).round(0)
    merged["CVR_AF(%)"] = (merged["구매_AF"] / merged["클릭_채널"] * 100).round(2)
    merged["ROAS_AF(%)"] = (merged["구매매출_AF"] / merged["비용"] * 100).round(1)

    merged["구매_격차(AF-채널)"] = merged["구매_AF"] - merged["구매_채널"]

    parsed = merged["소재"].apply(parse_creative).apply(pd.Series)
    merged = pd.concat([merged, parsed], axis=1)

    return channel_df, af_df, merged


def compute_gap_alerts(df: pd.DataFrame, threshold: float = GAP_THRESHOLD):
    g = df.groupby("채널", as_index=False).agg(구매_채널=("구매_채널", "sum"), 구매_AF=("구매_AF", "sum"))
    g = g[g["구매_채널"] > 0]
    g["격차율"] = ((g["구매_AF"] - g["구매_채널"]) / g["구매_채널"]).round(3)
    return g[g["격차율"].abs() > threshold]


def weekly_resample(df: pd.DataFrame, value_cols: list) -> pd.DataFrame:
    wk = df.set_index("날짜").groupby("채널")[value_cols].resample("W").sum().reset_index()
    return wk


st.title("📊 채널 x 앱스플라이어 통합 마케팅 대시보드")

col_refresh, col_info = st.columns([1, 5])
with col_refresh:
    if st.button("🔄 새로고침 (신규 파일 반영)"):
        st.cache_data.clear()
        st.rerun()

channel_sig = _files_signature(CHANNEL_DIR)
af_sig = _files_signature(APPSFLYER_DIR)
budget_mtime = os.path.getmtime(BUDGET_PATH) if os.path.exists(BUDGET_PATH) else 0

with col_info:
    st.caption(
        f"channel 파일 {len(channel_sig)}개 · appsflyer 파일 {len(af_sig)}개 "
        f"불러옴 (data/channel, data/appsflyer 폴더에 파일을 추가하면 새로고침 버튼으로 자동 반영됩니다)"
    )

if not channel_sig or not af_sig:
    st.warning("data/channel 또는 data/appsflyer 폴더에 CSV 파일이 없습니다.")
    st.stop()

channel_df, af_df, merged = build_merged(channel_sig, af_sig)
budget_df = load_budget_targets(budget_mtime)

if merged.empty:
    st.warning("데이터를 불러왔지만 조인 결과가 비어 있습니다. 컬럼명을 확인해주세요.")
    st.stop()

n_days = merged["날짜"].nunique()

# ---------------- 사이드바 필터 (Tab2~4 공통) ----------------
st.sidebar.header("필터 (오늘 탭 제외)")

min_date, max_date = merged["날짜"].min(), merged["날짜"].max()
date_range = st.sidebar.date_input(
    "날짜 범위", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

channels = sorted(merged["채널"].dropna().unique())
sel_channels = st.sidebar.multiselect("채널", channels, default=channels)

campaigns = sorted(merged["캠페인"].dropna().unique())
sel_campaigns = st.sidebar.multiselect("캠페인", campaigns, default=campaigns)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start, end = min_date, max_date

f = merged[
    (merged["날짜"] >= start)
    & (merged["날짜"] <= end)
    & (merged["채널"].isin(sel_channels))
    & (merged["캠페인"].isin(sel_campaigns))
]

tab1, tab2, tab3, tab4 = st.tabs(["🚨 오늘", "💰 예산배분", "🎨 소재운영", "📈 주간리뷰"])

# =====================================================================
# TAB 1. 오늘 — 이상 감지 (필터 무시, 항상 최신 날짜 기준)
# =====================================================================
with tab1:
    all_dates = sorted(merged["날짜"].unique())
    today = all_dates[-1]
    st.subheader(f"오늘 기준: {pd.Timestamp(today).strftime('%Y-%m-%d')}")

    gaps = compute_gap_alerts(merged[merged["날짜"] == today])
    if not gaps.empty:
        for _, row in gaps.iterrows():
            st.error(
                f"⚠️ **{row['채널']}** 채널: 채널 리포트 구매 {row['구매_채널']:.0f}건 vs "
                f"AF 구매 {row['구매_AF']:.0f}건 (격차 {row['격차율']*100:+.1f}%, 허용범위 ±{GAP_THRESHOLD*100:.0f}% 초과)"
            )
    else:
        st.success(f"✅ 모든 채널이 격차 허용범위(±{GAP_THRESHOLD*100:.0f}%) 이내입니다.")

    today_df = merged[merged["날짜"] == today]
    k1, k2, k3, k4 = st.columns(4)
    ctr = today_df["클릭_채널"].sum() / today_df["노출"].sum() * 100 if today_df["노출"].sum() else 0
    cvr = today_df["구매_AF"].sum() / today_df["클릭_채널"].sum() * 100 if today_df["클릭_채널"].sum() else 0
    cpa = today_df["비용"].sum() / today_df["구매_AF"].sum() if today_df["구매_AF"].sum() else 0
    roas = today_df["구매매출_AF"].sum() / today_df["비용"].sum() * 100 if today_df["비용"].sum() else 0

    if n_days >= 2:
        yday = all_dates[-2]
        yday_df = merged[merged["날짜"] == yday]
        ctr_y = yday_df["클릭_채널"].sum() / yday_df["노출"].sum() * 100 if yday_df["노출"].sum() else 0
        cvr_y = yday_df["구매_AF"].sum() / yday_df["클릭_채널"].sum() * 100 if yday_df["클릭_채널"].sum() else 0
        cpa_y = yday_df["비용"].sum() / yday_df["구매_AF"].sum() if yday_df["구매_AF"].sum() else 0
        roas_y = yday_df["구매매출_AF"].sum() / yday_df["비용"].sum() * 100 if yday_df["비용"].sum() else 0
        k1.metric("CTR", f"{ctr:.2f}%", f"{ctr-ctr_y:+.2f}%p (전일대비)")
        k2.metric("CVR(AF)", f"{cvr:.2f}%", f"{cvr-cvr_y:+.2f}%p (전일대비)")
        k3.metric("CPA(AF)", f"₩{cpa:,.0f}", f"{cpa-cpa_y:+,.0f} (전일대비)", delta_color="inverse")
        k4.metric("ROAS(AF)", f"{roas:.1f}%", f"{roas-roas_y:+.1f}%p (전일대비)")
    else:
        k1.metric("CTR", f"{ctr:.2f}%")
        k2.metric("CVR(AF)", f"{cvr:.2f}%")
        k3.metric("CPA(AF)", f"₩{cpa:,.0f}")
        k4.metric("ROAS(AF)", f"{roas:.1f}%")
        st.info("ℹ️ 데이터가 1일치뿐이라 전일 대비 변화율은 표시되지 않습니다. 다음 날 데이터가 추가되면 자동으로 나타납니다.")

    st.divider()
    st.subheader("급등락 소재 TOP5 (전일 대비 CTR 변화)")
    if n_days >= 2:
        piv = merged[merged["날짜"].isin([today, all_dates[-2]])].groupby(["소재", "날짜"], as_index=False).agg(
            노출=("노출", "sum"), 클릭_채널=("클릭_채널", "sum")
        )
        piv["CTR"] = piv["클릭_채널"] / piv["노출"] * 100
        wide = piv.pivot(index="소재", columns="날짜", values="CTR")
        wide.columns = ["어제", "오늘"] if len(wide.columns) == 2 else wide.columns
        if {"어제", "오늘"}.issubset(wide.columns):
            wide["변화(%p)"] = (wide["오늘"] - wide["어제"]).round(2)
            top5 = wide.reindex(wide["변화(%p)"].abs().sort_values(ascending=False).index).head(5)
            st.dataframe(top5, width="stretch")
        else:
            st.info("어제/오늘 데이터 매칭에 필요한 소재가 부족합니다.")
    else:
        st.info("ℹ️ 2일 이상 데이터가 쌓이면 이 표가 자동으로 채워집니다.")

# =====================================================================
# TAB 2. 예산배분
# =====================================================================
with tab2:
    st.subheader("채널 × 캠페인목적 ROAS 히트맵")
    if "캠페인목적" in f.columns:
        heat = f.groupby(["채널", "캠페인목적"], as_index=False).agg(
            비용=("비용", "sum"), 구매매출_AF=("구매매출_AF", "sum")
        )
        heat["ROAS(%)"] = (heat["구매매출_AF"] / heat["비용"] * 100).round(1)
        heat_wide = heat.pivot(index="채널", columns="캠페인목적", values="ROAS(%)")
        fig_heat = px.imshow(
            heat_wide, text_auto=True, color_continuous_scale="RdYlGn", aspect="auto",
            labels=dict(color="ROAS(%)"), title="채널 × 캠페인목적 ROAS(AF 기준)"
        )
        st.plotly_chart(fig_heat, width="stretch")
    else:
        st.info("캠페인목적 컬럼이 없어 히트맵을 표시할 수 없습니다.")

    st.divider()
    st.subheader("예산 소진율")
    if budget_df is not None:
        spend = f.groupby("캠페인", as_index=False).agg(누적비용=("비용", "sum"))
        merged_budget = pd.merge(spend, budget_df, on="캠페인", how="left")
        merged_budget["소진율(%)"] = (merged_budget["누적비용"] / merged_budget["월예산"] * 100).round(1)
        st.caption("⚠️ 월예산은 data/budget_targets.csv의 예시값입니다 — 실제 예산으로 교체해주세요.")
        st.dataframe(merged_budget, width="stretch")
        fig_budget = px.bar(
            merged_budget, x="캠페인", y="소진율(%)", title="캠페인별 예산 소진율(%)", color="소진율(%)",
            color_continuous_scale="RdYlGn_r",
        )
        st.plotly_chart(fig_budget, width="stretch")
    else:
        st.info("data/budget_targets.csv가 없어 소진율을 계산할 수 없습니다. 캠페인별 비용 추이만 표시합니다.")
        cost_trend = f.groupby(["날짜", "캠페인"], as_index=False).agg(비용=("비용", "sum"))
        fig_cost = px.line(cost_trend, x="날짜", y="비용", color="캠페인", markers=True, title="캠페인별 비용 추이")
        st.plotly_chart(fig_cost, width="stretch")

    st.divider()
    st.subheader("그룹(타겟 세그먼트)별 CPA 비교")
    by_group = f.groupby("그룹", as_index=False).agg(비용=("비용", "sum"), 구매_AF=("구매_AF", "sum"))
    by_group["CPA(AF)"] = (by_group["비용"] / by_group["구매_AF"]).round(0)
    fig_group = px.bar(by_group.sort_values("CPA(AF)"), x="그룹", y="CPA(AF)", title="그룹별 CPA(AF 기준, 낮을수록 좋음)", color="그룹")
    st.plotly_chart(fig_group, width="stretch")

# =====================================================================
# TAB 3. 소재운영
# =====================================================================
with tab3:
    st.subheader("소재 수명 곡선 (날짜별 CTR)")
    if n_days >= 2:
        life = f.groupby(["소재", "날짜"], as_index=False).agg(노출=("노출", "sum"), 클릭_채널=("클릭_채널", "sum"))
        life["CTR(%)"] = (life["클릭_채널"] / life["노출"] * 100).round(2)
        fig_life = px.line(life, x="날짜", y="CTR(%)", color="소재", markers=True, title="소재별 CTR 추이")
        st.plotly_chart(fig_life, width="stretch")
    else:
        st.info("ℹ️ 2일 이상 데이터가 쌓이면 소재별 CTR 추이가 표시됩니다. (소재 피로도 파악용)")

    st.divider()
    st.subheader("A/B 대결")
    ab_df = f[f["ab"].notna()]
    if not ab_df.empty:
        ab_agg = ab_df.groupby(["base_key", "ab"], as_index=False).agg(
            클릭_채널=("클릭_채널", "sum"), 구매_AF=("구매_AF", "sum"), 구매매출_AF=("구매매출_AF", "sum"), 비용=("비용", "sum")
        )
        ab_agg["CVR(AF,%)"] = (ab_agg["구매_AF"] / ab_agg["클릭_채널"] * 100).round(2)
        ab_agg["ROAS(AF,%)"] = (ab_agg["구매매출_AF"] / ab_agg["비용"] * 100).round(1)

        for base in sorted(ab_agg["base_key"].unique()):
            pair = ab_agg[ab_agg["base_key"] == base]
            if len(pair) < 2:
                continue
            st.markdown(f"**{base}**")
            cols = st.columns(len(pair))
            winner_idx = pair["ROAS(AF,%)"].idxmax()
            for col, (idx, row) in zip(cols, pair.iterrows()):
                label = f"소재 {row['ab']}" + (" 🏆" if idx == winner_idx else "")
                col.metric(label, f"ROAS {row['ROAS(AF,%)']:.1f}%", f"CVR {row['CVR(AF,%)']:.2f}%")
    else:
        st.info("A/B 태그(_A_/_B_)가 붙은 소재가 없습니다.")

    st.divider()
    st.subheader("소재타입별 성과 (VID/IMG/CRS/TXT)")
    by_type = f.groupby("소재타입", as_index=False).agg(
        클릭_채널=("클릭_채널", "sum"), 구매_AF=("구매_AF", "sum"), 구매매출_AF=("구매매출_AF", "sum"), 비용=("비용", "sum")
    )
    by_type["CVR(AF,%)"] = (by_type["구매_AF"] / by_type["클릭_채널"] * 100).round(2)
    by_type["ROAS(AF,%)"] = (by_type["구매매출_AF"] / by_type["비용"] * 100).round(1)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(by_type, x="소재타입", y="CVR(AF,%)", title="소재타입별 CVR", color="소재타입"), width="stretch")
    with c2:
        st.plotly_chart(px.bar(by_type, x="소재타입", y="ROAS(AF,%)", title="소재타입별 ROAS", color="소재타입"), width="stretch")

# =====================================================================
# TAB 4. 주간리뷰
# =====================================================================
with tab4:
    st.subheader("주간 채널별 트렌드")
    if n_days >= 7:
        wk = weekly_resample(f, ["비용", "구매매출_AF"])
        fig_wk = px.line(wk, x="날짜", y="구매매출_AF", color="채널", markers=True, title="채널별 주간 구매매출(AF)")
        st.plotly_chart(fig_wk, width="stretch")
    else:
        st.info(f"ℹ️ 현재 {n_days}일치 데이터가 있습니다. 7일 이상 쌓이면 주간 집계 라인이 표시됩니다. 그 전까지는 일별 추이로 대체합니다.")
        daily = f.groupby(["날짜", "채널"], as_index=False).agg(구매매출_AF=("구매매출_AF", "sum"))
        fig_daily = px.line(daily, x="날짜", y="구매매출_AF", color="채널", markers=True, title="채널별 일별 구매매출(AF)")
        st.plotly_chart(fig_daily, width="stretch")

    st.divider()
    st.subheader("캠페인 생애주기 (시작일 기준 상대일)")
    life_df = f.copy()
    start_dates = life_df.groupby("캠페인")["날짜"].min().rename("시작일")
    life_df = life_df.merge(start_dates, on="캠페인")
    life_df["상대일"] = (life_df["날짜"] - life_df["시작일"]).dt.days
    lifecycle = life_df.groupby(["캠페인", "상대일"], as_index=False).agg(비용=("비용", "sum"), 구매매출_AF=("구매매출_AF", "sum"))
    lifecycle["ROAS(%)"] = (lifecycle["구매매출_AF"] / lifecycle["비용"] * 100).round(1)
    if lifecycle["상대일"].nunique() > 1:
        fig_cycle = px.line(lifecycle, x="상대일", y="ROAS(%)", color="캠페인", markers=True, title="캠페인 시작일 기준 ROAS 추이")
        st.plotly_chart(fig_cycle, width="stretch")
    else:
        st.info("ℹ️ 모든 캠페인이 같은 날 시작한 1일치 데이터라 아직 추이가 없습니다. 날짜가 쌓이면 캠페인 간 생애주기 비교가 가능합니다.")
        st.dataframe(lifecycle, width="stretch")

# ---------------- 원본 데이터 ----------------
with st.expander("조인된 원본 데이터 보기"):
    st.dataframe(f, width="stretch")
