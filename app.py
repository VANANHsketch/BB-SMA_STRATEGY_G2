# -*- coding: utf-8 -*-
"""
BB + SMA v3 — Web App Tối ưu hóa Danh mục Đầu tư (Streamlit)
Chuyển đổi & mở rộng từ notebook BB_SMA_v3_Colab_FINAL (1).ipynb
Bao gồm:
  - Chuẩn bị & kiểm định dữ liệu HOSE (hỗ trợ adj_open/adj_close & fallback)
  - Quản lý danh sách thành viên Universe lịch sử (giảm Survivorship Bias)
  - Chọn cổ phiếu theo tín hiệu Bollinger Bands (%B) + SMA Crossover/Spread
  - Tối ưu tỷ trọng Minimum Variance với Ledoit-Wolf shrinkage covariance (SLSQP)
  - Bộ lọc xu hướng thị trường (Market Regime Filter - SMA 200 / SMA 100 / tùy chỉnh)
  - Backtest T+1 hàng tháng, kiểm tra thanh khoản/khối lượng bị chặn, phí giao dịch chính xác (brentq)
  - Grid Search (nhanh 16 tổ hợp / đầy đủ 128 tổ hợp) trên tập Train
  - So sánh hiệu năng đa phương án (In-Sample & Out-of-Sample)
  - Kiểm thử ràng buộc tự động (Assert Tests)
  - Xuất báo cáo Excel đa sheet (.xlsx) & cấu hình JSON (.json)
"""

from __future__ import annotations

import io
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf
import streamlit as st

# ==============================================================================
# CẤU HÌNH TRANG & CSS GIAO DIỆN
# ==============================================================================
st.set_page_config(
    page_title="BB + SMA v3 | Tối ưu hóa Danh mục Đầu tư",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Khoảng cách & tiêu đề */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .app-hero {
        padding: 1.1rem 1.4rem;
        border-radius: 14px;
        border: 1px solid rgba(59, 130, 246, 0.25);
        background: linear-gradient(135deg, rgba(29, 78, 216, 0.10) 0%, rgba(16, 185, 129, 0.08) 100%);
        margin-bottom: 1.1rem;
    }
    .app-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 750;
        letter-spacing: -0.02em;
    }
    .app-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.94rem;
        opacity: 0.85;
    }
    /* Thẻ KPI */
    .kpi-card {
        border-radius: 12px;
        padding: 0.85rem 1rem;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.05);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.72;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 750;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        opacity: 0.78;
        margin-top: 0.22rem;
    }
    .pos { color: #059669; }
    .neg { color: #dc2626; }
    .neu { color: #2563eb; }
    /* Badge */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-pass {
        background: rgba(16, 185, 129, 0.14);
        color: #059669;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-fail {
        background: rgba(239, 68, 68, 0.14);
        color: #dc2626;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .badge-info {
        background: rgba(59, 130, 246, 0.12);
        color: #2563eb;
        border: 1px solid rgba(59, 130, 246, 0.32);
    }
    .assert-row {
        padding: 0.65rem 0.9rem;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(148, 163, 184, 0.04);
        margin-bottom: 0.45rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==============================================================================
# HẰNG SỐ & CẤU HÌNH MẶC ĐỊNH (TỪ NOTEBOOK)
# ==============================================================================
DEFAULT_CSV_NAME = "HOSE_2020_2023.csv"
DEFAULT_DATE_FORMAT = "%m/%d/%Y"

SCENARIO_COLORS = {
    "v3 + bộ lọc (MV)": "#1d4ed8",
    "v3 không lọc (MV)": "#b91c1c",
    "v3 + bộ lọc (EW)": "#059669",
    "Chỉ số EW (Toàn rổ)": "#6b7280",
}

PARAM_GRID = {
    "bb_period": [14, 20],
    "bb_std": [2.0, 2.5],
    "sma_pair": [(20, 50), (10, 50)],
    "pctb_min": [0.5, 0.8],
    "weight_bb": [0.3, 0.7],
    "max_weight": [0.25, 0.30],
    "lookback": [63, 126],
}


@dataclass(frozen=True)
class StrategyConfig:
    bb_period: int = 20
    bb_std: float = 2.0
    sma_fast: int = 20
    sma_slow: int = 50
    pctb_min: float = 0.5
    pctb_max: float = 1.0
    weight_bb: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


# Cấu hình tối ưu tuyệt đối tìm được từ Full Grid Search 128 tổ hợp trong notebook
NOTEBOOK_BEST_CONFIG = StrategyConfig(
    bb_period=14,
    bb_std=2.5,
    sma_fast=10,
    sma_slow=50,
    pctb_min=0.8,
    pctb_max=1.0,
    weight_bb=0.7,
    top_n=5,
    max_weight=0.25,
    lookback=126,
)

# ==============================================================================
# XỬ LÝ DỮ LIỆU & KIỂM ĐỊNH ĐẦU VÀO
# ==============================================================================
def build_param_combinations() -> List[dict]:
    keys, values = zip(*PARAM_GRID.items())
    return [dict(zip(keys, v)) for v in itertools.product(*values)]


def prepare_data(
    raw: pd.DataFrame,
    date_format: str = DEFAULT_DATE_FORMAT,
    adjusted: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """Chuẩn hóa dữ liệu đầu vào theo đúng logic prepare_data của notebook."""
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    # Loại bỏ cột rỗng phát sinh từ dấu phẩy thừa cuối dòng (như trong HOSE_2020_2023.csv)
    keep_non_empty = [c for c in df.columns if c != "" and not c.startswith("unnamed:")]
    df = df[keep_non_empty]

    used_price_type = "Giá điều chỉnh (adj_open / adj_close)" if adjusted else "Giá gốc (open / close)"
    op, cl = ("adj_open", "adj_close") if adjusted else ("open", "close")
    required = ["date", "ticker", op, cl]
    missing = set(required) - set(df.columns)
    if missing:
        op, cl = "open", "close"
        required = ["date", "ticker", op, cl]
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"Thiếu cột bắt buộc trong dữ liệu: {sorted(missing)}")
        used_price_type = "Giá gốc (open / close — fallback tự động)"

    if "volume" in df.columns:
        required.append("volume")

    df = df[required].rename(columns={op: "Open", cl: "Close", "volume": "Volume"})

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Dữ liệu khối lượng thiếu hoặc có giá trị âm.")

    if date_format == "auto":
        try:
            df["date"] = pd.to_datetime(df["date"], format=DEFAULT_DATE_FORMAT, errors="raise")
        except Exception:
            df["date"] = pd.to_datetime(df["date"], format="mixed", errors="raise")
    else:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="raise")

    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Dữ liệu bị thiếu ngày hoặc mã ticker rỗng.")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Phát hiện ticker rỗng.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá trị {col} bị thiếu hoặc không hợp lệ (<= 0 hoặc NaN).")

    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("Dữ liệu đầu vào chứa các bản ghi bị trùng ngày và mã ticker.")

    return df.sort_values(["ticker", "date"]).reset_index(drop=True), used_price_type


def parse_membership_csv(file_bytes: bytes) -> Dict[pd.Timestamp, set]:
    raw_members = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    raw_members.columns = raw_members.columns.astype(str).str.strip().str.lower()
    if not {"date", "ticker"}.issubset(raw_members.columns):
        raise ValueError("File Membership cần tối thiểu 2 cột: `date` và `ticker`.")
    raw_members["date"] = pd.to_datetime(raw_members["date"], format="mixed", errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


@st.cache_data(show_spinner=False)
def load_and_prepare_market_data(
    file_bytes: bytes,
    date_format: str,
    use_adjusted: bool,
) -> dict:
    raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
    data, price_type = prepare_data(raw, date_format=date_format, adjusted=use_adjusted)

    closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
    opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
    volumes = (
        data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
        if "Volume" in data.columns
        else None
    )
    dates = closes.index
    returns = closes.pct_change(fill_method=None)
    closes_ffill = closes.ffill()

    # Lịch tái cân bằng chuyển tiếp T+1 từ ngày cuối tháng
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule = {}
    for t in month_end:
        loc = dates.get_loc(t)
        if loc + 1 < len(dates):
            schedule[dates[loc + 1]] = t

    mkt_ret = returns.mean(axis=1)
    mkt_level = (1 + mkt_ret.fillna(0)).cumprod() * 100

    return {
        "raw_rows": len(raw),
        "data": data,
        "price_type": price_type,
        "closes": closes,
        "closes_ffill": closes_ffill,
        "opens": opens,
        "volumes": volumes,
        "dates": dates,
        "returns": returns,
        "schedule": schedule,
        "mkt_ret": mkt_ret,
        "mkt_level": mkt_level,
    }


def get_allowed_universe(
    day: pd.Timestamp,
    closes_columns: pd.Index,
    membership: Optional[Dict[pd.Timestamp, set]],
) -> set:
    if membership is None:
        return set(closes_columns)
    known_dates = [d for d in membership if d <= day]
    if not known_dates:
        return set()
    return membership[max(known_dates)]


# ==============================================================================
# CHỈ BÁO, CHỌN CỔ PHIẾU & TỐI ƯU HÓA TỶ TRỌNG (CHUẨN NOTEBOOK)
# ==============================================================================
def get_indicators_for_config(cfg: StrategyConfig, closes_df: pd.DataFrame) -> dict:
    mid = closes_df.rolling(cfg.bb_period, min_periods=cfg.bb_period).mean()
    sd = closes_df.rolling(cfg.bb_period, min_periods=cfg.bb_period).std(ddof=0)
    upper = mid + cfg.bb_std * sd
    lower = mid - cfg.bb_std * sd
    width = upper - lower
    pctb = ((closes_df - lower) / width).where(width > 0)
    sma_f = closes_df.rolling(cfg.sma_fast, min_periods=cfg.sma_fast).mean()
    sma_s = closes_df.rolling(cfg.sma_slow, min_periods=cfg.sma_slow).mean()
    spread = sma_f / sma_s - 1
    return {
        "mid": mid,
        "upper": upper,
        "lower": lower,
        "pctb": pctb,
        "sma_fast": sma_f,
        "sma_slow": sma_s,
        "spread": spread,
    }


def select_stocks_v3(
    day: pd.Timestamp,
    cfg: StrategyConfig,
    ind: dict,
    closes_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    membership: Optional[Dict[pd.Timestamp, set]] = None,
) -> pd.DataFrame:
    allowed_universe = get_allowed_universe(day, closes_df.columns, membership)
    frame = pd.DataFrame(
        {
            "pctb": ind["pctb"].loc[day],
            "sma_fast": ind["sma_fast"].loc[day],
            "sma_slow": ind["sma_slow"].loc[day],
            "spread": ind["spread"].loc[day],
            "close": closes_df.loc[day],
        }
    )

    frame = frame.reindex(list(allowed_universe)).dropna(subset=["close"])
    if frame.empty:
        return pd.DataFrame(columns=["ticker", "pctb", "sma_fast", "sma_slow", "spread", "close", "score"])

    past_ret = returns_df.loc[:day].tail(cfg.lookback)
    enough_data = (
        past_ret.notna().all()
        if len(past_ret) == cfg.lookback
        else pd.Series(False, index=closes_df.columns)
    )

    keep = (
        frame["pctb"].between(cfg.pctb_min, cfg.pctb_max)
        & frame["sma_fast"].gt(frame["sma_slow"])
        & frame["close"].gt(frame["sma_slow"])
        & frame["close"].notna()
        & enough_data.reindex(frame.index, fill_value=False)
    )

    frame = frame.loc[keep].copy()
    if frame.empty:
        return pd.DataFrame(columns=["ticker", "pctb", "sma_fast", "sma_slow", "spread", "close", "score"])

    frame["rank_bb"] = frame["pctb"].rank(pct=True)
    frame["rank_trend"] = frame["spread"].rank(pct=True)
    frame["score"] = cfg.weight_bb * frame["rank_bb"] + (1.0 - cfg.weight_bb) * frame["rank_trend"]
    frame = frame.rename_axis("ticker").reset_index()
    return frame.sort_values(["score", "ticker"], ascending=[False, True]).head(cfg.top_n)


def optimize_portfolio_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: StrategyConfig,
    returns_df: pd.DataFrame,
) -> pd.Series:
    names = selected["ticker"].tolist()
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)
    if n == 1:
        return pd.Series(initial, index=names)

    r = returns_df.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        return pd.Series(initial, index=names)

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    cov = cov / max(float(np.trace(cov) / n), 1e-12)

    sol = minimize(
        lambda w: w @ cov @ w,
        initial,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0, cfg.max_weight)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - invested,
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success:
        return pd.Series(initial, index=names)
    return pd.Series(sol.x, index=names)


# ==============================================================================
# ĐỘNG CƠ BACKTEST & ĐÁNH GIÁ HIỆU NĂNG
# ==============================================================================
def run_backtest(
    mkt: dict,
    cfg: StrategyConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float,
    cost_rate: float,
    regime_sma: int,
    method: str = "min_variance",
    filter_regime: bool = True,
    membership: Optional[Dict[pd.Timestamp, set]] = None,
    indicators: Optional[dict] = None,
    record_rebalances: bool = False,
) -> Tuple[pd.DataFrame, List[dict]]:
    closes = mkt["closes"]
    closes_ffill = mkt["closes_ffill"]
    opens = mkt["opens"]
    volumes = mkt["volumes"]
    dates = mkt["dates"]
    returns = mkt["returns"]
    schedule = mkt["schedule"]
    mkt_level = mkt["mkt_level"]

    ind = indicators if indicators is not None else get_indicators_for_config(cfg, closes)
    mkt_on = mkt_level > mkt_level.rolling(regime_sma, min_periods=regime_sma).mean()

    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily = []
    rebalance_logs = []

    period_dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]

    for day in period_dates:
        day_cost, turnover, blocked = 0.0, 0.0, False
        if day in schedule:
            if volumes is not None and len(holdings):
                blocked = bool(volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any())
            if (not blocked) and len(holdings):
                blocked = bool(opens.loc[day].reindex(holdings.index).isna().any())

            if blocked and record_rebalances:
                rebalance_logs.append(
                    {
                        "exec_date": day,
                        "signal_date": schedule[day],
                        "regime_on": bool(mkt_on.get(schedule[day], False)),
                        "blocked": True,
                        "weights": {},
                        "scores": {},
                        "turnover": 0.0,
                        "cost": 0.0,
                        "cash_weight": np.nan,
                    }
                )

        if day in schedule and not blocked:
            signal_day = schedule[day]
            regime_flag = bool(mkt_on.get(signal_day, False))

            if filter_regime and not regime_flag:
                selected = pd.DataFrame(columns=["ticker", "score"])
            else:
                selected = select_stocks_v3(signal_day, cfg, ind, closes, returns, membership)

            if method == "min_variance":
                weights = optimize_portfolio_weights(signal_day, selected, cfg, returns)
            else:
                weights = pd.Series(
                    1.0 / len(selected) if len(selected) else 0.0,
                    index=selected["ticker"].tolist(),
                )

            op = opens.loc[day]
            weights = weights.where(op.reindex(weights.index).notna(), 0.0)
            all_names = holdings.index.union(weights.index)
            old_val = holdings.reindex(all_names, fill_value=0) * op.reindex(all_names).fillna(0)
            w = weights.reindex(all_names, fill_value=0.0)
            before = cash + old_val.sum()

            if before > 0:
                def _cost_eq(n: float) -> float:
                    return n + cost_rate * (n * w - old_val).abs().sum() - before

                if cost_rate > 0:
                    f0 = _cost_eq(0.0)
                    fb = _cost_eq(before)
                    if abs(fb) <= 1e-12:
                        net = before
                    elif f0 * fb <= 0:
                        net = brentq(_cost_eq, 0.0, before)
                    else:
                        net = before
                else:
                    net = before
                target = net * w
                trade_val = target - old_val
                day_cost = cost_rate * trade_val.abs().sum()
                cash = max(float(before - day_cost - target.sum()), 0.0)
                active = target[target > 1e-9]
                holdings = active / op.reindex(active.index)
                turnover = trade_val.abs().sum() / before

                if record_rebalances:
                    active_w = {k: float(v) for k, v in weights.items() if v > 1e-9}
                    score_map = (
                        dict(zip(selected["ticker"], selected["score"]))
                        if not selected.empty
                        else {}
                    )
                    rebalance_logs.append(
                        {
                            "exec_date": day,
                            "signal_date": signal_day,
                            "regime_on": regime_flag,
                            "blocked": False,
                            "weights": active_w,
                            "scores": score_map,
                            "turnover": float(turnover),
                            "cost": float(day_cost),
                            "cash_weight": float(max(0.0, 1.0 - sum(active_w.values()))),
                        }
                    )

        marks = closes_ffill.loc[day].reindex(holdings.index)
        equity = cash + float((holdings * marks).sum())
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": len(holdings),
                "blocked": blocked,
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change().fillna(0.0)
    peak = curve["equity"].cummax()
    curve["drawdown"] = curve["equity"] / peak - 1.0
    return curve, rebalance_logs


def build_benchmark_curve(
    mkt: dict,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float,
) -> pd.DataFrame:
    dates = mkt["dates"]
    mkt_level = mkt["mkt_level"]
    proxy = mkt_level.reindex(dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]).dropna()
    pc = pd.DataFrame({"equity": proxy / proxy.iloc[0] * initial_cash}, index=proxy.index)
    pc["return"] = pc["equity"].pct_change().fillna(0.0)
    pc["drawdown"] = pc["equity"] / pc["equity"].cummax() - 1.0
    pc["cash"] = 0.0
    pc["cost"] = 0.0
    pc["turnover"] = 0.0
    pc["holdings"] = mkt["closes"].shape[1]
    pc["blocked"] = False
    return pc


def evaluate_metrics(
    curve: pd.DataFrame,
    initial_cash: float,
    risk_free_annual: float,
) -> dict:
    r = curve["return"]
    excess = r - ((1.0 + risk_free_annual) ** (1 / 252) - 1)
    sigma = r.std(ddof=1)
    total_return = curve["equity"].iloc[-1] / initial_cash - 1.0
    cagr = (
        (1.0 + total_return) ** (252 / len(curve)) - 1.0
        if len(curve) > 0 and total_return > -1.0
        else np.nan
    )
    sharpe = np.sqrt(252) * excess.mean() / sigma if (sigma is not None and sigma > 0) else np.nan

    return {
        "Return": float(total_return),
        "CAGR": float(cagr) if np.isfinite(cagr) else np.nan,
        "Volatility": float(sigma * np.sqrt(252)) if np.isfinite(sigma) else np.nan,
        "Sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "MaxDrawdown": float(curve["drawdown"].min()),
        "TotalCost": float(curve["cost"].sum()),
        "TotalTurnover": float(curve["turnover"].sum()),
        "AvgHoldings": float(curve["holdings"].mean()),
        "InvestedDays": int((curve["holdings"] > 0).sum()),
        "BlockedRebalances": int(curve["blocked"].sum()),
    }


def compute_extra_metrics(curve: pd.DataFrame, metrics: dict) -> dict:
    r = curve["return"]
    downside = r[r < 0]
    down_std = downside.std(ddof=1) * np.sqrt(252) if len(downside) > 1 else np.nan
    sortino = (
        (metrics["CAGR"] / down_std)
        if (down_std is not None and np.isfinite(down_std) and down_std > 0 and np.isfinite(metrics["CAGR"]))
        else np.nan
    )
    calmar = (
        (metrics["CAGR"] / abs(metrics["MaxDrawdown"]))
        if (metrics["MaxDrawdown"] < 0 and np.isfinite(metrics["CAGR"]))
        else np.nan
    )
    active_days = r[r != 0]
    win_rate = float((active_days > 0).mean()) if len(active_days) else np.nan
    return {"Sortino": sortino, "Calmar": calmar, "WinRate": win_rate}


def run_all_scenarios(
    mkt: dict,
    cfg: StrategyConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    label_name: str,
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    regime_sma: int,
    membership: Optional[Dict[pd.Timestamp, set]] = None,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], List[dict]]:
    ind = get_indicators_for_config(cfg, mkt["closes"])
    scenarios = [
        ("v3 + bộ lọc (MV)", "min_variance", True),
        ("v3 không lọc (MV)", "min_variance", False),
        ("v3 + bộ lọc (EW)", "equal", True),
    ]
    rows = []
    curves = {}
    rebal_mv_filter = []

    for name, method, use_filter in scenarios:
        rec = name == "v3 + bộ lọc (MV)"
        curve, rlog = run_backtest(
            mkt=mkt,
            cfg=cfg,
            start=start,
            end=end,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            regime_sma=regime_sma,
            method=method,
            filter_regime=use_filter,
            membership=membership,
            indicators=ind,
            record_rebalances=rec,
        )
        curves[name] = curve
        if rec:
            rebal_mv_filter = rlog
        met = evaluate_metrics(curve, initial_cash, risk_free_annual)
        met["Phương án"] = name
        rows.append(met)

    pc = build_benchmark_curve(mkt, start, end, initial_cash)
    curves["Chỉ số EW (Toàn rổ)"] = pc
    met_mkt = evaluate_metrics(pc, initial_cash, risk_free_annual)
    met_mkt["Phương án"] = "Chỉ số EW (Toàn rổ)"
    rows.append(met_mkt)

    cols = [
        "Giai đoạn",
        "Phương án",
        "Return",
        "CAGR",
        "Volatility",
        "Sharpe",
        "MaxDrawdown",
        "TotalCost",
        "TotalTurnover",
        "AvgHoldings",
        "InvestedDays",
        "BlockedRebalances",
    ]
    df_res = pd.DataFrame(rows)
    df_res["Giai đoạn"] = label_name
    return df_res[cols], curves, rebal_mv_filter


def run_assert_tests(
    curve: pd.DataFrame,
    start: pd.Timestamp,
    cfg: StrategyConfig,
    has_volume: bool,
) -> List[dict]:
    tests = []

    # 1. Start date
    ok_date = bool(curve.index.min() >= pd.Timestamp(start))
    tests.append(
        {
            "name": "Ngày bắt đầu backtest hợp lệ",
            "passed": ok_date,
            "detail": f"Ngày đầu: {curve.index.min().date()} ≥ mốc {pd.Timestamp(start).date()}",
        }
    )

    # 2. Cash non-negative
    min_cash = float(curve["cash"].min())
    ok_cash = bool((curve["cash"] >= -1e-6).all())
    tests.append(
        {
            "name": "Không âm tiền mặt (Cash ≥ 0)",
            "passed": ok_cash,
            "detail": f"Tiền mặt thấp nhất: {min_cash:,.2f}",
        }
    )

    # 3. Max holdings <= top_n
    max_hold = int(curve["holdings"].max())
    ok_hold = bool((curve["holdings"] <= cfg.top_n).all())
    tests.append(
        {
            "name": f"Số mã nắm giữ không vượt Top N ({cfg.top_n})",
            "passed": ok_hold,
            "detail": f"Số mã tối đa thực tế: {max_hold}",
        }
    )

    # 4. Blocked days must have 0 turnover
    blocked_days = curve[curve["blocked"] == True].index
    if has_volume:
        bad_days = [str(d.date()) for d in blocked_days if curve.loc[d, "turnover"] != 0.0]
        ok_block = len(bad_days) == 0
        detail = (
            f"Đã kiểm tra {len(blocked_days)} phiên bị chặn thanh khoản — tất cả đều có Turnover = 0."
            if ok_block
            else f"Phát hiện sai lệch tại các ngày: {', '.join(bad_days)}"
        )
    else:
        ok_block = True
        detail = "Dữ liệu không có cột Volume — bỏ qua kiểm tra thanh khoản volume = 0."
    tests.append(
        {
            "name": "Chặn giao dịch khi Volume = 0 / Thiếu giá mở cửa",
            "passed": ok_block,
            "detail": detail,
        }
    )

    # 5. Equity finite & positive
    ok_eq = bool(np.isfinite(curve["equity"]).all() and (curve["equity"] > 0).all())
    tests.append(
        {
            "name": "Giá trị tài sản ròng (NAV) luôn hữu hạn & dương",
            "passed": ok_eq,
            "detail": f"Min NAV: {curve['equity'].min():,.0f} | Max NAV: {curve['equity'].max():,.0f}",
        }
    )

    return tests


# ==============================================================================
# ĐỊNH DẠNG BẢNG & XUẤT EXCEL
# ==============================================================================
def style_summary_dataframe(df: pd.DataFrame):
    fmt = {
        "Return": "{:+.2%}",
        "CAGR": "{:+.2%}",
        "Volatility": "{:.2%}",
        "Sharpe": "{:.4f}",
        "MaxDrawdown": "{:.2%}",
        "TotalCost": "{:,.0f}",
        "TotalTurnover": "{:.2f}x",
        "AvgHoldings": "{:.2f}",
        "InvestedDays": "{:d}",
        "BlockedRebalances": "{:d}",
    }
    return df.style.format({k: v for k, v in fmt.items() if k in df.columns}, na_rep="—")


def build_rebalance_df(rebalance_logs: List[dict]) -> pd.DataFrame:
    rows = []
    for rec in rebalance_logs:
        if rec["blocked"]:
            weights_str = "⛔ Bị chặn (Volume=0 hoặc thiếu giá Open)"
        elif not rec["weights"]:
            weights_str = "💵 Giữ 100% tiền mặt"
        else:
            weights_str = ", ".join(
                f"{t} ({w * 100:.1f}%)"
                for t, w in sorted(rec["weights"].items(), key=lambda x: -x[1])
            )
        rows.append(
            {
                "Ngày thực thi (T+1)": rec["exec_date"].date(),
                "Ngày tín hiệu": rec["signal_date"].date(),
                "Thị trường": "🟢 ON" if rec["regime_on"] else "🔴 OFF",
                "Số mã": len(rec["weights"]),
                "Tỷ trọng phân bổ": weights_str,
                "Tỷ trọng tiền mặt": f"{rec['cash_weight'] * 100:.1f}%"
                if pd.notna(rec["cash_weight"])
                else "—",
                "Turnover": rec["turnover"],
                "Phí giao dịch": rec["cost"],
                "Bị chặn": "Có" if rec["blocked"] else "Không",
            }
        )
    return pd.DataFrame(rows)


def export_excel_bytes(
    complete_summary: pd.DataFrame,
    cfg: StrategyConfig,
    system_params: dict,
    train_curves: Dict[str, pd.DataFrame],
    test_curves: Dict[str, pd.DataFrame],
    rebalance_df: pd.DataFrame,
    grid_df: Optional[pd.DataFrame] = None,
    regime_df: Optional[pd.DataFrame] = None,
) -> bytes:
    buffer = io.BytesIO()
    config_table = pd.DataFrame([{**asdict(cfg), **system_params}])

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        complete_summary.to_excel(writer, sheet_name="Summary", index=False)
        config_table.to_excel(writer, sheet_name="Config", index=False)
        train_curves["v3 + bộ lọc (MV)"].to_excel(writer, sheet_name="Train_Equity_MV_Filter")
        train_curves["v3 không lọc (MV)"].to_excel(writer, sheet_name="Train_Equity_MV_NoFilter")
        train_curves["v3 + bộ lọc (EW)"].to_excel(writer, sheet_name="Train_Equity_EW_Filter")
        test_curves["v3 + bộ lọc (MV)"].to_excel(writer, sheet_name="Test_Equity_MV_Filter")
        test_curves["v3 không lọc (MV)"].to_excel(writer, sheet_name="Test_Equity_MV_NoFilter")
        test_curves["v3 + bộ lọc (EW)"].to_excel(writer, sheet_name="Test_Equity_EW_Filter")
        if not rebalance_df.empty:
            rebalance_df.to_excel(writer, sheet_name="Rebalance_Log", index=False)
        if grid_df is not None and not grid_df.empty:
            grid_df.to_excel(writer, sheet_name="Grid_Search", index=False)
        if regime_df is not None and not regime_df.empty:
            regime_df.to_excel(writer, sheet_name="Regime_Comparison", index=False)

    buffer.seek(0)
    return buffer.getvalue()


# ==============================================================================
# CÁC HÀM VẼ BIỂU ĐỒ PLOTLY TƯƠNG TÁC
# ==============================================================================
def plot_equity_and_drawdown(
    curves: Dict[str, pd.DataFrame],
    initial_cash: float,
    title_suffix: str,
    split_date: Optional[pd.Timestamp] = None,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            f"Hiệu năng tăng trưởng tài sản (Base 100) — {title_suffix}",
            f"Mức sụt giảm tài sản từ đỉnh (Drawdown %) — {title_suffix}",
        ),
    )

    dash_map = {
        "v3 + bộ lọc (MV)": "solid",
        "v3 không lọc (MV)": "dash",
        "v3 + bộ lọc (EW)": "solid",
        "Chỉ số EW (Toàn rổ)": "dot",
    }
    width_map = {
        "v3 + bộ lọc (MV)": 2.6,
        "v3 không lọc (MV)": 1.8,
        "v3 + bộ lọc (EW)": 1.8,
        "Chỉ số EW (Toàn rổ)": 1.6,
    }

    for name, curve in curves.items():
        color = SCENARIO_COLORS.get(name, "#6366f1")
        eq_norm = curve["equity"] / initial_cash * 100.0
        dd_pct = curve["drawdown"] * 100.0

        fig.add_trace(
            go.Scatter(
                x=curve.index,
                y=eq_norm,
                name=name,
                legendgroup=name,
                line=dict(color=color, width=width_map.get(name, 1.8), dash=dash_map.get(name, "solid")),
                hovertemplate="%{x|%d/%m/%Y}<br>" + name + ": %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=curve.index,
                y=dd_pct,
                name=name,
                legendgroup=name,
                showlegend=False,
                line=dict(color=color, width=1.6, dash=dash_map.get(name, "solid")),
                fill="tozeroy" if name == "v3 + bộ lọc (MV)" else None,
                fillcolor="rgba(29, 78, 216, 0.08)" if name == "v3 + bộ lọc (MV)" else None,
                hovertemplate="%{x|%d/%m/%Y}<br>DD: %{y:.2f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )

    if split_date is not None:
        split_str = pd.Timestamp(split_date).strftime("%Y-%m-%d")
        fig.add_vline(
            x=split_str,
            line_width=1.5,
            line_dash="dash",
            line_color="#f59e0b",
        )
        fig.add_annotation(
            x=split_str,
            y=1.0,
            xref="x",
            yref="paper",
            text="Bắt đầu Test (OOS)",
            showarrow=False,
            font=dict(color="#d97706", size=11),
            yshift=10,
        )

    fig.update_yaxes(title_text="Giá trị (Base 100)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        margin=dict(l=40, r=20, t=70, b=35),
    )
    return fig


def plot_monthly_returns_heatmap(curve: pd.DataFrame, title: str) -> go.Figure:
    monthly_eq = curve["equity"].resample("ME").last()
    monthly_ret = monthly_eq.pct_change()
    # Tháng đầu tiên so với mốc đầu
    if len(monthly_eq) > 0:
        monthly_ret.iloc[0] = monthly_eq.iloc[0] / curve["equity"].iloc[0] - 1.0

    df_m = pd.DataFrame(
        {
            "Năm": monthly_ret.index.year,
            "Tháng": monthly_ret.index.month,
            "Return": monthly_ret.values * 100.0,
        }
    )
    pivot = df_m.pivot(index="Năm", columns="Tháng", values="Return")
    pivot = pivot.reindex(columns=range(1, 13))
    pivot.columns = [f"T{m}" for m in range(1, 13)]

    z = pivot.to_numpy(dtype=float)
    text = [
        [f"{val:+.1f}%" if np.isfinite(val) else "" for val in row]
        for row in z
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=pivot.columns,
            y=[str(y) for y in pivot.index],
            colorscale="RdYlGn",
            zmid=0,
            text=text,
            texttemplate="%{text}",
            hovertemplate="Năm %{y} — %{x}: %{z:+.2f}%<extra></extra>",
            colorbar=dict(title="LN (%)"),
        )
    )
    fig.update_layout(
        title=title,
        height=max(240, 75 * len(pivot.index) + 100),
        margin=dict(l=40, r=20, t=50, b=30),
    )
    return fig


def plot_market_regime(
    mkt: dict,
    regime_sma: int,
    alt_sma: int,
    split_date: pd.Timestamp,
) -> go.Figure:
    lvl = mkt["mkt_level"]
    sma_main = lvl.rolling(regime_sma, min_periods=regime_sma).mean()
    sma_alt = lvl.rolling(alt_sma, min_periods=alt_sma).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=lvl.index,
            y=lvl,
            name="Chỉ số EW (Toàn rổ)",
            line=dict(color="#3b82f6", width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sma_main.index,
            y=sma_main,
            name=f"SMA {regime_sma} (Chính)",
            line=dict(color="#ef4444", width=1.8, dash="dash"),
        )
    )
    if alt_sma != regime_sma:
        fig.add_trace(
            go.Scatter(
                x=sma_alt.index,
                y=sma_alt,
                name=f"SMA {alt_sma} (So sánh)",
                line=dict(color="#10b981", width=1.6, dash="dot"),
            )
        )
    fig.add_vline(
        x=pd.Timestamp(split_date).strftime("%Y-%m-%d"),
        line_dash="dash",
        line_color="#f59e0b",
        line_width=1.5,
    )
    fig.update_layout(
        title=f"Bộ lọc Xu hướng Thị trường (Market Regime): Chỉ số EW vs SMA {regime_sma}",
        yaxis_title="Điểm chỉ số (Base 100)",
        height=400,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=20, t=60, b=30),
    )
    return fig


def plot_ticker_technicals(
    ticker: str,
    mkt: dict,
    cfg: StrategyConfig,
    ind: dict,
    lookback_days: int = 252,
) -> go.Figure:
    close = mkt["closes"][ticker].dropna().tail(lookback_days)
    idx = close.index

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"{ticker} — Giá đóng cửa, Bollinger Bands ({cfg.bb_period}, {cfg.bb_std}σ) & SMA ({cfg.sma_fast}/{cfg.sma_slow})",
            f"Chỉ báo Bollinger %B (Vùng chọn: [{cfg.pctb_min:.2f}, {cfg.pctb_max:.2f}])",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=idx,
            y=ind["upper"].loc[idx, ticker],
            name="BB Upper",
            line=dict(color="rgba(148,163,184,0.7)", width=1),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=ind["lower"].loc[idx, ticker],
            name="BB Lower",
            line=dict(color="rgba(148,163,184,0.7)", width=1),
            fill="tonexty",
            fillcolor="rgba(148,163,184,0.12)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=close, name="Close", line=dict(color="#1d4ed8", width=2.2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=ind["sma_fast"].loc[idx, ticker],
            name=f"SMA {cfg.sma_fast}",
            line=dict(color="#10b981", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=ind["sma_slow"].loc[idx, ticker],
            name=f"SMA {cfg.sma_slow}",
            line=dict(color="#f59e0b", width=1.6, dash="dash"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=idx,
            y=ind["pctb"].loc[idx, ticker],
            name="%B",
            line=dict(color="#7c3aed", width=1.9),
        ),
        row=2,
        col=1,
    )
    fig.add_hrect(
        y0=cfg.pctb_min,
        y1=cfg.pctb_max,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line_width=0,
        row=2,
        col=1,
    )
    fig.add_hline(y=cfg.pctb_min, line_dash="dot", line_color="#059669", row=2, col=1)
    fig.add_hline(y=cfg.pctb_max, line_dash="dot", line_color="#dc2626", row=2, col=1)

    fig.update_layout(
        height=560,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        margin=dict(l=40, r=20, t=70, b=30),
    )
    return fig


def plot_stacked_allocations(rebalance_logs: List[dict]) -> go.Figure:
    rows = []
    for rec in rebalance_logs:
        if rec["blocked"]:
            continue
        day = rec["exec_date"].strftime("%Y-%m-%d")
        cash_w = rec["cash_weight"] if pd.notna(rec["cash_weight"]) else 1.0
        for t, w in rec["weights"].items():
            rows.append({"Ngày": day, "Mã": t, "Tỷ trọng (%)": w * 100})
        rows.append({"Ngày": day, "Mã": "TIỀN MẶT", "Tỷ trọng (%)": cash_w * 100})

    if not rows:
        return go.Figure()

    df_alloc = pd.DataFrame(rows)
    fig = px.bar(
        df_alloc,
        x="Ngày",
        y="Tỷ trọng (%)",
        color="Mã",
        title="Biến động tỷ trọng phân bổ danh mục qua các kỳ tái cân bằng hàng tháng",
        color_discrete_map={"TIỀN MẶT": "#cbd5e1"},
    )
    fig.update_layout(
        barmode="stack",
        height=440,
        yaxis=dict(range=[0, 105]),
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(title="Tài sản"),
    )
    return fig


def render_kpi_card(label: str, value: str, sub: str = "", value_class: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value {value_class}">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# KHỞI TẠO SESSION STATE
# ==============================================================================
if "active_config" not in st.session_state:
    st.session_state.active_config = NOTEBOOK_BEST_CONFIG
if "grid_results" not in st.session_state:
    st.session_state.grid_results = None

# ==============================================================================
# GIAO DIỆN CHÍNH — HEADER
# ==============================================================================
st.markdown(
    """
    <div class="app-hero">
        <h1>📈 BB + SMA v3 — Hệ thống Tối ưu hóa Danh mục Đầu tư</h1>
        <p>Chiến lược Bollinger Bands (%B) + SMA Crossover kết hợp bộ lọc xu hướng thị trường (Market Regime) & tối ưu tỷ trọng Minimum Variance (Ledoit-Wolf Shrinkage)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# SIDEBAR — CẤU HÌNH DỮ LIỆU, HỆ THỐNG & THAM SỐ
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình Hệ thống")

    # 1. Nguồn dữ liệu
    with st.expander("1️⃣ Nguồn dữ liệu CSV", expanded=True):
        default_csv_path = Path(__file__).resolve().parent / DEFAULT_CSV_NAME
        has_local_default = default_csv_path.exists()

        uploaded_csv = st.file_uploader(
            "Tải lên file dữ liệu giá (.csv)",
            type=["csv"],
            help="Định dạng yêu cầu: date, ticker, open, close (ưu tiên adj_open, adj_close nếu có), volume (tùy chọn).",
        )

        if uploaded_csv is not None:
            data_bytes = uploaded_csv.getvalue()
            data_source_label = f"File tải lên: {uploaded_csv.name}"
        elif has_local_default:
            data_bytes = default_csv_path.read_bytes()
            data_source_label = f"Mặc định repo: {DEFAULT_CSV_NAME}"
            st.success(f"Đã nạp sẵn `{DEFAULT_CSV_NAME}`")
        else:
            data_bytes = None
            data_source_label = None
            st.info(
                f"Chưa tìm thấy `{DEFAULT_CSV_NAME}` trong thư mục ứng dụng. "
                "Vui lòng tải lên file CSV ở trên để bắt đầu."
            )

        date_format_choice = st.selectbox(
            "Định dạng ngày",
            options=["%m/%d/%Y", "auto", "%Y-%m-%d", "%d/%m/%Y"],
            index=0,
            help="HOSE_2020_2023.csv sử dụng định dạng %m/%d/%Y (Tháng/Ngày/Năm).",
        )
        use_adjusted = st.checkbox(
            "Sử dụng giá điều chỉnh (adj_open / adj_close)",
            value=True,
            help="Tự động fallback về open/close nếu file không có cột adj_.",
        )

        membership_file = st.file_uploader(
            "File Universe lịch sử (tùy chọn)",
            type=["csv"],
            help="Chứa 2 cột date, ticker để giới hạn rổ cổ phiếu theo từng thời điểm (giảm Survivorship Bias).",
        )

    # 2. Thiết lập backtest
    with st.expander("2️⃣ Thiết lập Backtest & Chi phí", expanded=False):
        initial_cash = st.number_input(
            "Vốn ban đầu (Initial Cash)",
            min_value=10_000,
            max_value=100_000_000_000,
            value=1_000_000,
            step=100_000,
            format="%d",
        )
        cost_rate_pct = st.number_input(
            "Phí giao dịch mỗi chiều (%)",
            min_value=0.0,
            max_value=2.0,
            value=0.15,
            step=0.01,
            format="%.2f",
            help="Mặc định 0.15% (COST_RATE = 0.0015).",
        )
        cost_rate = cost_rate_pct / 100.0
        risk_free_pct = st.number_input(
            "Lãi suất phi rủi ro/năm (%)",
            min_value=0.0,
            max_value=15.0,
            value=0.0,
            step=0.25,
            format="%.2f",
        )
        risk_free_annual = risk_free_pct / 100.0
        train_ratio = st.slider(
            "Tỷ lệ tập Train (In-Sample)",
            min_value=0.50,
            max_value=0.85,
            value=0.70,
            step=0.05,
        )
        regime_sma = st.select_slider(
            "Chu kỳ bộ lọc thị trường (REGIME_SMA)",
            options=[50, 100, 150, 200, 250],
            value=200,
        )

    # 3. Tham số chiến lược
    with st.expander("3️⃣ Tham số Chiến lược BB + SMA", expanded=True):
        mode = st.radio(
            "Chế độ chọn tham số",
            options=["Tối ưu sẵn (Notebook)", "Tùy chỉnh thủ công"],
            index=0,
        )

        if mode == "Tối ưu sẵn (Notebook)":
            cfg = st.session_state.active_config
            st.caption("Cấu hình đang áp dụng (Sharpe Train tốt nhất):")
            st.code(
                f"bb_period={cfg.bb_period}, bb_std={cfg.bb_std}\n"
                f"sma_fast={cfg.sma_fast}, sma_slow={cfg.sma_slow}\n"
                f"pctb=[{cfg.pctb_min}, {cfg.pctb_max}], weight_bb={cfg.weight_bb}\n"
                f"top_n={cfg.top_n}, max_weight={cfg.max_weight}, lookback={cfg.lookback}",
                language="python",
            )
            if st.button("↩️ Khôi phục mặc định Notebook (128 combos)", use_container_width=True):
                st.session_state.active_config = NOTEBOOK_BEST_CONFIG
                st.rerun()
        else:
            cur = st.session_state.active_config
            c1, c2 = st.columns(2)
            with c1:
                bb_period = st.number_input("BB Period", 5, 60, int(cur.bb_period), 1)
                sma_fast = st.number_input("SMA Fast", 5, 50, int(cur.sma_fast), 1)
                pctb_min = st.number_input("%B Min", 0.0, 1.5, float(cur.pctb_min), 0.05)
                top_n = st.number_input("Top N mã", 1, 20, int(cur.top_n), 1)
            with c2:
                bb_std = st.number_input("BB Std", 1.0, 4.0, float(cur.bb_std), 0.1)
                sma_slow = st.number_input("SMA Slow", 10, 200, int(cur.sma_slow), 5)
                pctb_max = st.number_input("%B Max", 0.1, 2.0, float(cur.pctb_max), 0.05)
                max_weight = st.slider("Max Weight/mã", 0.10, 1.00, float(cur.max_weight), 0.05)
            weight_bb = st.slider("Trọng số BB (phần còn lại là Trend)", 0.0, 1.0, float(cur.weight_bb), 0.05)
            lookback = st.select_slider("Lookback (phiên)", options=[21, 42, 63, 126, 189, 252], value=int(cur.lookback) if int(cur.lookback) in [21, 42, 63, 126, 189, 252] else 126)

            if sma_fast >= sma_slow:
                st.warning("Khuyến nghị `SMA Fast` nhỏ hơn `SMA Slow`.")
            if pctb_min >= pctb_max:
                st.error("`%B Min` phải nhỏ hơn `%B Max`.")
                st.stop()

            cfg = StrategyConfig(
                bb_period=int(bb_period),
                bb_std=float(bb_std),
                sma_fast=int(sma_fast),
                sma_slow=int(sma_slow),
                pctb_min=float(pctb_min),
                pctb_max=float(pctb_max),
                weight_bb=float(weight_bb),
                top_n=int(top_n),
                max_weight=float(max_weight),
                lookback=int(lookback),
            )
            st.session_state.active_config = cfg

    st.divider()
    st.caption(
        "Lưu ý: Dữ liệu kiểm định quá khứ chỉ mang tính chất nghiên cứu định lượng, "
        "không phải khuyến nghị đầu tư tài chính."
    )

# ==============================================================================
# NẠP & KIỂM TRA DỮ LIỆU
# ==============================================================================
if data_bytes is None:
    st.warning(
        "Vui lòng tải lên file `HOSE_2020_2023.csv` (hoặc đặt file cùng thư mục với `app.py` trên GitHub) để chạy phân tích."
    )
    st.stop()

try:
    with st.spinner("Đang đọc và kiểm định chất lượng dữ liệu..."):
        mkt = load_and_prepare_market_data(data_bytes, date_format_choice, use_adjusted)
except Exception as e:
    st.error(f"❌ Lỗi khi xử lý dữ liệu CSV: {e}")
    st.stop()

membership = None
if membership_file is not None:
    try:
        membership = parse_membership_csv(membership_file.getvalue())
    except Exception as e:
        st.error(f"❌ Lỗi đọc file Membership: {e}")
        st.stop()

dates = mkt["dates"]
closes = mkt["closes"]
split_idx = int(len(dates) * train_ratio)
train_dates = dates[:split_idx]
test_dates = dates[split_idx:]
train_start, train_end = train_dates[0], train_dates[-1]
test_start, test_end = test_dates[0], test_dates[-1]

# Thanh tóm tắt dữ liệu gọn trên đầu trang
st.markdown(
    f"""
    <div style="margin-bottom: 0.9rem;">
        <span class="status-badge badge-info">📁 {data_source_label}</span>
        <span class="status-badge badge-info">📅 {dates[0].date()} → {dates[-1].date()} ({len(dates)} phiên)</span>
        <span class="status-badge badge-info">🏢 {closes.shape[1]} mã CP</span>
        <span class="status-badge badge-info">Train: {len(train_dates)} phiên | Test: {len(test_dates)} phiên</span>
        <span class="status-badge {'badge-pass' if membership else 'badge-info'}">
            {'✅ Có file Membership' if membership else 'ℹ️ Universe: Toàn bộ mã khả dụng'}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# CHẠY BACKTEST CHÍNH (IN-SAMPLE, OUT-OF-SAMPLE & TOÀN GIAI ĐOẠN)
# ==============================================================================
with st.spinner("Đang mô phỏng Backtest & tối ưu hóa danh mục Minimum Variance..."):
    train_summary, train_curves, train_rebal = run_all_scenarios(
        mkt=mkt,
        cfg=cfg,
        start=train_start,
        end=train_end,
        label_name="Training (In-Sample)",
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        risk_free_annual=risk_free_annual,
        regime_sma=regime_sma,
        membership=membership,
    )
    test_summary, test_curves, test_rebal = run_all_scenarios(
        mkt=mkt,
        cfg=cfg,
        start=test_start,
        end=test_end,
        label_name="Testing (Out-of-Sample)",
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        risk_free_annual=risk_free_annual,
        regime_sma=regime_sma,
        membership=membership,
    )
    full_summary, full_curves, full_rebal = run_all_scenarios(
        mkt=mkt,
        cfg=cfg,
        start=dates[0],
        end=dates[-1],
        label_name="Toàn giai đoạn",
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        risk_free_annual=risk_free_annual,
        regime_sma=regime_sma,
        membership=membership,
    )

complete_summary = pd.concat([train_summary, test_summary], ignore_index=True)
rebalance_df = build_rebalance_df(full_rebal)
ind_all = get_indicators_for_config(cfg, closes)

# ==============================================================================
# TẠO 6 TABS CHỨC NĂNG
# ==============================================================================
tab_overview, tab_signals, tab_portfolio, tab_grid, tab_regime, tab_export = st.tabs(
    [
        "📊 Tổng quan & So sánh",
        "📈 Tín hiệu & Cổ phiếu",
        "💼 Danh mục & Tái cân bằng",
        "🔍 Tối ưu Grid Search",
        "🔄 So sánh Bộ lọc Regime",
        "🧪 Kiểm thử & Xuất báo cáo",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: TỔNG QUAN & SO SÁNH
# ------------------------------------------------------------------------------
with tab_overview:
    mv_train_row = train_summary.loc[train_summary["Phương án"] == "v3 + bộ lọc (MV)"].iloc[0]
    mv_test_row = test_summary.loc[test_summary["Phương án"] == "v3 + bộ lọc (MV)"].iloc[0]
    bm_train_row = train_summary.loc[train_summary["Phương án"] == "Chỉ số EW (Toàn rổ)"].iloc[0]
    bm_test_row = test_summary.loc[test_summary["Phương án"] == "Chỉ số EW (Toàn rổ)"].iloc[0]

    st.subheader(f"Chỉ tiêu nổi bật — Chiến lược `v3 + bộ lọc (MV)` (SMA {regime_sma})")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Train Return (IS)",
            f"{mv_train_row['Return']:+.2%}",
            f"Benchmark: {bm_train_row['Return']:+.2%} | CAGR: {mv_train_row['CAGR']:+.1%}",
            "pos" if mv_train_row["Return"] >= 0 else "neg",
        )
    with k2:
        render_kpi_card(
            "Train Sharpe (IS)",
            f"{mv_train_row['Sharpe']:.3f}",
            f"Benchmark: {bm_train_row['Sharpe']:.3f} | Vol: {mv_train_row['Volatility']:.1%}",
            "neu",
        )
    with k3:
        render_kpi_card(
            "Train Max Drawdown",
            f"{mv_train_row['MaxDrawdown']:.2%}",
            f"Benchmark: {bm_train_row['MaxDrawdown']:.2%}",
            "neg",
        )
    with k4:
        render_kpi_card(
            "Test Return (OOS)",
            f"{mv_test_row['Return']:+.2%}",
            f"Benchmark: {bm_test_row['Return']:+.2%} | CAGR: {mv_test_row['CAGR']:+.1%}",
            "pos" if mv_test_row["Return"] >= 0 else "neg",
        )
    with k5:
        render_kpi_card(
            "Test Sharpe / MaxDD",
            f"{mv_test_row['Sharpe']:.3f}",
            f"MaxDD: {mv_test_row['MaxDrawdown']:.2%} | BM Sharpe: {bm_test_row['Sharpe']:.3f}",
            "neu" if mv_test_row["Sharpe"] >= 0 else "neg",
        )

    st.markdown("---")
    view_period = st.radio(
        "Chọn giai đoạn hiển thị biểu đồ:",
        options=["Training (In-Sample)", "Testing (Out-of-Sample)", "Toàn giai đoạn (Train + Test)"],
        horizontal=True,
    )

    if view_period == "Training (In-Sample)":
        selected_curves = train_curves
        split_mark = None
        heat_curve = train_curves["v3 + bộ lọc (MV)"]
    elif view_period == "Testing (Out-of-Sample)":
        selected_curves = test_curves
        split_mark = None
        heat_curve = test_curves["v3 + bộ lọc (MV)"]
    else:
        selected_curves = full_curves
        split_mark = test_start
        heat_curve = full_curves["v3 + bộ lọc (MV)"]

    st.plotly_chart(
        plot_equity_and_drawdown(selected_curves, initial_cash, view_period, split_date=split_mark),
        use_container_width=True,
    )

    st.subheader("Bảng đánh giá đầy đủ các phương án (Train & Test)")
    st.dataframe(style_summary_dataframe(complete_summary), use_container_width=True, hide_index=True)

    # Chỉ tiêu nâng cao bổ sung
    with st.expander("📐 Xem thêm chỉ tiêu quản trị rủi ro (Sortino, Calmar, Win Rate)", expanded=False):
        extra_rows = []
        for stage_lbl, c_dict, s_df in [
            ("Training (In-Sample)", train_curves, train_summary),
            ("Testing (Out-of-Sample)", test_curves, test_summary),
        ]:
            for _, row in s_df.iterrows():
                name = row["Phương án"]
                ext = compute_extra_metrics(c_dict[name], row.to_dict())
                extra_rows.append(
                    {
                        "Giai đoạn": stage_lbl,
                        "Phương án": name,
                        "Sortino": ext["Sortino"],
                        "Calmar": ext["Calmar"],
                        "Win Rate (ngày có vị thế)": ext["WinRate"],
                    }
                )
        extra_df = pd.DataFrame(extra_rows)
        st.dataframe(
            extra_df.style.format(
                {
                    "Sortino": "{:.3f}",
                    "Calmar": "{:.3f}",
                    "Win Rate (ngày có vị thế)": "{:.2%}",
                },
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.plotly_chart(
        plot_monthly_returns_heatmap(
            heat_curve,
            f"Bản đồ nhiệt lợi nhuận theo tháng (%) — v3 + bộ lọc (MV) [{view_period}]",
        ),
        use_container_width=True,
    )

# ------------------------------------------------------------------------------
# TAB 2: TÍN HIỆU & CỔ PHIẾU
# ------------------------------------------------------------------------------
with tab_signals:
    st.subheader("Bộ lọc xu hướng thị trường chung (Market Regime Filter)")
    mkt_lvl = mkt["mkt_level"]
    sma_series = mkt_lvl.rolling(regime_sma, min_periods=regime_sma).mean()
    regime_on_series = mkt_lvl > sma_series
    latest_day = dates[-1]
    latest_regime = bool(regime_on_series.iloc[-1])

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        render_kpi_card(
            f"Trạng thái phiên cuối ({latest_day.date()})",
            "RISK-ON 🟢" if latest_regime else "RISK-OFF 🔴",
            f"EW Index: {mkt_lvl.iloc[-1]:.2f} vs SMA {regime_sma}: {sma_series.iloc[-1]:.2f}",
            "pos" if latest_regime else "neg",
        )
    with rc2:
        valid_reg = regime_on_series.loc[sma_series.dropna().index]
        pct_on = float(valid_reg.mean()) if len(valid_reg) else 0.0
        render_kpi_card(
            "Tỷ lệ thời gian thị trường ON",
            f"{pct_on:.1%}",
            f"{int(valid_reg.sum())}/{len(valid_reg)} phiên đủ dữ liệu SMA {regime_sma}",
            "neu",
        )
    with rc3:
        last_sig_df = select_stocks_v3(latest_day, cfg, ind_all, closes, mkt["returns"], membership)
        render_kpi_card(
            "Số mã đạt chuẩn tại phiên cuối",
            f"{len(last_sig_df)} / {cfg.top_n}",
            "Trước khi áp dụng bộ lọc Regime" if not latest_regime else "Đủ điều kiện mở vị thế",
            "neu",
        )

    st.plotly_chart(
        plot_market_regime(mkt, regime_sma=regime_sma, alt_sma=100, split_date=test_start),
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader(f"Top cổ phiếu đạt tín hiệu mua tại ngày `{latest_day.date()}`")
    if not last_sig_df.empty:
        w_latest = optimize_portfolio_weights(latest_day, last_sig_df, cfg, mkt["returns"])
        sig_show = last_sig_df.copy()
        sig_show["Tỷ trọng MV (%)"] = sig_show["ticker"].map(w_latest).fillna(0.0) * 100.0
        st.dataframe(
            sig_show[["ticker", "close", "pctb", "sma_fast", "sma_slow", "spread", "score", "Tỷ trọng MV (%)"]]
            .rename(
                columns={
                    "ticker": "Mã CP",
                    "close": "Giá Close",
                    "pctb": "BB %B",
                    "sma_fast": f"SMA {cfg.sma_fast}",
                    "sma_slow": f"SMA {cfg.sma_slow}",
                    "spread": "SMA Spread",
                    "score": "Điểm tổng hợp",
                }
            )
            .style.format(
                {
                    "Giá Close": "{:.2f}",
                    "BB %B": "{:.3f}",
                    f"SMA {cfg.sma_fast}": "{:.2f}",
                    f"SMA {cfg.sma_slow}": "{:.2f}",
                    "SMA Spread": "{:+.2%}",
                    "Điểm tổng hợp": "{:.3f}",
                    "Tỷ trọng MV (%)": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Không có cổ phiếu nào thỏa mãn đầy đủ điều kiện lọc BB + SMA tại phiên cuối cùng.")

    st.markdown("---")
    st.subheader("Phân tích kỹ thuật chi tiết từng mã cổ phiếu")
    col_t1, col_t2 = st.columns([2, 1])
    default_ticker_list = last_sig_df["ticker"].tolist() if not last_sig_df.empty else list(closes.columns)
    all_tickers = sorted(closes.columns.tolist())
    default_idx = all_tickers.index(default_ticker_list[0]) if default_ticker_list[0] in all_tickers else 0
    with col_t1:
        chosen_ticker = st.selectbox("Chọn mã cổ phiếu:", options=all_tickers, index=default_idx)
    with col_t2:
        lookback_view = st.select_slider(
            "Khoảng thời gian hiển thị:",
            options=[126, 252, 504, len(dates)],
            value=min(252, len(dates)),
            format_func=lambda x: "Tất cả" if x == len(dates) else f"{x} phiên (~{x // 21} tháng)",
        )

    st.plotly_chart(
        plot_ticker_technicals(chosen_ticker, mkt, cfg, ind_all, lookback_days=lookback_view),
        use_container_width=True,
    )

# ------------------------------------------------------------------------------
# TAB 3: DANH MỤC & TÁI CÂN BẰNG
# ------------------------------------------------------------------------------
with tab_portfolio:
    st.subheader("Phân bổ danh mục kỳ tái cân bằng gần nhất")
    if full_rebal:
        last_rec = full_rebal[-1]
        c_left, c_right = st.columns([1.05, 1.35])

        with c_left:
            st.markdown(
                f"""
                - **Ngày tín hiệu:** `{last_rec['signal_date'].date()}`
                - **Ngày thực thi (T+1):** `{last_rec['exec_date'].date()}`
                - **Trạng thái thị trường:** {'🟢 RISK-ON' if last_rec['regime_on'] else '🔴 RISK-OFF (Giữ tiền mặt)'}
                - **Turnover kỳ này:** `{last_rec['turnover']:.2%}`
                - **Phí giao dịch ước tính:** `{last_rec['cost']:,.0f}`
                """
            )
            if last_rec["weights"]:
                pie_df = pd.DataFrame(
                    [{"Tài sản": t, "Tỷ trọng (%)": w * 100} for t, w in last_rec["weights"].items()]
                )
                if last_rec["cash_weight"] > 1e-4:
                    pie_df = pd.concat(
                        [
                            pie_df,
                            pd.DataFrame([{"Tài sản": "TIỀN MẶT", "Tỷ trọng (%)": last_rec["cash_weight"] * 100}]),
                        ],
                        ignore_index=True,
                    )
                fig_pie = px.pie(
                    pie_df,
                    names="Tài sản",
                    values="Tỷ trọng (%)",
                    hole=0.45,
                    title="Cơ cấu tỷ trọng danh mục tối ưu",
                )
                fig_pie.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("Danh mục kỳ gần nhất nắm giữ **100% tiền mặt** (bộ lọc Regime OFF hoặc không có mã đạt điều kiện).")

        with c_right:
            st.markdown("#### 🧮 Mô phỏng phân bổ vốn thực tế")
            invest_amount = st.number_input(
                "Nhập số vốn bạn muốn mô phỏng đầu tư:",
                min_value=1_000_000,
                max_value=100_000_000_000,
                value=int(max(100_000_000, initial_cash)),
                step=10_000_000,
                format="%d",
            )
            if last_rec["weights"]:
                sim_rows = []
                last_prices = closes.loc[last_rec["exec_date"]]
                for t, w in sorted(last_rec["weights"].items(), key=lambda x: -x[1]):
                    alloc_val = invest_amount * w
                    px_val = float(last_prices.get(t, np.nan))
                    sim_rows.append(
                        {
                            "Mã CP": t,
                            "Điểm": last_rec["scores"].get(t, np.nan),
                            "Tỷ trọng (%)": w * 100,
                            "Giá tham chiếu": px_val,
                            "Giá trị phân bổ": alloc_val,
                        }
                    )
                if last_rec["cash_weight"] > 1e-4:
                    sim_rows.append(
                        {
                            "Mã CP": "TIỀN MẶT",
                            "Điểm": np.nan,
                            "Tỷ trọng (%)": last_rec["cash_weight"] * 100,
                            "Giá tham chiếu": np.nan,
                            "Giá trị phân bổ": invest_amount * last_rec["cash_weight"],
                        }
                    )
                sim_df = pd.DataFrame(sim_rows)
                st.dataframe(
                    sim_df.style.format(
                        {
                            "Điểm": "{:.3f}",
                            "Tỷ trọng (%)": "{:.2f}%",
                            "Giá tham chiếu": "{:.2f}",
                            "Giá trị phân bổ": "{:,.0f}",
                        },
                        na_rep="—",
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info(f"Khuyến nghị theo quy tắc chiến lược: giữ toàn bộ **{invest_amount:,.0f}** ở trạng thái tiền mặt.")

    st.markdown("---")
    st.plotly_chart(plot_stacked_allocations(full_rebal), use_container_width=True)

    st.subheader("Nhật ký tái cân bằng toàn lịch sử")
    st.dataframe(
        rebalance_df.style.format({"Turnover": "{:.2%}", "Phí giao dịch": "{:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )

# ------------------------------------------------------------------------------
# TAB 4: TỐI ƯU GRID SEARCH
# ------------------------------------------------------------------------------
with tab_grid:
    st.subheader("Quét lưới tham số tối ưu hóa trên tập Train (Grid Search)")
    st.write(
        "Quét các tổ hợp trong `PARAM_GRID` (chỉ tối ưu trên **tập Train In-Sample** nhằm hạn chế rò rỉ dữ liệu Test) "
        "và chọn cấu hình có **Sharpe Ratio** cao nhất cho chiến lược `v3 + bộ lọc (MV)`."
    )

    combinations = build_param_combinations()
    col_g1, col_g2, col_g3 = st.columns([1.4, 1.4, 1.2])
    with col_g1:
        grid_mode = st.selectbox(
            "Phạm vi quét:",
            options=[
                "Nhanh (16 tổ hợp đầu — giống Cell 5)",
                "Đầy đủ (128 tổ hợp — giống Cell Full Grid)",
            ],
            index=0,
        )
    with col_g2:
        st.metric("Tổng số tổ hợp sẽ chạy", "16" if "16" in grid_mode else str(len(combinations)))
    with col_g3:
        st.write("")
        run_grid_btn = st.button("🚀 Bắt đầu chạy Grid Search", type="primary", use_container_width=True)

    with st.expander("Xem chi tiết lưới tham số PARAM_GRID", expanded=False):
        st.json(PARAM_GRID)

    if run_grid_btn:
        target_combos = combinations[:16] if "16" in grid_mode else combinations
        progress_bar = st.progress(0, text="Đang khởi tạo Grid Search...")
        status_text = st.empty()

        # Cache indicator dicts theo (bb_period, bb_std, sma_fast, sma_slow) để tăng tốc mạnh
        ind_cache: Dict[tuple, dict] = {}
        rows = []
        best_sharpe = -np.inf
        best_cfg_found = None

        for i, params in enumerate(target_combos):
            g_cfg = StrategyConfig(
                bb_period=params["bb_period"],
                bb_std=params["bb_std"],
                sma_fast=params["sma_pair"][0],
                sma_slow=params["sma_pair"][1],
                pctb_min=params["pctb_min"],
                weight_bb=params["weight_bb"],
                max_weight=params["max_weight"],
                lookback=params["lookback"],
            )
            ind_key = (g_cfg.bb_period, g_cfg.bb_std, g_cfg.sma_fast, g_cfg.sma_slow)
            if ind_key not in ind_cache:
                ind_cache[ind_key] = get_indicators_for_config(g_cfg, closes)

            curve_g, _ = run_backtest(
                mkt=mkt,
                cfg=g_cfg,
                start=train_start,
                end=train_end,
                initial_cash=initial_cash,
                cost_rate=cost_rate,
                regime_sma=regime_sma,
                method="min_variance",
                filter_regime=True,
                membership=membership,
                indicators=ind_cache[ind_key],
                record_rebalances=False,
            )
            met_g = evaluate_metrics(curve_g, initial_cash, risk_free_annual)
            rows.append(
                {
                    "bb_period": g_cfg.bb_period,
                    "bb_std": g_cfg.bb_std,
                    "sma_fast": g_cfg.sma_fast,
                    "sma_slow": g_cfg.sma_slow,
                    "pctb_min": g_cfg.pctb_min,
                    "weight_bb": g_cfg.weight_bb,
                    "max_weight": g_cfg.max_weight,
                    "lookback": g_cfg.lookback,
                    "Return": met_g["Return"],
                    "CAGR": met_g["CAGR"],
                    "Volatility": met_g["Volatility"],
                    "Sharpe": met_g["Sharpe"],
                    "MaxDrawdown": met_g["MaxDrawdown"],
                    "AvgHoldings": met_g["AvgHoldings"],
                    "TotalCost": met_g["TotalCost"],
                }
            )
            if np.isfinite(met_g["Sharpe"]) and met_g["Sharpe"] > best_sharpe:
                best_sharpe = met_g["Sharpe"]
                best_cfg_found = g_cfg

            pct_done = (i + 1) / len(target_combos)
            progress_bar.progress(
                pct_done,
                text=f"Đang quét {i + 1}/{len(target_combos)} tổ hợp | Best Sharpe tạm thời: {best_sharpe:.4f}",
            )

        status_text.success(f"✅ Hoàn thành quét {len(target_combos)} tổ hợp! Best Sharpe trên Train: **{best_sharpe:.4f}**")
        grid_df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
        st.session_state.grid_results = grid_df
        st.session_state.best_grid_config = best_cfg_found

    if st.session_state.grid_results is not None:
        gdf = st.session_state.grid_results
        top_row = gdf.iloc[0]

        st.markdown("#### 🏆 Top 10 cấu hình tốt nhất (Sắp xếp theo Sharpe Train)")
        st.dataframe(
            gdf.head(10).style.format(
                {
                    "Return": "{:+.2%}",
                    "CAGR": "{:+.2%}",
                    "Volatility": "{:.2%}",
                    "Sharpe": "{:.4f}",
                    "MaxDrawdown": "{:.2%}",
                    "AvgHoldings": "{:.2f}",
                    "TotalCost": "{:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        if st.button("✅ Áp dụng bộ tham số Top #1 vào toàn bộ Web App", type="secondary"):
            best_c = StrategyConfig(
                bb_period=int(top_row["bb_period"]),
                bb_std=float(top_row["bb_std"]),
                sma_fast=int(top_row["sma_fast"]),
                sma_slow=int(top_row["sma_slow"]),
                pctb_min=float(top_row["pctb_min"]),
                pctb_max=1.0,
                weight_bb=float(top_row["weight_bb"]),
                top_n=5,
                max_weight=float(top_row["max_weight"]),
                lookback=int(top_row["lookback"]),
            )
            st.session_state.active_config = best_c
            st.rerun()

        fig_sc = px.scatter(
            gdf,
            x="MaxDrawdown",
            y="Sharpe",
            color="Return",
            size=np.clip(gdf["CAGR"].fillna(0) * 100 + 20, 5, 60),
            hover_data=["bb_period", "bb_std", "sma_fast", "sma_slow", "pctb_min", "weight_bb", "max_weight", "lookback"],
            title="Phân bố hiệu năng Grid Search: Sharpe Ratio vs Max Drawdown (Tập Train)",
            color_continuous_scale="Viridis",
        )
        fig_sc.update_layout(height=420, margin=dict(l=40, r=20, t=55, b=30))
        st.plotly_chart(fig_sc, use_container_width=True)
    else:
        st.info("Nhấn **🚀 Bắt đầu chạy Grid Search** ở trên để quét và trực quan hóa kết quả các tổ hợp tham số.")

# ------------------------------------------------------------------------------
# TAB 5: SO SÁNH BỘ LỌC REGIME (SMA 200 vs SMA 100 vs TÙY CHỈNH)
# ------------------------------------------------------------------------------
with tab_regime:
    st.subheader("Thử nghiệm độ nhạy bộ lọc Regime (Giống mục SMA 100 trong Notebook)")
    col_r1, col_r2 = st.columns([1.2, 2])
    with col_r1:
        alt_sma = st.select_slider(
            "Chọn chu kỳ SMA so sánh:",
            options=[50, 75, 100, 120, 150, 200, 250],
            value=100,
        )
    with col_r2:
        stage_choice = st.radio(
            "Giai đoạn kiểm thử:",
            options=["Testing (Out-of-Sample)", "Training (In-Sample)", "Cả hai (Train & Test)"],
            horizontal=True,
        )

    def eval_regime_pair(start_d, end_d, lbl):
        rows_r = []
        curves_r = {}
        configs_r = [
            (f"v3 + bộ lọc MV (SMA {regime_sma})", True, regime_sma),
            (f"v3 + bộ lọc MV (SMA {alt_sma})", True, alt_sma),
            ("v3 không lọc (MV)", False, regime_sma),
        ]
        # Loại trùng nhãn nếu alt_sma == regime_sma
        seen = set()
        for nm, uf, sma_p in configs_r:
            if nm in seen:
                continue
            seen.add(nm)
            crv, _ = run_backtest(
                mkt, cfg, start_d, end_d, initial_cash, cost_rate, sma_p, "min_variance", uf, membership, ind_all
            )
            curves_r[nm] = crv
            m = evaluate_metrics(crv, initial_cash, risk_free_annual)
            m["Phương án"] = nm
            m["Giai đoạn"] = lbl
            rows_r.append(m)

        bm = build_benchmark_curve(mkt, start_d, end_d, initial_cash)
        curves_r["Chỉ số EW (Toàn rổ)"] = bm
        mb = evaluate_metrics(bm, initial_cash, risk_free_annual)
        mb["Phương án"] = "Chỉ số EW (Toàn rổ)"
        mb["Giai đoạn"] = lbl
        rows_r.append(mb)

        cols_r = [
            "Giai đoạn", "Phương án", "Return", "CAGR", "Volatility",
            "Sharpe", "MaxDrawdown", "TotalCost", "TotalTurnover",
            "AvgHoldings", "InvestedDays",
        ]
        return pd.DataFrame(rows_r)[cols_r], curves_r

    if stage_choice == "Testing (Out-of-Sample)":
        regime_df, reg_curves = eval_regime_pair(test_start, test_end, "Testing (Out-of-Sample)")
    elif stage_choice == "Training (In-Sample)":
        regime_df, reg_curves = eval_regime_pair(train_start, train_end, "Training (In-Sample)")
    else:
        r_tr, _ = eval_regime_pair(train_start, train_end, "Training (In-Sample)")
        r_te, _ = eval_regime_pair(test_start, test_end, "Testing (Out-of-Sample)")
        regime_df = pd.concat([r_tr, r_te], ignore_index=True)
        _, reg_curves = eval_regime_pair(dates[0], dates[-1], "Toàn giai đoạn")

    st.dataframe(style_summary_dataframe(regime_df), use_container_width=True, hide_index=True)

    fig_reg = go.Figure()
    palette = ["#1d4ed8", "#059669", "#b91c1c", "#6b7280"]
    for idx_c, (nm, crv) in enumerate(reg_curves.items()):
        fig_reg.add_trace(
            go.Scatter(
                x=crv.index,
                y=crv["equity"] / initial_cash * 100.0,
                name=nm,
                line=dict(color=palette[idx_c % len(palette)], width=2.2 if idx_c < 2 else 1.6),
            )
        )
    if stage_choice == "Cả hai (Train & Test)":
        fig_reg.add_vline(
            x=pd.Timestamp(test_start).strftime("%Y-%m-%d"),
            line_dash="dash",
            line_color="#f59e0b",
            line_width=1.5,
        )
    fig_reg.update_layout(
        title=f"So sánh đường cong tài sản: SMA {regime_sma} vs SMA {alt_sma} vs Không lọc",
        yaxis_title="Giá trị (Base 100)",
        height=440,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=20, t=60, b=30),
    )
    st.plotly_chart(fig_reg, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 6: KIỂM THỬ & XUẤT BÁO CÁO
# ------------------------------------------------------------------------------
with tab_export:
    st.subheader("🧪 Kiểm thử ràng buộc kỹ thuật tự động (Assert Tests)")
    tests = run_assert_tests(
        curve=train_curves["v3 + bộ lọc (MV)"],
        start=train_start,
        cfg=cfg,
        has_volume=mkt["volumes"] is not None,
    )
    all_passed = all(t["passed"] for t in tests)
    if all_passed:
        st.success("✅ Tất cả kiểm thử ràng buộc tự động trên tập Train đã **ĐẠT**!")
    else:
        st.error("❌ Có kiểm thử ràng buộc chưa đạt — vui lòng kiểm tra chi tiết bên dưới.")

    for t in tests:
        badge = (
            '<span class="status-badge badge-pass">PASS</span>'
            if t["passed"]
            else '<span class="status-badge badge-fail">FAIL</span>'
        )
        st.markdown(
            f"""
            <div class="assert-row">
                {badge} <strong>{t['name']}</strong>
                <div style="font-size:0.84rem; opacity:0.8; margin-top:0.2rem;">{t['detail']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("📥 Tải xuống Báo cáo & Cấu hình")
    sys_params_dict = {
        "initial_cash": initial_cash,
        "cost_rate": cost_rate,
        "risk_free": risk_free_annual,
        "train_ratio": train_ratio,
        "regime_sma": regime_sma,
        "train_start": str(train_start.date()),
        "train_end": str(train_end.date()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    excel_bytes = export_excel_bytes(
        complete_summary=complete_summary,
        cfg=cfg,
        system_params=sys_params_dict,
        train_curves=train_curves,
        test_curves=test_curves,
        rebalance_df=rebalance_df,
        grid_df=st.session_state.grid_results,
        regime_df=regime_df,
    )
    json_bytes = json.dumps(
        {"strategy_config": asdict(cfg), "system_config": sys_params_dict},
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")

    cd1, cd2 = st.columns(2)
    with cd1:
        st.download_button(
            label="📊 Tải báo cáo Excel đa sheet (BB_SMA_Portfolio_Results.xlsx)",
            data=excel_bytes,
            file_name="BB_SMA_Portfolio_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
    with cd2:
        st.download_button(
            label="🔒 Tải cấu hình chiến lược (strategy_config.json)",
            data=json_bytes,
            file_name="strategy_config.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("---")
    st.subheader("Thông tin & Xem trước dữ liệu đầu vào")
    dq1, dq2, dq3, dq4 = st.columns(4)
    dq1.metric("Số dòng dữ liệu", f"{mkt['raw_rows']:,}")
    dq2.metric("Số mã cổ phiếu", f"{closes.shape[1]}")
    dq3.metric("Số phiên giao dịch", f"{len(dates)}")
    dq4.metric("Số kỳ tái cân bằng", f"{len(mkt['schedule'])}")
    st.caption(f"Loại giá đang dùng: **{mkt['price_type']}** | Có cột Volume: **{'Có' if mkt['volumes'] is not None else 'Không'}**")
    st.dataframe(mkt["data"].head(15), use_container_width=True, hide_index=True)
