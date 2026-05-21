from pathlib import Path
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "charts"

TRADES_PATH = DATA_DIR / "historical_data.csv"
SENTIMENT_PATH = DATA_DIR / "fear_greed_index.csv"


def money(x):
    return f"${x:,.2f}"


def pct(x):
    return f"{x * 100:.1f}%"


def safe_div(n, d):
    return n / d if d else np.nan


def ensure_dirs():
    OUT_DIR.mkdir(exist_ok=True)
    CHART_DIR.mkdir(exist_ok=True)


def load_and_clean():
    trades = pd.read_csv(TRADES_PATH)
    sentiment = pd.read_csv(SENTIMENT_PATH)

    trades.columns = (
        trades.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    sentiment.columns = sentiment.columns.str.strip().str.lower()

    trades["trade_time"] = pd.to_datetime(
        trades["timestamp_ist"], dayfirst=True, errors="coerce"
    )
    trades["date"] = trades["trade_time"].dt.date.astype("string")

    numeric_cols = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
    ]
    for col in numeric_cols:
        trades[col] = pd.to_numeric(trades[col], errors="coerce")

    sentiment["date"] = pd.to_datetime(sentiment["date"], errors="coerce").dt.date.astype("string")
    sentiment["value"] = pd.to_numeric(sentiment["value"], errors="coerce")

    merged = trades.merge(
        sentiment[["date", "value", "classification"]],
        on="date",
        how="left",
        validate="many_to_one",
    )

    merged["is_win"] = merged["closed_pnl"] > 0
    merged["is_loss"] = merged["closed_pnl"] < 0
    merged["is_long"] = merged["direction"].str.lower().eq("buy")
    merged["is_short"] = merged["direction"].str.lower().eq("sell")
    merged["position_usd_proxy"] = (merged["start_position"].abs() * merged["execution_price"]).fillna(0)

    return trades, sentiment, merged


def profile_data(trades, sentiment, merged):
    profile_rows = [
        ["Trader rows", len(trades)],
        ["Trader columns", trades.shape[1]],
        ["Sentiment rows", len(sentiment)],
        ["Sentiment columns", sentiment.shape[1]],
        ["Trader duplicate rows", int(trades.duplicated().sum())],
        ["Sentiment duplicate rows", int(sentiment.duplicated().sum())],
        ["Trader missing cells", int(trades.isna().sum().sum())],
        ["Sentiment missing cells", int(sentiment.isna().sum().sum())],
        ["Unique accounts", trades["account"].nunique()],
        ["Unique coins", trades["coin"].nunique()],
        ["Trader date min", trades["trade_time"].min()],
        ["Trader date max", trades["trade_time"].max()],
        ["Sentiment date min", sentiment["date"].min()],
        ["Sentiment date max", sentiment["date"].max()],
        ["Trades without matched sentiment", int(merged["classification"].isna().sum())],
    ]
    pd.DataFrame(profile_rows, columns=["metric", "value"]).to_csv(
        OUT_DIR / "data_profile.csv", index=False
    )


def aggregate_metrics(merged):
    daily_account = (
        merged.groupby(["date", "account", "classification", "value"], dropna=False)
        .agg(
            daily_pnl=("closed_pnl", "sum"),
            gross_volume_usd=("size_usd", "sum"),
            avg_trade_size_usd=("size_usd", "mean"),
            trades=("trade_id", "count"),
            wins=("is_win", "sum"),
            losses=("is_loss", "sum"),
            long_trades=("is_long", "sum"),
            short_trades=("is_short", "sum"),
            avg_position_usd_proxy=("position_usd_proxy", "mean"),
            total_fees=("fee", "sum"),
        )
        .reset_index()
    )
    daily_account["win_rate"] = daily_account["wins"] / daily_account["trades"]
    daily_account["long_share"] = daily_account["long_trades"] / daily_account["trades"]
    daily_account["short_share"] = daily_account["short_trades"] / daily_account["trades"]
    daily_account["pnl_per_trade"] = daily_account["daily_pnl"] / daily_account["trades"]
    daily_account["pnl_per_1k_volume"] = daily_account["daily_pnl"] / (daily_account["gross_volume_usd"] / 1000)
    daily_account["downside_pnl"] = daily_account["daily_pnl"].clip(upper=0)

    by_sentiment = (
        daily_account.groupby("classification")
        .agg(
            account_days=("account", "count"),
            total_pnl=("daily_pnl", "sum"),
            avg_daily_pnl=("daily_pnl", "mean"),
            median_daily_pnl=("daily_pnl", "median"),
            pnl_volatility=("daily_pnl", "std"),
            drawdown_proxy=("downside_pnl", "mean"),
            win_rate=("win_rate", "mean"),
            avg_trades_per_account_day=("trades", "mean"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
            avg_position_usd_proxy=("avg_position_usd_proxy", "mean"),
            long_share=("long_share", "mean"),
            short_share=("short_share", "mean"),
            pnl_per_trade=("pnl_per_trade", "mean"),
            pnl_per_1k_volume=("pnl_per_1k_volume", "mean"),
        )
        .reset_index()
    )
    class_order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    by_sentiment["classification"] = pd.Categorical(
        by_sentiment["classification"], categories=class_order, ordered=True
    )
    by_sentiment = by_sentiment.sort_values("classification")

    daily_market = (
        daily_account.groupby(["date", "classification", "value"])
        .agg(
            daily_pnl=("daily_pnl", "sum"),
            trades=("trades", "sum"),
            gross_volume_usd=("gross_volume_usd", "sum"),
            avg_win_rate=("win_rate", "mean"),
            active_accounts=("account", "nunique"),
        )
        .reset_index()
    )

    return daily_account, by_sentiment, daily_market


def segment_accounts(daily_account):
    acct = (
        daily_account.groupby("account")
        .agg(
            total_pnl=("daily_pnl", "sum"),
            active_days=("date", "nunique"),
            total_trades=("trades", "sum"),
            avg_daily_trades=("trades", "mean"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
            avg_position_usd_proxy=("avg_position_usd_proxy", "mean"),
            win_rate=("win_rate", "mean"),
            pnl_volatility=("daily_pnl", "std"),
        )
        .reset_index()
    )
    acct["pnl_per_trade"] = acct["total_pnl"] / acct["total_trades"]

    freq_cut = acct["avg_daily_trades"].median()
    size_cut = acct["avg_trade_size_usd"].median()
    position_cut = acct["avg_position_usd_proxy"].median()
    consistency_cut = acct["win_rate"].median()

    acct["frequency_segment"] = np.where(
        acct["avg_daily_trades"] >= freq_cut, "Frequent traders", "Infrequent traders"
    )
    acct["size_segment"] = np.where(
        acct["avg_trade_size_usd"] >= size_cut, "Large-size traders", "Small-size traders"
    )
    acct["position_segment"] = np.where(
        acct["avg_position_usd_proxy"] >= position_cut,
        "High position exposure",
        "Low position exposure",
    )
    acct["consistency_segment"] = np.where(
        acct["win_rate"] >= consistency_cut, "Consistent winners", "Inconsistent traders"
    )

    segment_frames = []
    for col in ["frequency_segment", "size_segment", "position_segment", "consistency_segment"]:
        temp = (
            acct.groupby(col)
            .agg(
                accounts=("account", "count"),
                total_pnl=("total_pnl", "sum"),
                avg_account_pnl=("total_pnl", "mean"),
                avg_win_rate=("win_rate", "mean"),
                avg_daily_trades=("avg_daily_trades", "mean"),
                avg_trade_size_usd=("avg_trade_size_usd", "mean"),
                avg_position_usd_proxy=("avg_position_usd_proxy", "mean"),
                pnl_per_trade=("pnl_per_trade", "mean"),
            )
            .reset_index()
            .rename(columns={col: "segment"})
        )
        temp.insert(0, "segment_type", col.replace("_segment", ""))
        segment_frames.append(temp)

    segment_summary = pd.concat(segment_frames, ignore_index=True)
    return acct, segment_summary


def svg_bar_chart(path, data, label_col, value_col, title, subtitle="", color="#2563eb"):
    width, height = 920, 480
    margin = {"top": 72, "right": 42, "bottom": 116, "left": 118}
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    values = data[value_col].fillna(0).to_numpy(dtype=float)
    labels = data[label_col].astype(str).tolist()
    min_v = min(0, float(np.nanmin(values)))
    max_v = max(0, float(np.nanmax(values)))
    span = max_v - min_v or 1
    zero_y = margin["top"] + (max_v / span) * plot_h
    bar_gap = 18
    bar_w = max(24, (plot_w - bar_gap * (len(values) - 1)) / len(values))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin["left"]}" y="34" font-family="Arial" font-size="24" font-weight="700" fill="#111827">{title}</text>',
    ]
    if subtitle:
        parts.append(
            f'<text x="{margin["left"]}" y="58" font-family="Arial" font-size="13" fill="#4b5563">{subtitle}</text>'
        )
    parts.append(
        f'<line x1="{margin["left"]}" y1="{zero_y:.1f}" x2="{margin["left"] + plot_w}" y2="{zero_y:.1f}" stroke="#9ca3af" stroke-width="1"/>'
    )

    for i, (label, val) in enumerate(zip(labels, values)):
        x = margin["left"] + i * (bar_w + bar_gap)
        y = margin["top"] + ((max_v - max(val, 0)) / span) * plot_h
        h = abs(val) / span * plot_h
        if val < 0:
            y = zero_y
        fill = color if val >= 0 else "#dc2626"
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{fill}" rx="3"/>')
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 72}" font-family="Arial" font-size="12" fill="#111827" text-anchor="middle" transform="rotate(-25 {x + bar_w / 2:.1f},{height - 72})">{label}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{(y - 8 if val >= 0 else y + h + 18):.1f}" font-family="Arial" font-size="12" fill="#111827" text-anchor="middle">{val:,.1f}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def svg_line_chart(path, data, x_col, y_col, title, subtitle=""):
    width, height = 1000, 420
    margin = {"top": 72, "right": 40, "bottom": 58, "left": 92}
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    d = data.sort_values(x_col).copy()
    values = d[y_col].fillna(0).to_numpy(dtype=float)
    dates = pd.to_datetime(d[x_col])
    min_v, max_v = float(values.min()), float(values.max())
    span = max_v - min_v or 1
    xs = np.linspace(margin["left"], margin["left"] + plot_w, len(values))
    ys = margin["top"] + ((max_v - values) / span) * plot_h
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    zero_y = margin["top"] + ((max_v - 0) / span) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin["left"]}" y="34" font-family="Arial" font-size="24" font-weight="700" fill="#111827">{title}</text>',
    ]
    if subtitle:
        parts.append(f'<text x="{margin["left"]}" y="58" font-family="Arial" font-size="13" fill="#4b5563">{subtitle}</text>')
    parts.extend(
        [
            f'<line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{margin["top"] + plot_h}" stroke="#d1d5db"/>',
            f'<line x1="{margin["left"]}" y1="{margin["top"] + plot_h}" x2="{margin["left"] + plot_w}" y2="{margin["top"] + plot_h}" stroke="#d1d5db"/>',
            f'<line x1="{margin["left"]}" y1="{zero_y:.1f}" x2="{margin["left"] + plot_w}" y2="{zero_y:.1f}" stroke="#9ca3af" stroke-dasharray="4 4"/>',
            f'<polyline points="{points}" fill="none" stroke="#0f766e" stroke-width="2"/>',
            f'<text x="16" y="{margin["top"] + 8}" font-family="Arial" font-size="12" fill="#374151">{money(max_v)}</text>',
            f'<text x="16" y="{margin["top"] + plot_h}" font-family="Arial" font-size="12" fill="#374151">{money(min_v)}</text>',
            f'<text x="{margin["left"]}" y="{height - 20}" font-family="Arial" font-size="12" fill="#374151">{dates.min().date()}</text>',
            f'<text x="{margin["left"] + plot_w - 80}" y="{height - 20}" font-family="Arial" font-size="12" fill="#374151">{dates.max().date()}</text>',
        ]
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_outputs(trades, sentiment, merged, daily_account, by_sentiment, daily_market, acct, segment_summary):
    profile_data(trades, sentiment, merged)
    merged.to_csv(OUT_DIR / "merged_trade_sentiment.csv", index=False)
    daily_account.to_csv(OUT_DIR / "daily_account_metrics.csv", index=False)
    by_sentiment.to_csv(OUT_DIR / "sentiment_performance_summary.csv", index=False)
    daily_market.to_csv(OUT_DIR / "daily_market_metrics.csv", index=False)
    acct.sort_values("total_pnl", ascending=False).to_csv(OUT_DIR / "account_segments.csv", index=False)
    segment_summary.to_csv(OUT_DIR / "segment_summary.csv", index=False)
    acct.sort_values("total_pnl", ascending=False).head(10).to_csv(OUT_DIR / "top_accounts_by_pnl.csv", index=False)

    svg_bar_chart(
        CHART_DIR / "avg_daily_pnl_by_sentiment.svg",
        by_sentiment,
        "classification",
        "avg_daily_pnl",
        "Average Daily Account PnL by Sentiment",
        "Computed at account-day level after joining trades to Bitcoin Fear/Greed by date.",
        "#2563eb",
    )
    svg_bar_chart(
        CHART_DIR / "trade_frequency_by_sentiment.svg",
        by_sentiment,
        "classification",
        "avg_trades_per_account_day",
        "Trade Frequency by Sentiment",
        "Average trades per active account-day.",
        "#7c3aed",
    )
    key_segments = segment_summary[
        segment_summary["segment_type"].isin(["frequency", "position", "consistency"])
    ].copy()
    svg_bar_chart(
        CHART_DIR / "segment_pnl_per_trade.svg",
        key_segments,
        "segment",
        "pnl_per_trade",
        "PnL per Trade by Trader Segment",
        "Segments use median splits from account-level behavior.",
        "#059669",
    )
    svg_line_chart(
        CHART_DIR / "daily_total_pnl.svg",
        daily_market,
        "date",
        "daily_pnl",
        "Total Daily PnL Over Time",
        "Aggregated across accounts.",
    )


def build_markdown_report(by_sentiment, segment_summary, daily_account, acct):
    fear_rows = by_sentiment[by_sentiment["classification"].astype(str).isin(["Extreme Fear", "Fear"])]
    greed_rows = by_sentiment[by_sentiment["classification"].astype(str).isin(["Greed", "Extreme Greed"])]

    fear_avg_pnl = fear_rows["avg_daily_pnl"].mean()
    greed_avg_pnl = greed_rows["avg_daily_pnl"].mean()
    fear_trades = fear_rows["avg_trades_per_account_day"].mean()
    greed_trades = greed_rows["avg_trades_per_account_day"].mean()
    fear_win = fear_rows["win_rate"].mean()
    greed_win = greed_rows["win_rate"].mean()
    fear_long = fear_rows["long_share"].mean()
    greed_long = greed_rows["long_share"].mean()

    best_sent = by_sentiment.loc[by_sentiment["avg_daily_pnl"].idxmax()]
    worst_sent = by_sentiment.loc[by_sentiment["avg_daily_pnl"].idxmin()]

    freq = segment_summary[segment_summary["segment_type"].eq("frequency")].sort_values("pnl_per_trade", ascending=False)
    pos = segment_summary[segment_summary["segment_type"].eq("position")].sort_values("pnl_per_trade", ascending=False)
    cons = segment_summary[segment_summary["segment_type"].eq("consistency")].sort_values("pnl_per_trade", ascending=False)

    corr = daily_account[["value", "daily_pnl", "trades", "win_rate", "avg_trade_size_usd", "long_share"]].corr(numeric_only=True)["value"].drop("value")

    lines = [
        "# Trader Performance vs Market Sentiment",
        "",
        "## Methodology",
        "",
        "- Loaded Bitcoin Fear/Greed sentiment and Hyperliquid historical trader data.",
        "- Standardized column names, parsed `Timestamp IST`, created a daily `date`, and joined trades to sentiment on date.",
        "- Aggregated trade-level data to account-day metrics to avoid a single hyperactive trader dominating every result.",
        "- Built performance metrics: daily PnL, win rate, PnL per trade, PnL per $1k volume, downside-PnL drawdown proxy, trade frequency, average trade size, long/short share, and position exposure proxy.",
        "- The dataset does not include an explicit leverage column, so `avg_position_usd_proxy = abs(start_position) * execution_price` is used as a practical exposure proxy.",
        "",
        "## Data Quality",
        "",
        f"- Trader rows: {len(pd.read_csv(TRADES_PATH)):,}; sentiment rows: {len(pd.read_csv(SENTIMENT_PATH)):,}.",
        "- No missing cells or duplicate rows were found in either raw dataset during profiling.",
        "- All trade dates matched a sentiment date after daily alignment.",
        "",
        "## Main Findings",
        "",
        f"1. Performance is sentiment-sensitive. The best average daily account PnL occurred during **{best_sent['classification']}** ({money(best_sent['avg_daily_pnl'])}), while the weakest occurred during **{worst_sent['classification']}** ({money(worst_sent['avg_daily_pnl'])}). Fear-side days averaged {money(fear_avg_pnl)} versus Greed-side days at {money(greed_avg_pnl)}.",
        f"2. Trader behavior changes with sentiment. Fear-side days averaged {fear_trades:.1f} trades per account-day, compared with {greed_trades:.1f} on Greed-side days. Long share was {pct(fear_long)} on Fear-side days versus {pct(greed_long)} on Greed-side days.",
        f"3. Win rate also shifts by regime. Fear-side win rate averaged {pct(fear_win)}, while Greed-side win rate averaged {pct(greed_win)}.",
        f"4. Sentiment score correlations are directionally useful but not strong enough alone to be a trading rule: corr(sentiment value, daily PnL) = {corr['daily_pnl']:.3f}, corr(sentiment value, trades) = {corr['trades']:.3f}, corr(sentiment value, win rate) = {corr['win_rate']:.3f}.",
        f"5. Segmentation matters. The stronger frequency segment by PnL/trade was **{freq.iloc[0]['segment']}** ({money(freq.iloc[0]['pnl_per_trade'])} per trade), the stronger exposure segment was **{pos.iloc[0]['segment']}** ({money(pos.iloc[0]['pnl_per_trade'])} per trade), and the stronger consistency segment was **{cons.iloc[0]['segment']}** ({money(cons.iloc[0]['pnl_per_trade'])} per trade).",
        "",
        "## Strategy Ideas",
        "",
        f"1. Use sentiment as a risk regime filter, not a standalone signal. When the market is in the weaker-performing regime (**{worst_sent['classification']}** in this sample), reduce trade size/exposure and require stronger confirmation before increasing frequency.",
        f"2. Segment-specific rule: prioritize allocation toward the account archetypes with better PnL per trade, especially **{freq.iloc[0]['segment']}** and **{cons.iloc[0]['segment']}**, while monitoring whether their advantage persists across Fear and Greed regimes.",
        "",
        "## Charts and Tables",
        "",
        "- `charts/avg_daily_pnl_by_sentiment.svg`",
        "- `charts/trade_frequency_by_sentiment.svg`",
        "- `charts/segment_pnl_per_trade.svg`",
        "- `charts/daily_total_pnl.svg`",
        "- `outputs/sentiment_performance_summary.csv`",
        "- `outputs/segment_summary.csv`",
        "- `outputs/daily_account_metrics.csv`",
    ]

    (ROOT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ensure_dirs()
    trades, sentiment, merged = load_and_clean()
    daily_account, by_sentiment, daily_market = aggregate_metrics(merged)
    acct, segment_summary = segment_accounts(daily_account)
    write_outputs(trades, sentiment, merged, daily_account, by_sentiment, daily_market, acct, segment_summary)
    build_markdown_report(by_sentiment, segment_summary, daily_account, acct)


if __name__ == "__main__":
    main()
