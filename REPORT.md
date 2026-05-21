# Trader Performance vs Market Sentiment

## Methodology

- Loaded Bitcoin Fear/Greed sentiment and Hyperliquid historical trader data.
- Standardized column names, parsed `Timestamp IST`, created a daily `date`, and joined trades to sentiment on date.
- Aggregated trade-level data to account-day metrics to avoid a single hyperactive trader dominating every result.
- Built performance metrics: daily PnL, win rate, PnL per trade, PnL per $1k volume, downside-PnL drawdown proxy, trade frequency, average trade size, long/short share, and position exposure proxy.
- The dataset does not include an explicit leverage column, so `avg_position_usd_proxy = abs(start_position) * execution_price` is used as a practical exposure proxy.

## Data Quality

- Trader rows: 211,224; sentiment rows: 2,644.
- No missing cells or duplicate rows were found in either raw dataset during profiling.
- All trade dates matched a sentiment date after daily alignment.

## Main Findings

1. Performance is sentiment-sensitive. The best average daily account PnL occurred during **Fear** ($5,328.82), while the weakest occurred during **Greed** ($3,318.10). Fear-side days averaged $4,974.13 versus Greed-side days at $4,240.01.
2. Trader behavior changes with sentiment. Fear-side days averaged 116.0 trades per account-day, compared with 76.8 on Greed-side days. Long share was 8.0% on Fear-side days versus 12.1% on Greed-side days.
3. Win rate also shifts by regime. Fear-side win rate averaged 34.7%, while Greed-side win rate averaged 36.5%.
4. Sentiment score correlations are directionally useful but not strong enough alone to be a trading rule: corr(sentiment value, daily PnL) = 0.000, corr(sentiment value, trades) = -0.065, corr(sentiment value, win rate) = 0.027.
5. Segmentation matters. The stronger frequency segment by PnL/trade was **Infrequent traders** ($127.60 per trade), the stronger exposure segment was **High position exposure** ($107.23 per trade), and the stronger consistency segment was **Consistent winners** ($100.96 per trade).

## Strategy Ideas

1. Use sentiment as a risk regime filter, not a standalone signal. When the market is in the weaker-performing regime (**Greed** in this sample), reduce trade size/exposure and require stronger confirmation before increasing frequency.
2. Segment-specific rule: prioritize allocation toward the account archetypes with better PnL per trade, especially **Infrequent traders** and **Consistent winners**, while monitoring whether their advantage persists across Fear and Greed regimes.

## Charts and Tables

- `charts/avg_daily_pnl_by_sentiment.svg`
- `charts/trade_frequency_by_sentiment.svg`
- `charts/segment_pnl_per_trade.svg`
- `charts/daily_total_pnl.svg`
- `outputs/sentiment_performance_summary.csv`
- `outputs/segment_summary.csv`
- `outputs/daily_account_metrics.csv`