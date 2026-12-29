import baostock as bs
import pandas as pd
from tqdm import tqdm

# 1. Login to BaoStock
lg = bs.login()
if lg.error_code != '0':
    raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")

# 2. Fetch all A-share stock codes from a recent trading day
rs_stocks = bs.query_all_stock(day="2026-12-18")
stock_df = pd.DataFrame(rs_stocks.data, columns=rs_stocks.fields)

# Fallback to previous trading day if today's list isn't settled yet
if stock_df.empty:
    rs_stocks = bs.query_all_stock(day="2026-12-17")
    stock_df = pd.DataFrame(rs_stocks.data, columns=rs_stocks.fields)

# Filter for mainland A-shares (sh.60xxxx, sh.68xxxx, sz.00xxxx, sz.30xxxx)
stock_df = stock_df[
    stock_df['code'].str.startswith(('sh.60', 'sh.68', 'sz.00', 'sz.30'))
].drop_duplicates(subset=['code'])

INITIAL_CAPITAL = 10000.0
results = []

# 3. Loop through each stock and pull backward-adjusted daily closes (adjustflag="1")
for _, row in tqdm(stock_df.iterrows(), total=len(stock_df), desc="Fetching A-share data"):
    code = row['code']
    name = row['code_name']

    rs = bs.query_history_k_data_plus(
        code,
        "date,close,tradestatus",
        start_date="2023-01-01",
        end_date="2026-12-18",
        frequency="d",
        adjustflag="1"
    )
    if rs.error_code != '0' or not rs.data:
        continue

    df = pd.DataFrame(rs.data, columns=rs.fields)
    if len(df) < 10:
        continue

    df = df[df['tradestatus'] == '1'].copy()
    if df.empty:
        continue

    df['date'] = pd.to_datetime(df['date'])
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['close']).sort_values('date').reset_index(drop=True)
    df['year'] = df['date'].dt.year

    # Exclude IPOs listed after Jan 15, 2023
    if df.loc[0, 'date'] > pd.to_datetime("2023-01-15"):
        continue

    p_start_all = df.loc[0, 'close']
    p_end_all = df.loc[len(df) - 1, 'close']
    if p_start_all <= 0:
        continue

    total_return = (p_end_all - p_start_all) / p_start_all
    total_profit = INITIAL_CAPITAL * total_return
    final_value = INITIAL_CAPITAL + total_profit

    yearly_profits = {}
    prev_close = p_start_all
    for yr in range(2023, 2027):
        yr_df = df[df['year'] == yr]
        if not yr_df.empty:
            yr_end_close = yr_df.iloc[-1]['close']
            yr_ret = (yr_end_close - prev_close) / prev_close
            yearly_profits[f'{yr}年收益(元)'] = round(INITIAL_CAPITAL * yr_ret, 2)
            yearly_profits[f'{yr}年收益率(%)'] = round(yr_ret * 100, 2)
            prev_close = yr_end_close
        else:
            yearly_profits[f'{yr}年收益(元)'] = None
            yearly_profits[f'{yr}年收益率(%)'] = None

    record = {
        '代码': code,
        '名称': name,
        '期初后复权价': round(p_start_all, 4),
        '最新后复权价': round(p_end_all, 4),
        '累计收益率(%)': round(total_return * 100, 2),
        '累计净收益(元)': round(total_profit, 2),
        '期末总资产(元)': round(final_value, 2),
    }
    record.update(yearly_profits)
    results.append(record)

bs.logout()

# 4. Sort and export Top 20
res_df = pd.DataFrame(results)
top20_df = res_df.sort_values(by='累计净收益(元)', ascending=False).head(20).reset_index(drop=True)
top20_df.index += 1

print("\n=== 2023年初至今A股总收益（含分红）TOP 20 ===")
print(top20_df[['代码', '名称', '2023年收益(元)', '2024年收益(元)', '2025年收益(元)', '2026年收益(元)', '累计净收益(元)', '期末总资产(元)']])

res_df.to_csv("a_share_all_returns_2023_2026.csv", index=False, encoding="utf-8-sig")
top20_df.to_csv("a_share_top20_returns_2023_2026.csv", index_label="排名", encoding="utf-8-sig")

