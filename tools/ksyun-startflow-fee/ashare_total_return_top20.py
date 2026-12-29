import time
import akshare as ak
import pandas as pd
from tqdm import tqdm

# 1. 获取当前A股所有上市公司列表
spot_df = ak.stock_zh_a_spot_em()
stock_list = spot_df[['代码', '名称']].drop_duplicates()

# 设定初始本金
INITIAL_CAPITAL = 10000.0
results = []

# 2. 遍历获取 2023-01-01 至今的后复权日线数据（已包含分红送转的加权收益）
for _, row in tqdm(stock_list.iterrows(), total=len(stock_list), desc="拉取A股数据"):
    code = row['代码']
    name = row['名称']
    try:
        # adjust="hfq" 为后复权，准确反映分红与股价的累计总收益
        df = ak.stock_zh_a_hist(
            symbol=code,
            period="daily",
            start_date="20230101",
            end_date="20261218",
            adjust="hfq"
        )
        if df.empty or len(df) < 10:
            continue

        df['日期'] = pd.to_datetime(df['日期'])
        df = df.sort_values('日期').reset_index(drop=True)
        df['年份'] = df['日期'].dt.year

        # 过滤掉 2023 年初之后才上市的新股（确保完整覆盖 2023-01-01 至今）
        if df.loc[0, '日期'] > pd.to_datetime("2023-01-15"):
            continue

        p_start_all = df.loc[0, '收盘']
        p_end_all = df.loc[len(df) - 1, '收盘']
        
        # 计算累计总收益率与期末金额
        total_return = (p_end_all - p_start_all) / p_start_all
        total_profit = INITIAL_CAPITAL * total_return
        final_value = INITIAL_CAPITAL + total_profit

        # 计算各年度收益率（以每年首个交易日收盘为基准，或以上年末收盘为基准）
        yearly_profits = {}
        prev_close = p_start_all
        for yr in [2023, 2024, 2025, 2026]:
            yr_df = df[df['年份'] == yr]
            if not yr_df.empty:
                yr_end_close = yr_df.iloc[-1]['收盘']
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
            '期初后复权价': p_start_all,
            '最新后复权价': p_end_all,
            '累计收益率(%)': round(total_return * 100, 2),
            '累计净收益(元)': round(total_profit, 2),
            '期末总资产(元)': round(final_value, 2),
        }
        record.update(yearly_profits)
        results.append(record)

        # 适当休眠防止接口限流
        time.sleep(0.05)

    except Exception as e:
        continue

# 3. 汇总并筛选累计收益最高的前 20 家企业
res_df = pd.DataFrame(results)
top20_df = res_df.sort_values(by='累计净收益(元)', ascending=False).head(20).reset_index(drop=True)
top20_df.index += 1

print("=== 2023年初至今A股总收益（含分红）TOP 20 ===")
print(top20_df[['代码', '名称', '2023年收益(元)', '2024年收益(元)', '2025年收益(元)', '2026年收益(元)', '累计净收益(元)', '期末总资产(元)']])

# 导出完整明细与前20榜单至 CSV
res_df.to_csv("a_share_all_returns_2023_2026.csv", index=False, encoding="utf-8-sig")
top20_df.to_csv("a_share_top20_returns_2023_2026.csv", index_label="排名", encoding="utf-8-sig")

