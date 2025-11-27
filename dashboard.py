import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
import warnings
import time
import os
import io

# 屏蔽警告
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

# ================= 日志系统 =================
LOG_FILE = "ai_sniper_debug.txt"
def write_log(message, new_section=False):
    timestamp = datetime.now().strftime("%H:%M:%S")
    mode = 'w' if new_section else 'a'
    with open(LOG_FILE, mode, encoding='utf-8') as f:
        if new_section: f.write(f"=== V42.0 动态猎手版日志 {datetime.now()} ===\n")
        f.write(f"[{timestamp}] {message}\n")

# ================= 页面配置 =================
st.set_page_config(page_title="AI 动态猎手 (V42)", layout="wide", page_icon="📡")
st.sidebar.header("📡 V42 动态数据源")
st.sidebar.success("数据源已切换至 Slickcharts.com。\n真实动态抓取，拒绝静态列表。")

# ================= 核心：Slickcharts 动态抓取 =================
@st.cache_data(ttl=3600)
def get_dynamic_tickers(source_name):
    """
    从 Slickcharts 动态爬取成分股
    """
    tickers = []
    url = ""
    
    if source_name == "Nasdaq 100":
        url = "https://www.slickcharts.com/nasdaq100"
    elif source_name == "S&P 500":
        url = "https://www.slickcharts.com/sp500"
    elif source_name == "Dow Jones":
        url = "https://www.slickcharts.com/dowjones"
        
    # 模拟真实浏览器行为 (这是绕过 403 的关键)
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://www.google.com/"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        # 解析 HTML
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Slickcharts 的数据在一个 table 里
        table = soup.find('table', class_='table-hover')
        
        if table:
            rows = table.find_all('tr')[1:] # 跳过表头
            for row in rows:
                cols = row.find_all('td')
                if len(cols) > 2:
                    # 第3列通常是 Symbol (代码)
                    # 有时候可能有链接，需要提取文字
                    symbol = cols[2].get_text(strip=True)
                    # 处理特殊字符 (比如 BRK.B -> BRK-B)
                    symbol = symbol.replace('.', '-')
                    tickers.append(symbol)
                    
        return tickers
        
    except Exception as e:
        # 如果还是失败，抛出错误给前端看，证明我们努力了但网不通
        st.error(f"Slickcharts 连接失败: {e}")
        return []

# ================= 数据获取 (V40核心) =================
@st.cache_data(ttl=600)
def get_data_v42(ticker, interval="1h", period="730d"):
    ticker = ticker.strip().upper()
    if ticker in ["BTC", "ETH", "ADA", "SOL", "DOGE", "XRP"]: ticker = f"{ticker}-USD"
    
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        if len(data) < 100: return None
        if isinstance(data.columns, pd.MultiIndex): data.columns = data.columns.get_level_values(0)

        # 指标
        data['RSI'] = ta.rsi(data['Close'], length=14)
        data['ATR'] = ta.atr(data['High'], data['Low'], data['Close'], length=14)
        data['ADX'] = ta.adx(data['High'], data['Low'], data['Close'])['ADX_14']
        data['SMA_20'] = ta.sma(data['Close'], length=20) 
        data['Slope'] = ta.slope(data['Close'], length=20)
        
        data['Donchian_High'] = data['High'].rolling(20).max().shift(1)
        data['Donchian_Low'] = data['Low'].rolling(20).min().shift(1)
        
        macd = ta.macd(data['Close'])
        data['MACD_Hist'] = macd.iloc[:, 1]

        data['Next_Ret'] = data['Close'].shift(-1) / data['Close'] - 1
        data['Target'] = np.where(data['Next_Ret'] > 0, 1, -1)
        
        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        data = data.iloc[20:] 
        return data
    except: return None

# ================= 训练模型 =================
def train_model_v42(data):
    train_data = data.dropna(subset=['Target'])
    if len(train_data) < 50: return None, None
    features = ['RSI', 'ADX', 'Slope', 'ATR', 'MACD_Hist']
    X = train_data[features]
    y = train_data['Target']
    model = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=5, random_state=42)
    model.fit(X, y)
    return model, features

# ================= 资金管理 =================
def calculate_sniper_position(balance, prob, regime):
    base_size = 0.5 
    conf_boost = (prob - 0.5) * 4 
    regime_boost = 0
    if "强趋势" in regime: regime_boost = 0.3 
    if "垃圾" in regime: base_size = 0.1 
    final_pct = base_size + conf_boost + regime_boost
    final_pct = max(0, min(final_pct, 0.95))
    return balance * final_pct

# ================= 快照分析 (Scanner) =================
def analyze_snapshot(ticker):
    data = get_data_v42(ticker)
    if data is None: return None
    
    model, feats = train_model_v42(data.iloc[:-1])
    if not model: return None
    
    curr = data.iloc[-1]
    probs = model.predict_proba(curr[feats].to_frame().T)[0]
    p_up = probs[1] if 1 in model.classes_ else 0
    
    close = curr['Close']
    dc_high = curr['Donchian_High']
    dc_low = curr['Donchian_Low']
    sma20 = curr['SMA_20']
    adx = curr['ADX']
    
    regime = "震荡"
    if adx > 25: regime = "🚀 强趋势"
    elif adx < 20 and close < sma20: regime = "💤 垃圾时间"
    
    signal = "观望"
    reason = "信号不足"
    sort_score = 0 
    
    if close > dc_high: 
        signal = "🔥 突破暴涨"
        reason = "突破20日新高 (强制追)"
        sort_score = 100
    elif p_up > 0.60: 
        signal = "🟢 狙击买入"
        reason = f"AI信心 {p_up:.1%} (趋势向上)"
        sort_score = 80 + (p_up * 10)
    elif close < dc_low: 
        signal = "💀 破位暴跌"
        reason = "跌破20日新低"
        sort_score = -100
    elif p_up < 0.40: 
        signal = "🔻 狙击做空"
        reason = f"AI看空 {1-p_up:.1%}"
        sort_score = -80 - ((1-p_up) * 10)
    
    return {
        "代码": ticker,
        "现价": f"${close:.2f}",
        "信号": signal,
        "AI看涨": f"{p_up:.1%}",
        "市场环境": regime,
        "核心理由": reason,
        "分数": sort_score
    }

# ================= 回测引擎 =================
def run_sniper_backtest(ticker, start_date):
    write_log(f"启动狙击回测: {ticker}", new_section=True)
    full_data = get_data_v42(ticker, interval="1d", period="max")
    if full_data is None: return None, "数据不足", []
    
    tz = full_data.index.tz
    start_ts = pd.Timestamp(start_date).tz_localize(tz)
    try:
        start_idx = full_data.index.get_loc(full_data[full_data.index >= start_ts].index[0])
    except: return None, "日期无效", []
    
    results_log = []
    balance = 10000
    balance_history = [balance]
    holding = False 
    entry_price = 0
    pos_shares = 0
    
    plot_dates, plot_close, actions, outcomes = [], [], [], []
    
    progress = st.progress(0)
    total_steps = len(full_data) - 1 - start_idx
    
    for i in range(start_idx, len(full_data) - 1):
        progress.progress(min((i - start_idx) / total_steps, 1.0))
        
        history_view = full_data.iloc[:i+1].copy()
        current_candle = history_view.iloc[-1]
        curr_date = full_data.index[i]
        
        model, feats = train_model_v42(history_view.iloc[:-1])
        probs = model.predict_proba(current_candle[feats].to_frame().T)[0]
        p_up = probs[1] if 1 in model.classes_ else 0
        
        close = current_candle['Close']
        sma20 = current_candle['SMA_20']
        adx = current_candle['ADX']
        dc_high = current_candle['Donchian_High']
        
        regime = "震荡"
        if adx > 25: regime = "🚀 强趋势"
        elif adx < 20 and close < sma20: regime = "💤 垃圾时间"
        
        action = "none"
        reason = ""
        action_code = "none"
        
        if holding:
            pnl_pct = (close - entry_price) / entry_price
            if close < sma20 and p_up < 0.5:
                action = "sell"
                reason = "跌破生命线"
                action_code = "sell"
            elif pnl_pct < -0.08:
                action = "sell"
                reason = "硬止损(-8%)"
                action_code = "sell"
            else:
                action = "hold"
                reason = "锁仓中"
        else:
            if close > dc_high:
                action = "buy"
                reason = "突破20日新高"
                action_code = "buy"
            elif regime == "💤 垃圾时间":
                action = "wait"
                reason = "避开垃圾时间"
            elif p_up > 0.55:
                action = "buy"
                reason = f"AI看涨({p_up:.0%})"
                action_code = "buy"
        
        next_day = full_data.iloc[i+1]
        next_open = next_day['Open'] 
        next_close = next_day['Close']
        
        outcome_code = "none"
        
        if action == "buy":
            invest_amt = calculate_sniper_position(balance, p_up, regime)
            if invest_amt > 0:
                pos_shares = invest_amt / next_open
                balance -= invest_amt
                entry_price = next_open
                holding = True
                write_log(f"{curr_date.date()} | 买入: ${invest_amt:.0f} | 理由: {reason}")
                
        elif action == "sell" and holding:
            cash_back = pos_shares * next_open
            step_pnl = cash_back - (pos_shares * entry_price)
            balance += cash_back
            
            if step_pnl > 0: outcome_code = "win"
            else: outcome_code = "loss"
            
            holding = False
            pos_shares = 0
            write_log(f"{curr_date.date()} | 卖出变现: ${cash_back:.0f} | 盈亏: ${step_pnl:.0f}")
            
        curr_eq = balance + (pos_shares * next_close if holding else 0)
        balance_history.append(curr_eq)
        
        results_log.append({
            "日期": curr_date.date(),
            "操作": "🟢 买入" if action=="buy" else "🔴 卖出" if action=="sell" else "🔒 持仓" if holding else "⚪ 观望",
            "价格": f"${close:.2f}",
            "理由": reason,
            "净值": round(curr_eq, 0)
        })
        
        plot_dates.append(curr_date)
        plot_close.append(close)
        actions.append(action_code)
        outcomes.append(outcome_code)
        
    progress.empty()
    chart_data = {"dates": plot_dates, "close": plot_close, "actions": actions, "outcomes": outcomes}
    return pd.DataFrame(results_log), balance_history, chart_data

# ================= 界面布局 =================
st.title("📡 AI 动态猎手 (V42)")

tab1, tab2, tab3 = st.tabs(["📡 自动扫描", "⏪ 深度回测", "🦅 实时分析"])

# === TAB 1: 动态扫描器 ===
with tab1:
    st.subheader("📡 全市场动态雷达 (Slickcharts 源)")
    
    col_src, col_num = st.columns([2, 1])
    with col_src:
        source = st.selectbox("选择市场:", ["Nasdaq 100", "S&P 500", "Dow Jones"])
    with col_num:
        limit = st.slider("扫描数量", 10, 100, 20)
        
    if st.button("🚀 启动动态扫描", type="primary"):
        with st.spinner(f"正在连接 Slickcharts 获取 {source} 最新名单..."):
            tickers = get_dynamic_tickers(source)
            
        if not tickers:
            st.error("Slickcharts 访问受限。")
        else:
            st.success(f"成功获取 {len(tickers)} 只成分股。开始前 {limit} 只扫描...")
            
            scan_list = tickers[:limit]
            res_list = []
            bar = st.progress(0)
            status = st.empty()
            
            for i, t in enumerate(scan_list):
                status.text(f"扫描中: {t} ...")
                bar.progress((i+1)/limit)
                r = analyze_snapshot(t)
                if r: res_list.append(r)
                time.sleep(0.1)
                
            bar.empty()
            status.text("扫描完成")
            
            if res_list:
                df_scan = pd.DataFrame(res_list).sort_values(by="分数", ascending=False).drop(columns=['分数'])
                def color_sig(val):
                    if "买入" in val or "暴涨" in val: return "background-color: #d4edda; color: black; font-weight: bold"
                    if "做空" in val or "暴跌" in val: return "background-color: #f8d7da; color: black"
                    return ""
                st.dataframe(df_scan.style.map(color_sig, subset=['信号']), use_container_width=True)

# === TAB 2: 回测 ===
with tab2:
    st.subheader("⏪ 策略验尸房")
    c1, c2 = st.columns(2)
    with c1: bt_t = st.text_input("回测代码", "NVDA", key="bt").upper()
    with c2: sd = st.date_input("开始日期", datetime.now().date()-timedelta(days=90))
    
    if st.button("📈 运行回测"):
        df, curve, c_data = run_sniper_backtest(bt_t, sd)
        if df is not None:
            ret = (curve[-1]-10000)/10000
            m1, m2 = st.columns(2)
            m1.metric("最终净值", f"${curve[-1]:.0f}")
            m2.metric("回报率", f"{ret:.2%}", delta_color="inverse" if ret>0 else "normal")
            
            st.line_chart(curve)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=c_data['dates'], y=c_data['close'], mode='lines', name='Price', line=dict(color='gray')))
            b_idx = [i for i, x in enumerate(c_data['actions']) if x == 'buy']
            fig.add_trace(go.Scatter(x=[c_data['dates'][i] for i in b_idx], y=[c_data['close'][i] for i in b_idx], mode='markers', marker=dict(symbol='triangle-up', size=12, color='green'), name='买入'))
            s_idx = [i for i, x in enumerate(c_data['actions']) if x == 'sell']
            fig.add_trace(go.Scatter(x=[c_data['dates'][i] for i in s_idx], y=[c_data['close'][i] for i in s_idx], mode='markers', marker=dict(symbol='triangle-down', size=12, color='red'), name='卖出'))
            l_idx = [i for i, x in enumerate(c_data['outcomes']) if x == 'loss']
            fig.add_trace(go.Scatter(x=[c_data['dates'][i] for i in l_idx], y=[c_data['close'][i] for i in l_idx], mode='markers', marker=dict(symbol='x', size=8, color='orange'), name='亏损'))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df, use_container_width=True)
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE) as f:
                    st.download_button("📥 下载日志", f.read(), "ai_sniper_debug.txt")
        else: st.error("失败")

# === TAB 3: 实时分析 ===
with tab3:
    st.subheader("🦅 单股快照")
    rt_t = st.text_input("代码", "GOOGL", key="rt").upper()
    if st.button("分析"):
        r = analyze_snapshot(rt_t)
        if r:
            c1, c2, c3 = st.columns(3)
            c1.metric("价格", r['现价'])
            c2.metric("信号", r['信号'])
            c3.metric("AI概率", r['AI看涨'])
            st.info(f"理由: {r['核心理由']}")
        else: st.error("无法获取")