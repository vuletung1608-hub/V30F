import pandas as pd
import numpy as np
import talib
import warnings
from vnstock import Quote, register_user
from statsmodels.tsa.stattools import adfuller
from scipy.stats import entropy
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings('ignore')

# --- 1. THU THẬP VÀ TÁI CẤU TRÚC DỮ LIỆU ---
def get_vn30f1m_data(start_date, end_date, source='VCI'):
    print(f"-> Đang kết nối tới nguồn dữ liệu: {source.upper()}")
    quote = Quote(symbol='VN30F1M', source=source)
    df = quote.history(start=start_date, end=end_date, interval='1m')
    
    if df is None or df.empty:
        raise ValueError(f"Không lấy được dữ liệu. Kiểm tra lại source hoặc API key.")

    time_col = 'time' if 'time' in df.columns else 'date'
    df[time_col] = pd.to_datetime(df[time_col])
    df.set_index(time_col, inplace=True)
    
    # BỔ SUNG HỆ SỐ NHÂN 100,000 ĐỂ RA ĐÚNG VNĐ
    df['dollar_value'] = df['close'] * df['volume'] * 100000
    
    return df

# --- 1.1 NHẬN DIỆN TRẠNG THÁI THỊ TRƯỜNG (HMM) ---
def detect_market_regimes_hmm(df, n_states=3):
    """
    Huấn luyện Hidden Markov Model để phân loại 3 trạng thái:
    (0) Sideway, (1) Trending, (2) Whipsaw
    """
    print(f"   -> Khởi chạy HMM để nhận diện {n_states} trạng thái ẩn của thị trường...")
    
    # Tính toán features cho HMM
    log_ret = np.log(df['close'] / df['close'].shift(1)).fillna(0)
    volatility = log_ret.rolling(window=10).std().fillna(0)
    
    # Ép kiểu dữ liệu sang float64 để tránh lỗi tràn bộ nhớ (overflow) với số nhỏ
    X = np.column_stack([log_ret, volatility]).astype(np.float64)
    
    # BỔ SUNG: CHUẨN HÓA DỮ LIỆU (Giúp HMM hội tụ dễ dàng hơn)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # BỔ SUNG: Tăng số vòng lặp (n_iter) và đổi tham số khởi tạo (init_params)
    hmm_model = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=500, tol=1e-4, random_state=42)
    
    try:
        hmm_model.fit(X_scaled)
        hidden_states = hmm_model.predict(X_scaled)
        
        # Sắp xếp lại Label của trạng thái dựa trên phương sai (Volatility)
        state_variances = [np.var(log_ret[hidden_states == i]) for i in range(n_states)]
        sorted_states = np.argsort(state_variances)
        
        state_map = {sorted_states[0]: 0, sorted_states[1]: 1, sorted_states[2]: 2}
        df['hmm_regime'] = [state_map[state] for state in hidden_states]
        
    except Exception as e:
        print(f"   -> [Cảnh báo] HMM thất bại do lỗi: {e}. Hệ thống sẽ gán trạng thái mặc định (0 - Sideway).")
        df['hmm_regime'] = 0
    
    return df

# --- 1.2 ÉP KHUÔN DOLLAR BARS ĐỘNG ---
def create_dynamic_dollar_bars(df, base_dollar_threshold):
    """
    Ép khuôn Dollar Bars Động (Dynamic Threshold).
    Ngưỡng sẽ thay đổi theo xác suất trạng thái từ HMM để tránh nhiễu và bắt sóng.
    """
    print(f"-> Cấu trúc lại thành Dollar Bars Động dựa trên HMM Regime...")
    
    # Cấu hình hệ số nhân Ngưỡng dựa trên trạng thái
    # - Sideway (0): Kéo dài ngưỡng để tránh nhiễu lắt nhắt (x1.2)
    # - Trending (1): Hạ ngưỡng để lấy mẫu dày đặc hơn, bám sát xu hướng (x0.8)
    # - Whipsaw (2): Tăng mạnh ngưỡng để lọc bỏ hoàn toàn các cú giật nhiễu (x1.5)
    regime_multipliers = {
        0: 1.2,  
        1: 0.8,  
        2: 1.5   
    }

    bars, current_bar = [], []
    current_dollar = 0
    
    for idx, row in df.iterrows():
        current_dollar += row['dollar_value']
        current_bar.append(row)
        
        # Lấy multiplier theo trạng thái hiện tại
        current_regime = int(row['hmm_regime'])
        dynamic_threshold = base_dollar_threshold * regime_multipliers.get(current_regime, 1.0)
        
        if current_dollar >= dynamic_threshold:
            bar_df = pd.DataFrame(current_bar)
            bars.append({
                'time': idx,
                'open': bar_df['open'].iloc[0],
                'high': bar_df['high'].max(),
                'low': bar_df['low'].min(),
                'close': bar_df['close'].iloc[-1],
                'volume': bar_df['volume'].sum(),
                'dollar_value': current_dollar,
                'hmm_regime': current_regime # Lưu lại regime chủ đạo tại thời điểm đóng nến
            })
            current_dollar = 0
            current_bar = []
            
    return pd.DataFrame(bars).set_index('time')

# --- 2. VI PHÂN BẬC PHÂN SỐ (Chốt d=0.4 theo Pipeline) ---
def get_frac_weights(d, size, threshold=1e-4):
    w = [1.]
    for k in range(1, size):
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < threshold: break
        w.append(w_)
    return np.array(w[::-1])

def fractional_diff(series, d, threshold=1e-4):
    w = get_frac_weights(d, len(series), threshold)
    width = len(w) - 1
    diff_series = pd.Series(index=series.index, dtype=float)
    
    for i in range(width, len(series)):
        diff_series.iloc[i] = np.dot(w, series.iloc[i-width:i+1])
    return diff_series

# --- 3. PIPELINE THỰC THI CHÍNH ---
def run_pipeline_step_1(start_date, end_date, source='VCI', base_threshold=200000000000, api_key=None):
    if api_key: register_user(api_key=api_key)
    else: register_user()

    print(f"Bước 1: Tải dữ liệu 1-min thô...")
    raw_df = get_vn30f1m_data(start_date, end_date, source=source)
    
    print(f"Bước 2: Nhận diện Trạng thái ẩn bằng HMM...")
    raw_df = detect_market_regimes_hmm(raw_df)
    
    print(f"Bước 3: Ép khuôn Dollar Bars Động...")
    dollar_bars = create_dynamic_dollar_bars(raw_df, base_threshold)
    
    print(f"Bước 4: Trích xuất đặc trưng cốt lõi (EMA, Frac Diff, Volatility)...")
    # Theo chuẩn Step 2 Pipeline: EMA 9, 21 và d=0.4
    dollar_bars['ema_9'] = talib.EMA(dollar_bars['close'].values, timeperiod=9)
    dollar_bars['ema_21'] = talib.EMA(dollar_bars['close'].values, timeperiod=21)
    
    print(f" -> Áp dụng Vi phân bậc phân số (d=0.4)...")
    dollar_bars['frac_diff_close'] = fractional_diff(dollar_bars['close'], d=0.4)
    
    print(f" -> Tính toán Dynamic Volatility (ewm span=100)...")
    dollar_bars['log_return'] = np.log(dollar_bars['close'] / dollar_bars['close'].shift(1))
    dollar_bars['dynamic_vol'] = dollar_bars['log_return'].ewm(span=100).std()
    
    dollar_bars.dropna(inplace=True)
    print("Hoàn thành Tiền xử lý Bước 1 & Khởi tạo Đặc trưng!")
    
    return dollar_bars

if __name__ == "__main__":
    final_data = run_pipeline_step_1(
        start_date="2023-01-01", 
        end_date="2026-03-01", 
        source='VCI', 
        base_threshold=200000000000, 
        api_key="vnstock_48a8bef26d65f2b4e34f8a07755ec203"
    )
    
    if not final_data.empty:
        print("\n--- KẾT QUẢ ĐẦU RA ---")
        print(final_data[['close', 'hmm_regime', 'frac_diff_close', 'dynamic_vol']].head(10))
        
        # --- BỔ SUNG: XUẤT DỮ LIỆU ĐỂ LÀM ĐẦU VÀO CHO BƯỚC 2 ---
        output_filename = "step1_processed_data.csv"
        
        # Lưu ra file CSV (Lưu ý: index=True để giữ lại cột thời gian 'time')
        final_data.to_csv(output_filename, index=True)
        
        print(f"\n[Thành công] Dữ liệu đã được lưu trữ an toàn tại: {output_filename}")
        print("-> Sẵn sàng để nạp (ingest) vào mô hình Autoencoder và LSTM ở Bước 2!")