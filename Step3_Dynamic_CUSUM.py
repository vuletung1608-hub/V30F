import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def apply_dynamic_cusum(df, base_h=2.0):
    """
    Bộ lọc CUSUM Động (Symmetric CUSUM Filter) với ngưỡng biến thiên theo HMM Regime.
    """
    print("-> Đang chạy Bộ lọc CUSUM Động để trích xuất sự kiện...")
    
    # Khởi tạo các mảng lưu trữ
    cusum_signals = np.zeros(len(df))
    time_since_last_cusum = np.zeros(len(df))
    
    S_plus, S_minus = 0.0, 0.0
    last_event_time = df.index[0] # Khởi tạo thời điểm bắt đầu
    
    # Cấu hình bộ nhân ngưỡng dựa trên HMM Regime
    # Regime 0 (Sideway): Chuẩn (x1.0) -> h = 2.0
    # Regime 1 (Trending): Nhạy hơn để bám trend (x0.75) -> h = 1.5
    # Regime 2 (Whipsaw): Siết chặt rào cản để lọc nhiễu (x1.5) -> h = 3.0
    regime_multiplier = {0: 1.0, 1: 0.75, 2: 1.5}
    
    # Duyệt qua từng nến (Bỏ qua nến đầu tiên)
    for i in range(1, len(df)):
        current_time = df.index[i]
        log_ret = df['log_return'].iloc[i]
        vol = df['dynamic_vol'].iloc[i]
        regime = df['hmm_regime'].iloc[i]
        
        # 1. Tính toán khoảng thời gian trôi qua (phút) kể từ sự kiện cuối
        time_diff = (current_time - last_event_time).total_seconds() / 60.0
        time_since_last_cusum[i] = time_diff
        
        # 2. Ngưỡng động (Dynamic Threshold) = base_h * Regime_Multiplier * Dynamic_Vol
        h_dynamic = base_h * regime_multiplier.get(regime, 1.0)
        threshold = h_dynamic * vol
        
        # Tránh chia cho 0 hoặc threshold quá nhỏ gây nhiễu
        if threshold < 1e-6:
            threshold = 1e-6
            
        # 3. Cập nhật giá trị tích lũy CUSUM
        S_plus = max(0.0, S_plus + log_ret)
        S_minus = min(0.0, S_minus + log_ret)
        
        # 4. Kiểm tra phá vỡ rào cản (Breakout)
        if S_plus > threshold:
            cusum_signals[i] = 1        # Tín hiệu bứt phá Tăng
            S_plus, S_minus = 0.0, 0.0  # Reset bộ đếm
            last_event_time = current_time # Cập nhật mốc thời gian sự kiện
            
        elif S_minus < -threshold:
            cusum_signals[i] = -1       # Tín hiệu bứt phá Giảm
            S_plus, S_minus = 0.0, 0.0  # Reset bộ đếm
            last_event_time = current_time # Cập nhật mốc thời gian sự kiện

    # Đưa kết quả vào DataFrame
    df['cusum_signal'] = cusum_signals
    df['time_since_last_cusum'] = time_since_last_cusum
    
    return df

def generate_event_features(df):
    """
    Sinh ra các Đặc trưng Hướng Sự kiện (Event-Driven Features)
    """
    print("-> Đang sinh các biến: Time_Since_Last_CUSUM và Side_Agreement...")
    
    # Side_Agreement: Kiểm tra sự đồng thuận giữa bứt phá CUSUM và Vị thế Sơ cấp (EMA)
    # Nếu CUSUM Signal (1/-1) trùng dấu với Primary Position (1/-1) -> Kết quả = 1 (Đồng thuận)
    # Nếu ngược dấu -> Kết quả = -1 (Bất đồng)
    # Nếu CUSUM = 0 -> Kết quả = 0 (Không có sự kiện)
    df['side_agreement'] = df['cusum_signal'] * df['primary_position']
    
    return df

if __name__ == "__main__":
    # 1. Nạp dữ liệu từ Bước 2
    input_file = "step2_features_encoded.csv"
    try:
        df = pd.read_csv(input_file, index_col='time', parse_dates=True)
        print(f"Đã nạp thành công {len(df)} nến từ Bước 2.")
    except Exception as e:
        print(f"Lỗi nạp dữ liệu: {e}. Vui lòng chạy lại Bước 2.")
        exit()

    # 2. Áp dụng CUSUM Động để trích xuất tín hiệu
    # Lấy base_h = 2.0 (chuẩn mực thông thường của Marcos Lopez de Prado)
    df = apply_dynamic_cusum(df, base_h=2.0)
    
    # 3. Bổ sung các biến hướng sự kiện (Side_Agreement & Time_Since_Last_CUSUM)
    df = generate_event_features(df)
    
    # 4. Lọc ra danh sách CHỈ CÁC SỰ KIỆN ĐƯỢC KÍCH HOẠT (Để làm mẫu cho Bước 4)
    # Trong mô hình ML, chúng ta sẽ không huấn luyện trên toàn bộ nến thời gian,
    # mà chỉ huấn luyện trên những thời điểm CUSUM bóp cò (cusum_signal != 0)
    df_events = df[df['cusum_signal'] != 0].copy()
    
    # 5. Lưu kết quả
    output_filename_full = "step3_cusum_full_data.csv"
    output_filename_events = "step3_cusum_events_only.csv"
    
    df.to_csv(output_filename_full, index=True)
    df_events.to_csv(output_filename_events, index=True)
    
    print("\n--- THỐNG KÊ SỰ KIỆN CUSUM ---")
    print(f"Tổng số nến ban đầu: {len(df)}")
    print(f"Tổng số sự kiện CUSUM bóp cò: {len(df_events)} ({len(df_events)/len(df)*100:.2f}%)")
    print("\nPhân bổ Tín hiệu CUSUM:")
    print(df_events['cusum_signal'].value_counts())
    
    print("\nPhân bổ Sự đồng thuận (Side Agreement):")
    # 1.0: Đi theo xu hướng, -1.0: Đánh ngược xu hướng (Reversion)
    print(df_events['side_agreement'].value_counts())
    
    print("\n--- MẪU DỮ LIỆU SỰ KIỆN (Top 5) ---")
    print(df_events[['close', 'dynamic_vol', 'hmm_regime', 'cusum_signal', 'time_since_last_cusum', 'side_agreement']].head())
    
    print(f"\n[Thành công] Dữ liệu Bước 3 đã sẵn sàng cho Gán nhãn Meta-Labeling!")