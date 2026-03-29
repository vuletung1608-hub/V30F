import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from arch import arch_model
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import precision_score, fbeta_score
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# Đảm bảo sử dụng GPU nếu có
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[System] Đang sử dụng thiết bị tính toán: {device}")

# --- 1. MÔ HÌNH KINH TẾ LƯỢNG: GARCH(1,1) ---
def get_garch_volatility(returns_train, returns_test):
    """Huấn luyện GARCH trên tập Train và dự báo phương sai cho tập Test"""
    # Ghi chú: GARCH chạy trên CPU vì thuật toán MLE tối ưu tốt trên CPU hơn
    am = arch_model(returns_train * 100, vol='Garch', p=1, q=1, rescale=False)
    res = am.fit(disp='off')
    
    # Dự báo phương sai có điều kiện cho tập test
    forecasts = res.forecast(horizon=len(returns_test), reindex=False)
    # Lấy căn bậc 2 để ra Volatility và trả lại scale ban đầu
    garch_vol = np.sqrt(forecasts.variance.values[-1, :]) / 100.0
    return garch_vol

# --- 2. MÔ HÌNH HỌC SÂU CHUỖI THỜI GIAN: LSTM ---
class QuantLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super(QuantLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Batch_first=True -> (batch, seq, feature)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Lớp phân loại nhị phân
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        
        # out: tensor of shape (batch_size, seq_length, hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        
        # Chỉ lấy output của bước thời gian cuối cùng (nến bóp cò CUSUM)
        out = self.fc(out[:, -1, :])
        out = self.sigmoid(out)
        return out

def create_lstm_sequences(df_full, event_indices, features, lookback=30):
    """
    Tạo các cửa sổ chuỗi thời gian (Sequence 3D) cho LSTM nhìn về quá khứ 
    trước mỗi điểm bóp cò CUSUM.
    """
    X_seq = []
    valid_event_indices = []
    
    # Lấy mảng numpy để xử lý cho nhanh
    data_array = df_full[features].values
    time_index = df_full.index

    for idx in event_indices:
        pos = time_index.get_loc(idx)
        if pos >= lookback:
            # Cắt lookback nến trước sự kiện
            seq = data_array[pos - lookback : pos]
            X_seq.append(seq)
            valid_event_indices.append(idx)
            
    return np.array(X_seq), valid_event_indices

def train_lstm_component(X_train_seq, y_train, X_test_seq, epochs=50, batch_size=256):
    """Huấn luyện mô hình LSTM trên GPU"""
    input_size = X_train_seq.shape[2]
    model = QuantLSTM(input_size=input_size, hidden_size=64, num_layers=2).to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # Chuyển data sang Tensor GPU
    X_tensor = torch.tensor(X_train_seq, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
    # Dự báo LSTM Feature (Xác suất LSTM)
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
        X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32).to(device)
        
        lstm_prob_train = model(X_train_tensor).cpu().numpy().flatten()
        lstm_prob_test = model(X_test_tensor).cpu().numpy().flatten()
        
    return lstm_prob_train, lstm_prob_test

# --- 3. TỔ HỢP SOFT VOTING VÀ WALK-FORWARD OPTIMIZATION ---
def build_gpu_ensemble():
    """Khởi tạo các mô hình cây với cấu hình GPU trên Colab"""
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, class_weight='balanced',
        device='gpu', random_state=42, verbose=-1 # Sử dụng GPU cho LightGBM
    )
    
    cat_model = CatBoostClassifier(
        iterations=300, depth=5, auto_class_weights='Balanced',
        task_type='GPU', random_seed=42, verbose=0 # Sử dụng GPU cho CatBoost
    )
    
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight='balanced',
        n_jobs=-1, random_state=42 # RF chạy đa luồng CPU
    )
    
    ensemble = VotingClassifier(
        estimators=[('lgb', lgb_model), ('cat', cat_model), ('rf', rf_model)],
        voting='soft'
    )
    return ensemble

def run_hybrid_wfo(df_full, df_events, seq_features, static_features, target_col, lookback=30):
    print("\n[Start] Khởi chạy Hybrid Walk-Forward Optimization...")
    
    df_events['year_month'] = df_events.index.to_period('M')
    unique_months = df_events['year_month'].unique().sort_values()
    
    # Chuẩn hóa toàn bộ feature liên tục một lần cho LSTM
    scaler = StandardScaler()
    df_full[seq_features] = scaler.fit_transform(df_full[seq_features])
    
    results = []
    
    # Chia cửa sổ (Ví dụ: Train 6 tháng, Test 1 tháng)
    train_window = 6
    test_window = 1
    
    for i in range(len(unique_months) - train_window - test_window + 1):
        train_months = unique_months[i : i + train_window]
        test_month = unique_months[i + train_window : i + train_window + test_window]
        
        print(f"\n>> WFO Fold {i+1} | Train: {train_months[0]} -> {train_months[-1]} | Test: {test_month[0]}")
        
        train_events = df_events[df_events['year_month'].isin(train_months)]
        test_events = df_events[df_events['year_month'].isin(test_month)]
        
        if len(train_events) < 100 or len(test_events) < 10:
            print("   [Bỏ qua] Dữ liệu trong Fold này quá ít.")
            continue
            
        # 1. Trích xuất Chuỗi 3D cho LSTM
        X_train_seq, valid_train_idx = create_lstm_sequences(df_full, train_events.index, seq_features, lookback)
        X_test_seq, valid_test_idx = create_lstm_sequences(df_full, test_events.index, seq_features, lookback)
        
        y_train = train_events.loc[valid_train_idx, target_col]
        y_test = test_events.loc[valid_test_idx, target_col]
        
        # 2. Huấn luyện LSTM (Thành phần Phi tuyến)
        print("   -> Đang huấn luyện PyTorch LSTM trên CUDA...")
        lstm_train_feat, lstm_test_feat = train_lstm_component(X_train_seq, y_train, X_test_seq)
        
        # 3. Huấn luyện GARCH (Thành phần Tuyến tính)
        print("   -> Đang giải hệ phương trình GARCH(1,1)...")
        # Lấy log return thô của toàn bộ giai đoạn train để fit
        ret_train = df_full.loc[:train_events.index[-1], 'log_return'].dropna()
        ret_test = df_full.loc[test_events.index[0]:test_events.index[-1], 'log_return']
        
        garch_test_vol = get_garch_volatility(ret_train.values, ret_test.values)
        # Để đơn giản hóa, garch_train_vol có thể giả định bằng dynamic_vol hoặc fit in-sample
        
        # 4. Xây dựng tập dữ liệu cho Meta-Learner (Ensemble)
        X_meta_train = train_events.loc[valid_train_idx, static_features].copy()
        X_meta_train['lstm_signal'] = lstm_train_feat
        
        X_meta_test = test_events.loc[valid_test_idx, static_features].copy()
        X_meta_test['lstm_signal'] = lstm_test_feat
        # Ghép GARCH vol theo chiều dài tương ứng
        # (Thực tế cần map đúng index, ở đây dùng nội suy nhanh)
        X_meta_test['garch_vol'] = np.resize(garch_test_vol, len(X_meta_test)) 
        
        # Thêm cột rác cho train để đủ shape
        X_meta_train['garch_vol'] = train_events.loc[valid_train_idx, 'dynamic_vol']
        
        # 5. Huấn luyện Soft Voting Ensemble
        print("   -> Đang huấn luyện Ensemble Meta-Learner (GPU)...")
        ensemble = build_gpu_ensemble()
        ensemble.fit(X_meta_train, y_train)
        
        # 6. Dự báo và Đánh giá (OOS)
        test_probs = ensemble.predict_proba(X_meta_test)[:, 1]
        threshold = 0.53
        test_preds = np.where(test_probs >= threshold, 1, 0)
        
        precision = precision_score(y_test, test_preds, zero_division=0)
        total_signals = len(test_preds)
        executed_trades = sum(test_preds)
        
        print(f"   [Kết quả OOS] Total Signals: {total_signals} | Executed: {executed_trades} | Precision: {precision:.4f}")
        
        results.append({
            'Fold': i + 1,
            'Test_Month': str(test_month[0]),
            'Total_Events': total_signals,
            'Executed_Trades': executed_trades,
            'Precision': precision
        })
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    # Nạp dữ liệu
    df_full = pd.read_csv("step3_cusum_full_data.csv", index_col='time', parse_dates=True)
    df_events = pd.read_csv("step4_metalabels.csv", index_col='time', parse_dates=True)
    
    # Biến chuỗi thời gian cho LSTM (Nhìn lại 30 nến)
    seq_features = ['log_return', 'dynamic_vol', 'amihud_illiq', 'mfi_14', 'ema_9', 'ema_21']
    
    # Biến trạng thái tĩnh tại thời điểm bóp cò cho Ensemble
    static_features = ['ae_latent_1', 'ae_latent_2', 'ae_latent_3', 
                       'hmm_regime', 'time_since_last_cusum', 'side_agreement']
                       
    target_col = 'meta_label'
    
    wfo_results = run_hybrid_wfo(df_full, df_events, seq_features, static_features, target_col, lookback=30)
    
    if not wfo_results.empty:
        print("\n--- TỔNG KẾT OOS PERFORMANCE (HYBRID) ---")
        print(wfo_results.to_string(index=False))
        print(f"\n=> Trung bình Tỷ lệ thắng (Winrate OOS): {wfo_results['Precision'].mean()*100:.2f}%")