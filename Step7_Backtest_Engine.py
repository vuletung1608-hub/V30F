import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import warnings

warnings.filterwarnings('ignore')
device = torch.device("cpu")

# --- 1. ĐỊNH NGHĨA LSTM ---
class QuantLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super(QuantLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.sigmoid(self.fc(out[:, -1, :]))

# --- 2. ĐỘNG CƠ BACKTEST ---
def run_ultimate_backtest(df_full, df_events, ensemble_model, lstm_model, scaler, 
                          seq_features, static_features, start_date, end_date, initial_capital=1000000000):
    
    print(f"-> KHỞI CHẠY BACKTEST THỰC CHIẾN (MAX 8 HĐ - ALLOW OVERLAP - CÓ DIRECTION): {start_date} đến {end_date}")
    mask = (df_events.index >= start_date) & (df_events.index <= end_date)
    bt_events = df_events.loc[mask].copy()
    
    df_full_scaled = df_full.copy()
    df_full_scaled[seq_features] = scaler.transform(df_full[seq_features])
    
    lstm_signals = []
    lstm_model.eval()
    with torch.no_grad():
        for idx in bt_events.index:
            try:
                pos = df_full.index.get_loc(idx)
                if pos >= 30:
                    seq = df_full_scaled[seq_features].values[pos-30:pos]
                    prob = lstm_model(torch.tensor([seq], dtype=torch.float32).to(device)).item()
                    lstm_signals.append(prob)
                else: lstm_signals.append(0.5)
            except: lstm_signals.append(0.5)

    X_bt = bt_events[static_features].copy()
    X_bt['lstm_signal'] = lstm_signals
    X_bt['garch_vol'] = bt_events['dynamic_vol']
    
    bt_events['ai_confidence'] = ensemble_model.predict_proba(X_bt)[:, 1]
    
    capital = initial_capital
    peak_capital = initial_capital
    
    # THAM SỐ CHIẾN LƯỢC
    tp_mult = 10.0
    sl_mult = 5.0
    trailing_activation_mult = 5.0 
    
    contract_multiplier = 100000 
    margin_rate = 0.17 
    tax_fee_per_roundtrip = 20000 
    max_position_cap = 8 # Giới hạn tối đa 8 hợp đồng/lệnh
    
    trade_log = []
    total_tax_fees = 0
    max_dd_recorded = 0.0
    
    print("-> Đang quét nến 1-Phút để mô phỏng Trailing Stop. Hệ thống sẽ chạy xuyên suốt...")
    
    for idx, row in bt_events.iterrows():
        signal_time = idx
        confidence = row['ai_confidence']
        volatility = row['dynamic_vol']
        amihud = row['amihud_illiq']
        direction = row['cusum_signal'] 
        entry_price = row['close']
        
        # XÁC ĐỊNH CHIỀU LỆNH (LONG HAY SHORT)
        trade_side = "Long" if direction == 1 else "Short"
        
        # A. LỌC TÍN HIỆU
        time_in_minutes = signal_time.hour * 60 + signal_time.minute
        if time_in_minutes < 570 and confidence >= 0.55:
             trade_log.append([signal_time, pd.NaT, trade_side, entry_price, np.nan, np.nan, np.nan, np.nan, confidence, "None", "Rejected (ATO)", 0, capital, 0, 0])
             continue
             
        if not ((0.50 <= confidence <= 0.53) or (0.60 <= confidence <= 0.65)):
            trade_log.append([signal_time, pd.NaT, trade_side, entry_price, np.nan, np.nan, np.nan, np.nan, confidence, "None", "Rejected (Conf Clip)", 0, capital, 0, 0])
            continue
             
        # B. RISK-BASED POSITION SIZING
        max_risk_vnd = capital * 0.02 
        sl_dist = sl_mult * volatility * entry_price
        risk_per_contract = max(sl_dist * contract_multiplier, 1) 
        num_contracts_by_risk = int(max_risk_vnd // risk_per_contract)
        
        contract_value = entry_price * contract_multiplier
        margin_per_contract = contract_value * margin_rate
        max_contracts_by_margin = int((capital * 0.50) // margin_per_contract)
        
        num_contracts = min(num_contracts_by_risk, max_contracts_by_margin, max_position_cap)
        
        if num_contracts < 1:
            trade_log.append([signal_time, pd.NaT, trade_side, entry_price, np.nan, np.nan, np.nan, np.nan, confidence, "None", "Rejected (No Margin)", 0, capital, 0, 0])
            continue
            
        # C. MÔ PHỎNG ĐƯỜNG GIÁ THỰC TẾ
        tp_dist = tp_mult * volatility * entry_price
        trail_dist = trailing_activation_mult * volatility * entry_price
        
        if direction == 1: 
            tp_price = entry_price + tp_dist
            initial_sl_price = entry_price - sl_dist
            trail_activation_price = entry_price + trail_dist
        else: 
            tp_price = entry_price - tp_dist
            initial_sl_price = entry_price + sl_dist
            trail_activation_price = entry_price - trail_dist
            
        sl_price = initial_sl_price
        
        end_time = signal_time.replace(hour=14, minute=29, second=0)
        path = df_full.loc[(df_full.index > signal_time) & (df_full.index <= end_time)]
        
        hit_type = 'Time_Loss' 
        points_moved = 0
        trailing_active = False
        exit_time = None
        exit_price = None 
        
        for t, path_row in path.iterrows():
            high = path_row['high']
            low = path_row['low']
            
            if direction == 1: 
                if not trailing_active and high >= trail_activation_price:
                    sl_price = entry_price # Kéo SL về hòa vốn
                    trailing_active = True
                
                if low <= sl_price:
                    hit_type = 'Trailing_BE' if trailing_active else 'SL'
                    points_moved = sl_price - entry_price
                    exit_time = t
                    exit_price = sl_price 
                    break
                elif high >= tp_price:
                    hit_type = 'TP'
                    points_moved = tp_price - entry_price
                    exit_time = t
                    exit_price = tp_price 
                    break
                    
            else: 
                if not trailing_active and low <= trail_activation_price:
                    sl_price = entry_price # Kéo SL về hòa vốn
                    trailing_active = True
                    
                if high >= sl_price:
                    hit_type = 'Trailing_BE' if trailing_active else 'SL'
                    points_moved = entry_price - sl_price
                    exit_time = t
                    exit_price = sl_price 
                    break
                elif low <= tp_price:
                    hit_type = 'TP'
                    points_moved = entry_price - tp_price
                    exit_time = t
                    exit_price = tp_price 
                    break
                    
        # Xử lý nếu hết giờ
        if exit_time is None:
            exit_time = path.index[-1] if not path.empty else signal_time
            exit_price = path.iloc[-1]['close'] if not path.empty else entry_price 
            points_moved = (exit_price - entry_price) if direction == 1 else (entry_price - exit_price)
            hit_type = 'Time_Win' if points_moved > 0 else 'Time_Loss'
            
        # D. TÍNH PNL, TRỪ THUẾ, PHÍ
        gross_pnl = points_moved * contract_multiplier * num_contracts
        slippage_points = 0.2 + (amihud * 100) 
        slippage_cost = slippage_points * contract_multiplier * num_contracts
        tax_fee_cost = tax_fee_per_roundtrip * num_contracts
        total_tax_fees += tax_fee_cost
        
        net_pnl = gross_pnl - slippage_cost - tax_fee_cost
        capital += net_pnl
        
        # THEO DÕI DRAWDOWN
        if capital > peak_capital:
            peak_capital = capital
        current_drawdown = (peak_capital - capital) / peak_capital
        
        if current_drawdown > max_dd_recorded:
            max_dd_recorded = current_drawdown
            
        # LƯU DỮ LIỆU CÓ THÊM TRADE_SIDE
        trade_log.append([signal_time, exit_time, trade_side, entry_price, exit_price, tp_price, initial_sl_price, sl_price, confidence, hit_type, "Executed", net_pnl, capital, num_contracts, tax_fee_cost])
        
    # --- TỔNG HỢP ---
    cols = ['Time', 'Exit_Time', 'Direction', 'Entry_Price', 'Exit_Price', 'TP_Price', 'Initial_SL', 'Final_SL', 'Confidence', 'Hit_Type', 'Status', 'PnL_VND', 'Balance', 'Contracts', 'Taxes_Fees']
    df_log = pd.DataFrame(trade_log, columns=cols).set_index('Time')
    
    executed = df_log[df_log['Status'] == 'Executed']
    total_executed = len(executed)
    
    if total_executed > 0:
        winning = len(executed[executed['PnL_VND'] > 0])
        win_rate = winning / total_executed
        total_profit = executed['PnL_VND'].sum()
        roi = (capital - initial_capital) / initial_capital
    else:
        win_rate = total_profit = roi = 0
        
    print("\n" + "="*55)
    print("BÁO CÁO GIAO DỊCH (MAX 8 HĐ - BỎ KHÓA VỊ THẾ)")
    print("="*55)
    print(f"Vốn ban đầu:          {initial_capital:,.0f} VNĐ")
    print(f"Vốn cuối kỳ:          {capital:,.0f} VNĐ")
    print(f"Tổng Lợi nhuận ròng:  {total_profit:,.0f} VNĐ (ROI: {roi*100:.2f}%)")
    print(f"Max Drawdown Ghi nhận:{max_dd_recorded*100:.2f}%")
    print("-" * 55)
    print(f"Tổng số lệnh đã khớp: {total_executed}")
    print(f"Tỷ lệ thắng (Win Rate):{win_rate*100:.2f}%")
    print(f"Tổng Thuế & Phí:      {total_tax_fees:,.0f} VNĐ")
    
    if not executed.empty:
        print("\nChi tiết Long / Short:")
        print(executed['Direction'].value_counts().to_string())
        
        print("\nChi tiết Phân bổ Lệnh:")
        print(executed['Hit_Type'].value_counts().to_string())
    print("="*55)
    
    return df_log

if __name__ == "__main__":
    print("Đang nạp dữ liệu và cấu hình AI...")
    try:
        df_full = pd.read_csv("step3_cusum_full_data.csv", index_col='time', parse_dates=True)
        df_events = pd.read_csv("step4_metalabels.csv", index_col='time', parse_dates=True)
        ensemble = joblib.load("quant_ensemble_model.pkl")
        scaler = joblib.load("quant_scaler.pkl")
        
        sf = ['log_return', 'dynamic_vol', 'amihud_illiq', 'mfi_14', 'ema_9', 'ema_21']
        stat = ['ae_latent_1', 'ae_latent_2', 'ae_latent_3', 'hmm_regime', 'time_since_last_cusum', 'side_agreement']
        
        lstm = QuantLSTM(input_size=len(sf), hidden_size=64, num_layers=2)
        lstm.load_state_dict(torch.load("quant_lstm_model.pth", map_location=device))
        
    except Exception as e:
        print(f"Lỗi nạp tệp tin: {e}")
        exit()

    trade_log_df = run_ultimate_backtest(
        df_full, df_events, ensemble, lstm, scaler, sf, stat, 
        start_date="2025-01-01", end_date="2026-03-16"
    )
    
    if trade_log_df is not None:
        trade_log_df.to_csv("trade_log_local.csv")
        print("\nĐã lưu chi tiết vào 'trade_log_local.csv'.")