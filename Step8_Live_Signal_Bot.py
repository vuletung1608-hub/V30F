import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import requests
import time
from datetime import datetime, timedelta
from arch import arch_model
from vnstock import Quote # Đã đổi sang cách lấy data của Step 5
import warnings
import logging

# Tắt các thông báo phiền phức
logging.getLogger('vnstock').setLevel(logging.WARNING)
warnings.filterwarnings('ignore')
device = torch.device("cpu")

# ==========================================
# ⚙️ CẤU HÌNH BOT TELEGRAM
# ==========================================
TELEGRAM_BOT_TOKEN = "8678812016:AAHqIVDkv2sRDaE4uWz9R-1bXK5mee-i5qg"
TELEGRAM_CHAT_ID = "1511409272"

def send_telegram_message(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        requests.post(url, json=payload, timeout=5)
    except Exception as e:
        print(f"Lỗi gửi Telegram: {e}")

# ==========================================
# 🧠 CÁC LỚP MẠNG NƠ-RON 
# ==========================================
class TimeDistributedAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(TimeDistributedAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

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

# ==========================================
# 🤖 BỘ NÃO XỬ LÝ TÍN HIỆU THỰC TẾ
# ==========================================
class LiveTradingBot:
    def __init__(self):
        print("Đang nạp TẤT CẢ các mô hình AI...")
        
        self.ensemble_model = joblib.load("quant_ensemble_model.pkl")
        self.scaler = joblib.load("quant_scaler.pkl")
        self.ae_scaler = joblib.load("quant_ae_scaler.pkl")
        self.hmm_model = joblib.load("quant_hmm_model.pkl")
        
        self.seq_features = ['log_return', 'dynamic_vol', 'amihud_illiq', 'mfi_14', 'ema_9', 'ema_21']
        self.static_features = ['ae_latent_1', 'ae_latent_2', 'ae_latent_3', 'hmm_regime', 'time_since_last_cusum', 'side_agreement']
        
        self.ae_model = TimeDistributedAutoencoder(input_dim=6, latent_dim=3)
        self.ae_model.load_state_dict(torch.load("quant_autoencoder.pth", map_location=device))
        self.ae_model.eval()
        
        self.lstm_model = QuantLSTM(input_size=len(self.seq_features), hidden_size=64, num_layers=2)
        self.lstm_model.load_state_dict(torch.load("quant_lstm_model.pth", map_location=device))
        self.lstm_model.eval()
        
        self.tp_mult = 10.0
        self.sl_mult = 5.0
        self.trailing_activation_mult = 5.0 
        
        self.last_signal_time = None 
        
        send_telegram_message("🟢 <b>BOT VN30F1M LIVE ĐÃ KHỞI ĐỘNG (Quote API)</b>\nSẵn sàng quét nến 1-Phút và phân tích AI...")
        print("Đã khởi động Bot thành công!")

    def calculate_live_features(self, df_buffer):
        try:
            df = df_buffer.copy()
            
            if len(df) < 50: 
                print(f"Dữ liệu chưa đủ ({len(df)} nến). Chờ thêm...")
                return 
                
            # --- BƯỚC 1: TÍNH CÁC CHỈ BÁO CƠ BẢN ---
            df['log_return'] = np.log(df['close'] / df['close'].shift(1))
            
            # XÓA CÁC GIÁ TRỊ VÔ CỰC
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            
            df['volume'] = df['volume'].replace(0, 1) 
            df['amihud_illiq'] = (df['log_return'].abs() / df['volume']).rolling(30).mean()
            
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            money_flow = typical_price * df['volume']
            
            pos_flow = pd.Series(np.where(typical_price > typical_price.shift(1), money_flow, 0), index=df.index)
            neg_flow = pd.Series(np.where(typical_price < typical_price.shift(1), money_flow, 0), index=df.index)
            
            pos_mf = pos_flow.rolling(window=14).sum()
            neg_mf = neg_flow.rolling(window=14).sum()
            df['mfi_14'] = 100 - (100 / (1 + pos_mf / neg_mf))
            
            df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
            df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
            
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.dropna(inplace=True)
            
            if len(df) < 50: 
                print(f"Sau khi dọn dẹp, dữ liệu còn {len(df)} nến. Chờ thêm để chạy GARCH...")
                return
            
            # --- BƯỚC 2: TÍNH GARCH & AI FEATURES ---
            try:
                am = arch_model(df['log_return'] * 100, vol='Garch', p=1, q=1, dist='normal')
                res = am.fit(disp='off', show_warning=False)
                df['dynamic_vol'] = res.conditional_volatility / 100
            except ValueError as e:
                df['dynamic_vol'] = df['log_return'].rolling(window=20).std()
                df['dynamic_vol'].fillna(method='bfill', inplace=True) 
            
            ae_input = df[self.seq_features].values
            ae_scaled = self.ae_scaler.transform(ae_input)
            with torch.no_grad():
                tensor_data = torch.FloatTensor(ae_scaled).unsqueeze(1).to(device)
                latent = self.ae_model.encoder(tensor_data).squeeze(1).numpy()
            
            df['ae_latent_1'] = latent[:, 0]
            df['ae_latent_2'] = latent[:, 1]
            df['ae_latent_3'] = latent[:, 2]
            
            df['hmm_regime'] = self.hmm_model.predict(df[['ae_latent_1', 'ae_latent_2', 'ae_latent_3']])
            
            # --- BƯỚC 3: DYNAMIC CUSUM ---
            S_pos, S_neg = 0, 0
            cusum_events = []
            df['cusum_signal'] = 0
            df['time_since_last_cusum'] = 0
            df['side_agreement'] = 0
            
            last_idx = 0
            for i in range(len(df)):
                ret = df['log_return'].iloc[i]
                h = df['dynamic_vol'].iloc[i]
                
                S_pos = max(0, S_pos + ret)
                S_neg = min(0, S_neg + ret)
                
                if S_pos > h:
                    S_pos, S_neg = 0, 0
                    cusum_events.append(1)
                    df.iat[i, df.columns.get_loc('cusum_signal')] = 1
                    last_idx = i
                elif S_neg < -h:
                    S_pos, S_neg = 0, 0
                    cusum_events.append(-1)
                    df.iat[i, df.columns.get_loc('cusum_signal')] = -1
                    last_idx = i
                    
                df.iat[i, df.columns.get_loc('time_since_last_cusum')] = i - last_idx if last_idx > 0 else 0
                
                if len(cusum_events) >= 5:
                    recent_5 = cusum_events[-5:]
                    try:
                        from statistics import mode
                        df.iat[i, df.columns.get_loc('side_agreement')] = mode(recent_5)
                    except:
                        df.iat[i, df.columns.get_loc('side_agreement')] = recent_5[-1]
                elif len(cusum_events) > 0:
                    df.iat[i, df.columns.get_loc('side_agreement')] = cusum_events[-1]
            
            # --- KIỂM TRA BÓP CÒ (NẾN CUỐI CÙNG) ---
            latest_signal = df['cusum_signal'].iloc[-1]
            latest_time = df.index[-1]
            
            if latest_signal != 0:
                current_event_series = df.iloc[-1]
                recent_30_bars_df = df.iloc[-30:]
                
                if self.last_signal_time is None or latest_time > self.last_signal_time:
                    self.process_new_event(current_event_series, recent_30_bars_df)
                    self.last_signal_time = latest_time
                    
        except Exception as e:
            print(f"Lỗi nghiêm trọng khi tính toán Features: {e}")

    def process_new_event(self, current_event_series, recent_30_bars_df):
        signal_time = current_event_series.name
        volatility = current_event_series['dynamic_vol']
        direction = current_event_series['cusum_signal']
        entry_price = current_event_series['close']
        
        scaled_recent = recent_30_bars_df.copy()
        scaled_recent[self.seq_features] = self.scaler.transform(scaled_recent[self.seq_features])
        seq = scaled_recent[self.seq_features].values[-30:] 
        
        with torch.no_grad():
            seq_tensor = torch.tensor([seq], dtype=torch.float32).to(device)
            lstm_signal = self.lstm_model(seq_tensor).item()

        X_live = current_event_series[self.static_features].to_frame().T
        X_live['lstm_signal'] = lstm_signal
        X_live['garch_vol'] = volatility
        
        confidence = self.ensemble_model.predict_proba(X_live)[:, 1][0]
        
        time_in_minutes = signal_time.hour * 60 + signal_time.minute
        if time_in_minutes < 570 and confidence >= 0.55:
            print(f"[{signal_time.strftime('%H:%M:%S')}] Chặn Bẫy ATO.")
            return
             
        if not ((0.50 <= confidence <= 0.53) or (0.60 <= confidence <= 0.65)):
            print(f"[{signal_time.strftime('%H:%M:%S')}] Chặn Conf: {confidence:.2f}")
            return
            
        tp_dist = self.tp_mult * volatility * entry_price
        sl_dist = self.sl_mult * volatility * entry_price
        trail_dist = self.trailing_activation_mult * volatility * entry_price
        
        trade_side = "🟢 LONG" if direction == 1 else "🔴 SHORT"
        
        if direction == 1: 
            tp_price = entry_price + tp_dist
            sl_price = entry_price - sl_dist
            trail_activation_price = entry_price + trail_dist
        else: 
            tp_price = entry_price - tp_dist
            sl_price = entry_price + sl_dist
            trail_activation_price = entry_price - trail_dist
            
        msg = (
            f"🚨 <b>TÍN HIỆU VN30F1M LIVE</b> 🚨\n"
            f"⏱ Thời gian: {signal_time.strftime('%H:%M:%S %d/%m/%Y')}\n"
            f"🎯 Vị thế: <b>{trade_side}</b>\n"
            f"💰 Giá vào (Entry): <b>{entry_price:,.1f}</b>\n"
            "--------------------------\n"
            f"✅ Chốt lời (TP): <b>{tp_price:,.1f}</b>\n"
            f"❌ Cắt lỗ (SL): <b>{sl_price:,.1f}</b>\n"
            f"🛡 Dời SL hòa vốn khi chạm: <b>{trail_activation_price:,.1f}</b>\n"
            "--------------------------\n"
            f"🧠 Độ tự tin AI: <b>{confidence*100:.2f}%</b>"
        )
        send_telegram_message(msg)
        print(f"[{signal_time.strftime('%H:%M:%S')}] ĐÃ BẮN TÍN HIỆU: {trade_side} @ {entry_price}")

# ==========================================
# 🚀 VÒNG LẶP DỮ LIỆU THỰC TẾ 
# ==========================================
def run_live_feed(bot):
    print("Bắt đầu vòng lặp lấy dữ liệu (Cập nhật mỗi 10 giây)...")
    last_fetched_time = None
    
    # Khởi tạo y hệt Step 5
    try:
        quote = Quote(symbol='VN30F1M', source='VCI')
    except Exception as e:
        print(f"Lỗi khởi tạo Quote: {e}")
        return

    while True:
        try:
            now = datetime.now()
            
            if (now.time() >= datetime.strptime("08:44", "%H:%M").time() and 
                now.time() <= datetime.strptime("14:46", "%H:%M").time() and 
                now.weekday() < 5): 
                
                # Format string y hệt Step 5
                start_date_str = (now - timedelta(days=5)).strftime("%Y-%m-%d")
                end_date_str = now.strftime("%Y-%m-%d")
                
                df_live = quote.history(start=start_date_str, end=end_date_str, interval='1m')
                
                if df_live is not None and not df_live.empty:
                    # Chuẩn hóa Dataframe giống hệt bên Step 5
                    time_col = 'time' if 'time' in df_live.columns else 'date'
                    df_live[time_col] = pd.to_datetime(df_live[time_col])
                    df_live.set_index(time_col, inplace=True)
                    
                    df_live = df_live[~df_live.index.duplicated(keep='last')].sort_index()
                    
                    latest_time = df_live.index[-1]
                    
                    if last_fetched_time is None or latest_time > last_fetched_time:
                        print(f"[{now.strftime('%H:%M:%S')}] Cập nhật nến lúc {latest_time.strftime('%H:%M')} | Giá: {df_live['close'].iloc[-1]}")
                        last_fetched_time = latest_time
                        
                        # Chuyền Data cho AI xử lý
                        bot.calculate_live_features(df_live)
            else:
                if now.weekday() >= 5:
                    print(f"[{now.strftime('%H:%M:%S')}] Cuối tuần, thị trường đóng cửa. Chờ 1 tiếng...")
                    time.sleep(3600)
                else:
                    print(f"[{now.strftime('%H:%M:%S')}] Ngoài giờ giao dịch. Chờ...")
                    time.sleep(60)
                
        except Exception as e:
            print(f"Lỗi truy xuất/xử lý vòng lặp: {e}")
            
        time.sleep(10)

if __name__ == "__main__":
    bot = LiveTradingBot()
    run_live_feed(bot)