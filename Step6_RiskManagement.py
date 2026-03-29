import pandas as pd
import numpy as np
import requests
from sklearn.metrics import fbeta_score
import warnings

warnings.filterwarnings('ignore')

class HedgeFundRiskManager:
    def __init__(self, initial_capital=1000000000, max_drawdown_limit=0.15, tp_mult=10.0, sl_mult=4.0):
        """
        Khởi tạo Bộ Quản trị Rủi ro chuẩn Hedge Fund
        - initial_capital: Vốn ban đầu (VD: 1 Tỷ VNĐ)
        - max_drawdown_limit: Giới hạn sụt giảm vốn tối đa (15%) 
        - tp_mult, sl_mult: Tỷ lệ R/R (Mặc định 10.0 / 4.0) 
        """
        self.capital = initial_capital
        self.peak_capital = initial_capital
        self.max_drawdown_limit = max_drawdown_limit
        self.tp_mult = tp_mult
        self.sl_mult = sl_mult
        self.is_halted = False  # Trạng thái Circuit Breaker 
        
        # Biến lưu trữ ngưỡng bóp cò hiện tại
        self.current_optimal_threshold = 0.50

    # --- A. CẬP NHẬT NGƯỠNG XÁC SUẤT ĐỘNG (DYNAMIC THRESHOLDING) ---
    def optimize_dynamic_threshold(self, y_val, val_probs, current_hmm_regime):
        """
        Bước 6A: Tìm ngưỡng bóp cò tối ưu trên tập Validation.
        Tối đa hóa Expected Value (EV) dựa trên tỷ lệ R/R thực tế.
        """
        best_threshold = 0.50
        best_ev = -np.inf
        
        # Quét các ngưỡng từ 0.50 đến 0.70 
        thresholds = np.arange(0.50, 0.71, 0.01)
        
        for thresh in thresholds:
            preds = np.where(val_probs >= thresh, 1, 0)
            
            # Nếu không có lệnh nào được duyệt, bỏ qua
            if sum(preds) == 0:
                continue
                
            # Tính Winrate trên tập Validation
            win_rate = np.mean(y_val[preds == 1])
            loss_rate = 1.0 - win_rate
            
            # Hàm Lợi ích Tài chính (Expected Value) = (Win% * TP) - (Loss% * SL) 
            expected_value = (win_rate * self.tp_mult) - (loss_rate * self.sl_mult)
            
            if expected_value > best_ev:
                best_ev = expected_value
                best_threshold = thresh
                
        # Cơ chế phòng thủ: Nâng ngưỡng tự động nếu thị trường vào pha Whipsaw (Regime 2) 
        if current_hmm_regime == 2:
            print(f"   [Cảnh báo] HMM phát hiện Whipsaw! Chủ động nâng ngưỡng thêm +0.05 ")
            best_threshold += 0.05
            
        self.current_optimal_threshold = min(best_threshold, 0.85) # Không vượt quá 85%
        return self.current_optimal_threshold

    # --- B. LỌC VÙNG MÙ & BẪY ATO ---
    def filter_ato_trap(self, signal_time, prob):
        """
        Bước 6B: Lùi giờ giao dịch và chặn các tín hiệu tự tin thái quá đầu phiên.
        """
        # Trích xuất giờ và phút
        hour = signal_time.hour
        minute = signal_time.minute
        time_in_minutes = hour * 60 + minute
        
        # Giờ mở cửa: 09:00 (540 phút), 09:30 (570 phút)
        if time_in_minutes < 570: # Trước 09:30 
            if prob >= 0.55:
                # Từ chối lệnh tự tin thái quá ở đầu phiên để né bẫy Gap 
                return False, "Bị chặn bởi Bẫy ATO (Xác suất quá cao đầu phiên)"
            else:
                # Lùi thời gian bắt đầu (tùy chọn khắt khe hơn: cấm đánh trước 09:15) 
                if time_in_minutes < 555: 
                    return False, "Bị chặn bởi Vùng Mù (Giao dịch trước 09:15)"
                    
        return True, "Tín hiệu hợp lệ"

    # --- C. TRƯỢT GIÁ ĐỘNG & CHẶN LỖ (CIRCUIT BREAKER) ---
    def process_trade_result(self, trade_pnl_pct, amihud_illiq_proxy):
        """
        Bước 6C: Cập nhật vốn, tính trượt giá động và kiểm tra Drawdown[cite: 140, 141].
        - trade_pnl_pct: % Lời/Lỗ của lệnh (VD: +0.02 hoặc -0.01)
        - amihud_illiq_proxy: Biến đại diện cho Spread để tính trượt giá 
        """
        if self.is_halted:
            return "HỆ THỐNG ĐÃ BỊ ĐÓNG BĂNG DO MAX DRAWDOWN! "
            
        # Phạt trượt giá Động (Dynamic Slippage) 
        # Thanh khoản càng mỏng (Amihud cao), trượt giá càng nặng
        slippage_penalty = amihud_illiq_proxy * 1000  # Hệ số mô phỏng
        net_pnl_pct = trade_pnl_pct - slippage_penalty
        
        # Cập nhật vốn
        self.capital *= (1 + net_pnl_pct)
        
        # Cập nhật Peak Capital
        if self.capital > self.peak_capital:
            self.peak_capital = self.capital
            
        # Tính toán Drawdown hiện tại
        current_drawdown = (self.peak_capital - self.capital) / self.peak_capital
        
        # Kiểm tra Circuit Breaker 
        if current_drawdown >= self.max_drawdown_limit:
            self.is_halted = True
            msg = f"⛔ KÍCH HOẠT CIRCUIT BREAKER! Drawdown chạm mức {current_drawdown*100:.2f}%. Dừng toàn bộ giao dịch."
            return msg
            
        return f"Vốn hiện tại: {self.capital:,.0f} VNĐ | Drawdown: {current_drawdown*100:.2f}%"

    # --- D. BÁO CÁO TỰ ĐỘNG QUA TELEGRAM ---
    def send_telegram_alert(self, bot_token, chat_id, message):
        """
        Bước 6D: Bắn tín hiệu qua API Telegram.
        """
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "Markdown"
        }
        try:
            response = requests.post(url, json=payload)
            if response.status_code == 200:
                print("   -> Đã gửi cảnh báo Telegram thành công. ")
            else:
                print(f"   -> Lỗi gửi Telegram: {response.text}")
        except Exception as e:
            print(f"   -> Lỗi kết nối Telegram API: {e}")

# ==========================================
# VÍ DỤ MÔ PHỎNG VẬN HÀNH THỰC CHIẾN
# ==========================================
if __name__ == "__main__":
    print("KHỞI ĐỘNG HỆ THỐNG QUẢN TRỊ RỦI RO HEDGE FUND...")
    
    # Khởi tạo quỹ với 1 Tỷ VNĐ
    fund_manager = HedgeFundRiskManager(initial_capital=1000000000, max_drawdown_limit=0.15)
    
    # Giả lập 1: Tối ưu Ngưỡng bóp cò đầu tháng
    # Giả sử chúng ta có kết quả dự báo trên tập Validation
    y_val_mock = np.array([1, 0, 1, 0, 0, 1, 1, 0, 0, 1])
    val_probs_mock = np.array([0.65, 0.45, 0.72, 0.51, 0.30, 0.58, 0.80, 0.55, 0.40, 0.62])
    hmm_regime_mock = 2  # Đang ở pha Whipsaw 
    
    optimal_thresh = fund_manager.optimize_dynamic_threshold(y_val_mock, val_probs_mock, hmm_regime_mock)
    print(f"\n[Validation] Ngưỡng bóp cò tối ưu tháng này được cài đặt ở mức: {optimal_thresh:.2f} ")
    
    # Giả lập 2: Có tín hiệu CUSUM bóp cò lúc 09:20 sáng
    signal_time_mock = pd.to_datetime("2025-08-15 09:20:00")
    ai_prob_mock = 0.58
    
    is_valid, reason = fund_manager.filter_ato_trap(signal_time_mock, ai_prob_mock)
    print(f"\n[Live Signal] Tín hiệu lúc {signal_time_mock.time()} với xác suất {ai_prob_mock:.2f}")
    print(f"-> Trạng thái kiểm duyệt: {reason} ")
    
    # Giả lập 3: Một lệnh lỗ nặng và kích hoạt trượt giá
    print("\n[Trade Execution] Khớp lệnh thất bại, chạm Stoploss!")
    trade_result_pct = -0.04 # Thua 4% (Ví dụ)
    amihud_proxy = 0.0001 # Trượt giá cao do mất thanh khoản 
    
    account_status = fund_manager.process_trade_result(trade_result_pct, amihud_proxy)
    print(account_status)
    
    # Bắn Telegram (Chỉ chạy được nếu bạn điền Token thật)
    # fund_manager.send_telegram_alert("YOUR_BOT_TOKEN", "YOUR_CHAT_ID", "🚨 *LỆNH STOPLOSS* 🚨\nVN30F1M chạm rào cản dưới.")