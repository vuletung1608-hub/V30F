import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def apply_triple_barrier_method(df_full, events, tp_mult=10.0, sl_mult=4.0):
    """
    Kỹ thuật Triple-Barrier Meta-Labeling
    - df_full: Toàn bộ dữ liệu nến để tracking đường đi của giá (Path).
    - events: Danh sách các nến có tín hiệu CUSUM bóp cò.
    """
    print("-> Bắt đầu phóng 3 Rào cản (Triple-Barrier) cho từng sự kiện...")
    
    labels = []
    hit_types = [] # Ghi log lại xem lệnh chạm rào cản nào (TP, SL, hay Hết giờ)
    
    # Lấy index (thời gian) của toàn bộ tập dữ liệu để hỗ trợ dò tìm
    all_times = df_full.index
    
    for idx in events.index:
        event_time = idx
        p0 = df_full.at[idx, 'close']
        vol = df_full.at[idx, 'dynamic_vol']
        direction = df_full.at[idx, 'cusum_signal'] # 1 (Long) hoặc -1 (Short)
        
        # 1. Tính toán Mức giá của Rào cản Chốt lời (TP) và Cắt lỗ (SL)
        # Sử dụng Dynamic Volatility làm thước đo khoảng cách
        tp_dist = tp_mult * vol
        sl_dist = sl_mult * vol
        
        if direction == 1: # Đánh Long
            tp_price = p0 * (1 + tp_dist)
            sl_price = p0 * (1 - sl_dist)
        else: # Đánh Short
            tp_price = p0 * (1 - tp_dist)
            sl_price = p0 * (1 + sl_dist)
            
        # 2. Rào cản Thời gian: Đóng lệnh lúc 14:29 cùng ngày
        tb_time = event_time.replace(hour=14, minute=29, second=0)
        
        # Nếu sự kiện bóp cò sau 14:29 (như trong ATC), bỏ qua hoặc gán nhãn 0
        if event_time >= tb_time:
            labels.append(0)
            hit_types.append('Late_Signal')
            continue
            
        # Cắt lấy đoạn dữ liệu đường đi của giá (Path) từ sau sự kiện đến 14:29
        # Khung thời gian từ phút t+1 đến tb_time
        path = df_full.loc[(all_times > event_time) & (all_times <= tb_time)]
        
        if path.empty:
            labels.append(0)
            hit_types.append('No_Path')
            continue
            
        hit_tp = False
        hit_sl = False
        
        # 3. Quét từng nến trong tương lai để xem chạm rào cản nào trước
        for t, row in path.iterrows():
            high = row['high']
            low = row['low']
            
            if direction == 1:
                # Với lệnh Long: Xuyên thủng SL (giá Low) hoặc chạm TP (giá High)
                if low <= sl_price:
                    hit_sl = True
                    break
                elif high >= tp_price:
                    hit_tp = True
                    break
            else:
                # Với lệnh Short: Xuyên thủng SL (giá High) hoặc chạm TP (giá Low)
                if high >= sl_price:
                    hit_sl = True
                    break
                elif low <= tp_price:
                    hit_tp = True
                    break
                    
        # 4. Gán Nhãn (Meta-Labeling)
        if hit_tp:
            labels.append(1)
            hit_types.append('TP')
        elif hit_sl:
            labels.append(0)
            hit_types.append('SL')
        else:
            # Hết giờ (Time Barrier)
            # Kiểm tra trạng thái lời/lỗ tại thời điểm 14:29
            p_end = path.iloc[-1]['close']
            if direction == 1 and p_end > p0:
                labels.append(1) # Hết giờ mà vẫn có lời -> 1
                hit_types.append('Time_Win')
            elif direction == -1 and p_end < p0:
                labels.append(1) # Hết giờ mà vẫn có lời -> 1
                hit_types.append('Time_Win')
            else:
                labels.append(0) # Hết giờ mà lỗ -> 0
                hit_types.append('Time_Loss')

    # Bổ sung nhãn vào bảng dữ liệu sự kiện
    events['meta_label'] = labels
    events['hit_type'] = hit_types
    
    return events

if __name__ == "__main__":
    # 1. Nạp tập dữ liệu Toàn bộ (để dò giá) và tập Sự kiện (để gán nhãn)
    try:
        df_full = pd.read_csv("step3_cusum_full_data.csv", index_col='time', parse_dates=True)
        df_events = pd.read_csv("step3_cusum_events_only.csv", index_col='time', parse_dates=True)
        print(f"Đã nạp thành công {len(df_full)} nến tổng và {len(df_events)} nến sự kiện.")
    except Exception as e:
        print(f"Lỗi nạp dữ liệu: {e}")
        exit()

    # 2. Thực thi Triple-Barrier
    df_labeled = apply_triple_barrier_method(df_full, df_events, tp_mult=10.0, sl_mult=4.0)
    
    # 3. Lưu kết quả
    output_filename = "step4_metalabels.csv"
    df_labeled.to_csv(output_filename, index=True)
    
    print("\n--- KẾT QUẢ GÁN NHÃN META-LABELING ---")
    print(f"Tổng số sự kiện được gán nhãn: {len(df_labeled)}")
    
    print("\nPhân bổ Nhãn (0: Lỗ/Bỏ qua | 1: Lời):")
    print(df_labeled['meta_label'].value_counts(normalize=True) * 100)
    
    print("\nThống kê loại Rào cản bị chạm (Hit Types):")
    print(df_labeled['hit_type'].value_counts())
    
    print(f"\n[Thành công] Dữ liệu Bước 4 đã sẵn sàng cho Huấn luyện Mô hình Lai (Hybrid ML) tại Bước 5!")