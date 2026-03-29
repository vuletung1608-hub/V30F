import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from scipy.stats import entropy
import talib
import warnings

warnings.filterwarnings('ignore')

# Đảm bảo tính lặp lại (Reproducibility)
torch.manual_seed(42)
np.random.seed(42)

# --- 1. FEATURE ENGINEERING ---
def engineer_features(df):
    print("-> Đang trích xuất các Đặc trưng (Feature Engineering)...")
    
    # 1.1 Vị thế Sơ cấp (Primary Position) từ giao cắt EMA (9, 21)
    # Tín hiệu: 1 (Long) nếu EMA9 > EMA21, ngược lại -1 (Short)
    df['primary_position'] = np.where(df['ema_9'] > df['ema_21'], 1, -1)
    
    # 1.2 Biến Vi cấu trúc & Dòng tiền (Chuẩn Tài liệu Thiết kế)
    
    # A. Amihud Illiquidity (Mã: MIC_LIQ_01) - Rủi ro thanh khoản
    # Công thức: |Return| / (Price * Volume). Thêm 1e-8 để tránh lỗi chia cho 0
    df['amihud_illiq'] = df['close'].pct_change().abs() / (df['close'] * df['volume'] + 1e-8)
    
    # B. Money Flow Index (Mã: TEC_MFI_01) - Áp lực dòng tiền
    df['mfi_14'] = talib.MFI(df['high'].values, 
                             df['low'].values, 
                             df['close'].values, 
                             df['volume'].values, 
                             timeperiod=14)
    
    # 1.3 Tính ngẫu nhiên (Entropy) của Volume trong 10 nến gần nhất
    def calc_entropy(x):
        hist, _ = np.histogram(x, bins=10, density=True)
        return entropy(hist + 1e-8)
    
    df['vol_entropy'] = df['volume'].rolling(window=10).apply(calc_entropy).fillna(0)
    
    # 1.4 Biến động Động (Dynamic Volatility) đã có từ Bước 1, ta giữ nguyên
    
    # Drop NaNs do quá trình rolling, pct_change và talib sinh ra
    df.dropna(inplace=True)
    return df

# --- 2. KIẾN TRÚC AUTOENCODER (PYTORCH) ---
class QuantAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(QuantAutoencoder, self).__init__()
        
        # Encoder: Nén dữ liệu từ input_dim -> latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2), # Chống Overfitting
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            
            nn.Linear(32, latent_dim),
            nn.Tanh() # Ép Latent Space về khoảng [-1, 1] cho LSTM dễ học
        )
        
        # Decoder: Tái tạo lại dữ liệu từ latent_dim -> input_dim
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

# --- 3. HUẤN LUYỆN AUTOENCODER & TRÍCH XUẤT LATENT FEATURES ---
def train_and_extract_ae(df, features_to_compress, latent_dim=8, epochs=50, batch_size=256, lr=1e-3):
    print(f"-> Khởi tạo mô hình Autoencoder (Input: {len(features_to_compress)}, Latent: {latent_dim})...")
    
    # Chuẩn hóa dữ liệu (Z-Score) trước khi đưa vào PyTorch
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features_to_compress])
    
    # Chuyển đổi sang PyTorch Tensors
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    dataset = TensorDataset(X_tensor, X_tensor) # Input và Target là giống nhau
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Khởi tạo Model, Loss function và Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   [System] Đang huấn luyện trên thiết bị: {device}")
    
    model = QuantAutoencoder(input_dim=len(features_to_compress), latent_dim=latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5) # L2 Regularization
    
    # Vòng lặp huấn luyện (Training Loop)
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for data in dataloader:
            inputs, targets = data
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            encoded, decoded = model(inputs)
            loss = criterion(decoded, targets) # Ép mô hình tái tạo lại input
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/len(dataloader):.6f}")
            
    # Trích xuất Latent Features (Đưa toàn bộ data qua Encoder)
    print("-> Đang trích xuất Latent Features từ Encoder...")
    model.eval()
    with torch.no_grad():
        X_tensor_all = X_tensor.to(device)
        latent_features, _ = model(X_tensor_all)
        latent_features = latent_features.cpu().numpy()
        
    # Nối các Latent Features vào DataFrame gốc
    latent_cols = [f'ae_latent_{i+1}' for i in range(latent_dim)]
    df_latent = pd.DataFrame(latent_features, index=df.index, columns=latent_cols)
    
    return pd.concat([df, df_latent], axis=1)

# --- PIPELINE BƯỚC 2 CHÍNH ---
if __name__ == "__main__":
    # 1. Nạp dữ liệu từ Bước 1
    input_file = "step1_processed_data.csv"
    try:
        df = pd.read_csv(input_file, index_col='time', parse_dates=True)
        print(f"Đã nạp thành công {len(df)} nến từ Bước 1.")
    except Exception as e:
        print(f"Lỗi nạp dữ liệu: {e}. Vui lòng chạy lại Bước 1 để tạo file.")
        exit()

    # 2. Xây dựng các tính năng bổ sung
    df = engineer_features(df)
    
    # 3. Định nghĩa nhóm biến cần Nén (Features to Compress)
    # Đã thay thế các proxy bằng Amihud Illiquidity và MFI_14 chuẩn tài liệu
    features_to_compress = [
        'amihud_illiq', 'mfi_14', 'vol_entropy', 
        'ema_9', 'ema_21', 'frac_diff_close', 'dynamic_vol'
    ]
    
    # 4. Huấn luyện Autoencoder và lấy Latent Features (Nén 7 chiều -> 3 chiều)
    # Chọn latent_dim=3 để mô hình LSTM sau này "nhẹ gánh" hơn
    df_final = train_and_extract_ae(
        df=df, 
        features_to_compress=features_to_compress, 
        latent_dim=3, 
        epochs=30, 
        batch_size=512, 
        lr=0.005
    )
    
    # 5. Lưu kết quả làm đầu vào cho Bước 3
    output_filename = "step2_features_encoded.csv"
    df_final.to_csv(output_filename, index=True)
    
    print("\n--- KẾT QUẢ ĐẦU RA BƯỚC 2 ---")
    print(df_final[['close', 'primary_position', 'ae_latent_1', 'ae_latent_2', 'ae_latent_3']].head())
    print(f"\n[Thành công] Dữ liệu Bước 2 đã được lưu tại: {output_filename}")