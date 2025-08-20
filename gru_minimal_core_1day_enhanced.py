"""
Enhanced Minimal GARCH-GRU Hybrid Model Implementation - 1-Day Ahead Version
Includes fixes for lookahead bias, data standardization, GKYZ scaling, and stability.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from arch import arch_model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import warnings
import random

# Suppress warnings, especially from iterative ARCH model fitting
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION AND SEED SETTING
# ============================================================

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Configuration aligning with the paper and the original minimal intent
GARCH_WINDOW = 504      # Paper uses 504 days rolling window for GARCH
GKYZ_N = 10             # Paper uses 10 days for GKYZ averaging
SEQUENCE_LENGTH = 5     # Original code used 5
MINIMAL_HIDDEN_DIM = 4  # Original code used 4

# ============================================================
# GRU MODEL DEFINITION (ENHANCED)
# ============================================================

class GARCHGRUHybrid(nn.Module):
    """GARCH-GRU hybrid model for volatility forecasting (Minimal)"""
    def __init__(self, input_dim=3, hidden_dim=MINIMAL_HIDDEN_DIM, output_dim=1, dropout=0.3):
        super(GARCHGRUHybrid, self).__init__()
        self.hidden_dim = hidden_dim
        
        # GRU layer (1 layer). 
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=1)
        
        # FIX: Dropout must be applied manually to the output of a single-layer GRU
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        gru_out, _ = self.gru(x)
        
        # Take the last time step output
        last_output = gru_out[:, -1, :]
        
        # Apply dropout
        last_output = self.dropout(last_output)
        
        # Output layer (Predicting standardized volatility)
        output = self.fc(last_output)
        
        return output

# ============================================================
# DATA PREPARATION FUNCTIONS
# ============================================================

def calculate_gkyz_volatility(data, n=GKYZ_N, scaling_window=GARCH_WINDOW):
    """
    Calculate Garman-Klass-Yang-Zhang volatility estimator (GKYZ) (Eq. 11)
    FIX: Includes Fiszeder scaling (Eq. 12, 13 in the paper).
    """
    # Get required price series
    open_price = data['Open']
    high_price = data['High']
    low_price = data['Low']
    close_price = data['Close']
    close_prev = close_price.shift(1)
    
    # Calculate components (paper's equation 11)
    term1 = np.log(open_price / close_prev) ** 2
    term2 = 0.5 * np.log(high_price / low_price) ** 2
    term3 = (2 * np.log(2) - 1) * np.log(close_price / open_price) ** 2
    
    # Combine terms and apply rolling mean
    gkyz_squared = (term1 + term2 - term3).rolling(n).mean()
    
    # Take square root (Daily volatility, unscaled)
    gkyz = np.sqrt(gkyz_squared)
    
    # --- Fiszeder Scaling (Eq. 12, 13) ---
    # We need returns (not scaled by 100 yet) for the scaling calculation
    returns = np.log(data['Close'] / data['Close'].shift(1))
    
    # Identify the initial sample T for scaling
    valid_data = pd.concat([returns, gkyz], axis=1).dropna()
    
    if len(valid_data) < scaling_window:
        print("Warning: Not enough data for Fiszeder scaling. Returning GKYZ*100.")
        return gkyz * 100

    initial_sample = valid_data.iloc[:scaling_window]
    initial_returns = initial_sample.iloc[:, 0]
    initial_gkyz = initial_sample.iloc[:, 1]

    # Calculate 'a' (RMS of returns) and 'b' (RMS of GKYZ)
    a = np.sqrt(np.mean(initial_returns**2))
    b = np.sqrt(np.mean(initial_gkyz**2))
    
    scaling_factor = a / b if b != 0 else 1

    print(f"GKYZ Fiszeder Scaling Factor (a/b): {scaling_factor:.4f}")
    
    # Apply scaling and convert to percentage (to match GARCH scale convention)
    scaled_gkyz = gkyz * scaling_factor * 100
    
    return scaled_gkyz

def generate_rolling_garch_forecasts(returns, window_size=GARCH_WINDOW):
    """
    FIX: Generates 1-day ahead GARCH(1,1) forecasts using a rolling window.
    This prevents lookahead bias and provides a fair baseline.
    """
    print(f"\nGenerating GARCH(1,1) forecasts (Rolling window size: {window_size})...")
    print("This is computationally intensive and may take several minutes.")
    
    returns_clean = returns.dropna()
    forecasts = pd.Series(index=returns_clean.index, dtype=float)
    
    # Start forecasting after the initial window
    for i in range(window_size, len(returns_clean)):
        # Define the training data window up to the previous day (t-1)
        train_data = returns_clean.iloc[i-window_size:i]
            
        try:
            # Use Zero mean for daily returns often improves stability and is common practice
            model = arch_model(train_data, vol='GARCH', p=1, q=1, dist='normal', mean='Zero')
            res = model.fit(disp='off', show_warning=False)
            
            # Forecast the next day (h=1)
            fcast = res.forecast(horizon=1)
            # Extract the volatility forecast for t (made at t-1)
            forecasts.iloc[i] = np.sqrt(fcast.variance.values[-1, 0])
            
        except Exception as e:
            # Handle potential fitting failures (e.g., non-convergence)
            # Fallback: use the previous successful forecast (persistence)
            if i > window_size and not np.isnan(forecasts.iloc[i-1]):
                 forecasts.iloc[i] = forecasts.iloc[i-1]
            else:
                # If the first forecast fails, use historical volatility of the window
                forecasts.iloc[i] = train_data.std()

        if (i - window_size + 1) % 500 == 0:
            print(f"Processed {i - window_size + 1} forecasts...")

    print("GARCH forecasting complete.")
    return forecasts

def create_sequences(data, seq_len=SEQUENCE_LENGTH):
    """
    Create sequences for GRU training from scaled data.
    Input: Features from t-seq_len to t-1
    Output: Target (GKYZ Volatility) at t
    """
    features = data.values
    
    X, y = [], []
    for i in range(seq_len, len(features)):
        # Input: past seq_len days (from i-seq_len up to i-1)
        X.append(features[i-seq_len:i])
        # Output: Day i's GKYZ volatility (index 1)
        y.append(features[i, 1])
    
    return np.array(X), np.array(y)

# ============================================================
# MAIN SIMULATION
# ============================================================

def run_garch_gru_hybrid():
    """Run GARCH-GRU hybrid model for volatility forecasting"""
    
    print("=" * 60)
    print("ENHANCED GARCH-GRU HYBRID MODEL - 1-DAY AHEAD")
    print("=" * 60)
    
    # ============================================================
    # STEP 1: FETCH DATA
    # ============================================================
    print("\nFetching SPY data...")
    
    # Start earlier (e.g., 2008) to accommodate the GARCH initialization window
    spy_data = yf.download('SPY', 
                          start=datetime(2008, 1, 1), 
                          end=datetime(2024, 12, 31), 
                          progress=False, 
                          auto_adjust=False) # Keep raw OHLC for GKYZ
    
    # Handle potential MultiIndex if yfinance behavior changes
    if isinstance(spy_data.columns, pd.MultiIndex):
        print("Handling MultiIndex columns...")
        # Simply flatten the MultiIndex by taking the first level
        spy_data.columns = spy_data.columns.get_level_values(0)

    
    spy = spy_data.copy()
    print(f"Downloaded {len(spy)} trading days")
    
    # ============================================================
    # STEP 2: CALCULATE RETURNS AND GKYZ VOLATILITY (With Scaling)
    # ============================================================
    print("\nCalculating returns and GKYZ volatility...")
    
    # Calculate log returns (scaled by 100 for GARCH convention)
    spy['returns'] = 100 * np.log(spy['Close'] / spy['Close'].shift(1))
    
    # Calculate GKYZ volatility (target variable) - Includes Fiszeder scaling
    spy['gkyz_vol'] = calculate_gkyz_volatility(spy)
    
    # ============================================================
    # STEP 3: GENERATE GARCH VOLATILITY FORECASTS (ROLLING WINDOW)
    # ============================================================
    
    # Generate rolling 1-day ahead GARCH forecasts (Eliminates lookahead bias)
    spy['garch_forecast'] = generate_rolling_garch_forecasts(spy['returns'])
    
    # ============================================================
    # STEP 4: PREPARE DATA FOR ML (CLEANING, SPLITTING, SCALING)
    # ============================================================
    print("\nPreparing data for ML...")

    # Define features and clean data
    # Order: returns (input), gkyz_vol (target/input), garch_forecast (input)
    features_list = ['returns', 'gkyz_vol', 'garch_forecast']
    data_clean = spy[features_list].dropna()
    
    # Focus analysis period (e.g., post 2010)
    data_clean = data_clean[data_clean.index >= datetime(2010, 1, 1)]
    print(f"Clean data points available for modeling (post-2010): {len(data_clean)}")

    if len(data_clean) < 500:
        print("Error: Insufficient data for training/testing.")
        return None, None, None, None

    # Define split sizes (60/20/20)
    N = len(data_clean)
    train_end = int(N * 0.6)
    val_end = int(N * 0.8)
    
    # Split data (Time-series split). We must ensure overlap for sequence generation.
    
    # Training data
    train_data = data_clean.iloc[:train_end]
    
    # Validation data: Start SEQUENCE_LENGTH before the first validation prediction
    val_start_idx = train_end - SEQUENCE_LENGTH
    val_data = data_clean.iloc[val_start_idx:val_end]
    
    # Test data: Start SEQUENCE_LENGTH before the first test prediction
    test_start_idx = val_end - SEQUENCE_LENGTH
    test_data = data_clean.iloc[test_start_idx:]
    
    # Feature Scaling (Standardization)
    print("Applying Standardization (fitting on training data only)...")
    scaler = StandardScaler()
    # Fit scaler ONLY on the training data
    scaler.fit(train_data)
    
    # Transform the data
    def apply_scaling(df):
        return pd.DataFrame(scaler.transform(df), columns=df.columns, index=df.index)

    train_scaled = apply_scaling(train_data)
    val_scaled = apply_scaling(val_data)
    test_scaled = apply_scaling(test_data)
    
    # Store the scaler parameters for the target variable (gkyz_vol, index 1) for inversion
    target_mean = scaler.mean_[1]
    target_std = scaler.scale_[1]

    # ============================================================
    # STEP 5: CREATE SEQUENCES
    # ============================================================
    print("\nCreating sequences (1-day ahead)...")
    
    # Create sequences from the scaled dataframes
    X_train, y_train_scaled = create_sequences(train_scaled)
    X_val, y_val_scaled = create_sequences(val_scaled)
    X_test, y_test_scaled = create_sequences(test_scaled)
    
    print(f"Train sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_val)}")
    print(f"Test sequences: {len(X_test)}")
    
    # ============================================================
    # STEP 6: BUILD AND TRAIN HYBRID MODEL
    # ============================================================
    print("\nBuilding GARCH-GRU hybrid model (Minimal architecture)...")
    
    # Minimal architecture: 4 hidden units, dropout=0.3
    model = GARCHGRUHybrid(input_dim=3, hidden_dim=MINIMAL_HIDDEN_DIM, output_dim=1, dropout=0.3)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")
    print(f"Observations per parameter: {len(X_train)/total_params:.1f}")

    # Training setup
    print("\nTraining hybrid model (on scaled data)...")
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train_scaled).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val_scaled).reshape(-1, 1)
    
    # Create data loaders
    batch_size = 32
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    # ENHANCEMENT: Adjusted weight_decay (L2 regularization) from 0.01 to 1e-5
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training parameters
    epochs = 100
    patience = 15 # Slightly increased patience
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    # Training loop
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            # Loss is calculated on SCALED targets
            loss = criterion(outputs, batch_y)
            loss.backward()

            # ENHANCEMENT: Gradient clipping to stabilize training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
        
        train_loss /= len(train_dataset)
        
        # Validation phase
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        
        val_loss /= len(val_dataset)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Early stopping and model checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print progress
        if (epoch + 1) % 10 == 0 or patience_counter >= patience:
            print(f"Epoch {epoch+1:3d}: Train Loss (Scaled): {train_loss:.6f}, Val Loss (Scaled): {val_loss:.6f}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print(f"\nTraining completed. Best Val Loss (Scaled): {best_val_loss:.6f}")
    
    # ============================================================
    # STEP 7: EVALUATE ON TEST SET
    # ============================================================
    print("\nEvaluating hybrid model on test set (Original Scale)...")
    
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test)
        gru_pred_test_scaled = model(X_test_tensor).numpy().flatten()
    
    # Inverse Transform Predictions and Targets
    def inverse_transform(scaled_data):
        # y = (y_scaled * std) + mean
        return (scaled_data * target_std) + target_mean

    gru_pred_test = inverse_transform(gru_pred_test_scaled)
    y_test = inverse_transform(y_test_scaled)

    # Ensure non-negative volatility predictions (essential post-processing)
    gru_pred_test = np.maximum(0, gru_pred_test)

    # Prepare GARCH baseline predictions (unscaled)
    # We retrieve the forecasts from the test_data dataframe, starting after the overlap period
    garch_pred_test = test_data['garch_forecast'].iloc[SEQUENCE_LENGTH:].values
    
    # Ensure alignment
    assert len(y_test) == len(garch_pred_test) == len(gru_pred_test)
    
    # Calculate MSE and MAE (on original scale)
    garch_mse = np.mean((y_test - garch_pred_test)**2)
    gru_mse = np.mean((y_test - gru_pred_test)**2)
    
    garch_mae = np.mean(np.abs(y_test - garch_pred_test))
    gru_mae = np.mean(np.abs(y_test - gru_pred_test))
    
    improvement = (1 - gru_mse/garch_mse)*100 if garch_mse > 0 else 0

    print(f"\nTest Results (Original Scale):")
    print(f"GARCH(1,1) Rolling MSE: {garch_mse:.6f}")
    print(f"GRU Hybrid MSE: {gru_mse:.6f}")
    print(f"MSE Improvement: {improvement:.2f}%")
    print(f"\nMAE comparison:")
    print(f"  GARCH(1,1) Rolling: {garch_mae:.6f}")
    print(f"  GRU Hybrid: {gru_mae:.6f}")
    
    # ============================================================
    # STEP 8: STATISTICS SUMMARY
    # ============================================================
    
    print("\nModel Statistics (Test Set):")
    print("-" * 40)
    
    # Correlations
    try:
        hybrid_corr = np.corrcoef(gru_pred_test, y_test)[0, 1]
        garch_corr = np.corrcoef(garch_pred_test, y_test)[0, 1]
        print(f"Correlations with actual (GKYZ):")
        print(f"  GARCH-GRU Hybrid: {hybrid_corr:.4f}")
        print(f"  GARCH-only (Rolling): {garch_corr:.4f}")
    except Exception as e:
        print(f"\nCould not calculate correlations: {e}")

    
    print("\n" + "=" * 60)
    print("ENHANCED GARCH-GRU HYBRID MODEL COMPLETE")
    print("=" * 60)
    print(f"✓ Methodologically Sound (Rolling GARCH, Standardization, GKYZ Scaling)")
    print(f"✓ Minimal architecture maintained ({total_params} parameters, {MINIMAL_HIDDEN_DIM} hidden units)")
    print(f"✓ Improvement over Rolling GARCH(1,1): {improvement:.2f}%")
    
    return model, gru_pred_test, y_test, garch_pred_test

# ============================================================
# RUN SIMULATION
# ============================================================

if __name__ == "__main__":
    # To run the simulation, uncomment the line below. 
    # WARNING: This will take several minutes due to rolling GARCH estimation.
    model, hybrid_preds, actuals, garch_preds = run_garch_gru_hybrid()