"""
Minimal GARCH-GRU Hybrid Model Implementation - 1-Day Ahead Version
Self-contained implementation with proper 1-day ahead forecasting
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
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# GRU MODEL DEFINITION
# ============================================================

class GARCHGRUHybrid(nn.Module):
    """GARCH-GRU hybrid model for volatility forecasting"""
    def __init__(self, input_dim=3, hidden_dim=4, output_dim=1, dropout=0.3):
        super(GARCHGRUHybrid, self).__init__()
        self.hidden_dim = hidden_dim
        
        # GRU layer with dropout
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, dropout=dropout if hidden_dim > 1 else 0)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # GRU layer
        gru_out, _ = self.gru(x)
        
        # Take the last time step output
        last_output = gru_out[:, -1, :]
        
        # Apply dropout
        last_output = self.dropout(last_output)
        
        # Output layer
        output = self.fc(last_output)
        
        return output

# ============================================================
# DATA PREPARATION FUNCTIONS
# ============================================================

def calculate_gkyz_volatility(data, n=10):
    """
    Calculate Garman-Klass-Yang-Zhang volatility estimator
    Following paper's equation (11) more precisely
    """
    # Get required price series
    open_price = data['Open']
    high_price = data['High']
    low_price = data['Low']
    close_price = data['Close']
    close_prev = close_price.shift(1)
    
    # Calculate components (paper's equation 11)
    # Term 1: overnight gap
    term1 = np.log(open_price / close_prev) ** 2
    
    # Term 2: high-low range
    term2 = 0.5 * np.log(high_price / low_price) ** 2
    
    # Term 3: close-open range
    term3 = (2 * np.log(2) - 1) * np.log(close_price / open_price) ** 2
    
    # Combine terms
    gkyz_squared = (term1 + term2 - term3).rolling(n).mean()
    
    # Take square root and convert to daily percentage (NOT annualized to match GARCH scale)
    gkyz = np.sqrt(gkyz_squared) * 100  # Daily percentage, same as GARCH
    
    return gkyz

def create_sequences(data, seq_len=5):
    """
    Create sequences for GRU training - CORRECTED for 1-day ahead forecasting
    Input: Features from t-seq_len+1 to t (inclusive)
    Output: Target at t+1
    """
    features = data.values
    
    X, y = [], []
    for i in range(seq_len, len(features)):
        # Input: past seq_len days of all features (INCLUDING day i-1)
        X.append(features[i-seq_len:i])
        # Output: SAME day's GKYZ volatility (1-day ahead from last input)
        # This is correct: input is t-4 to t-1, output is t
        y.append(features[i, 1])
    
    return np.array(X), np.array(y)

# ============================================================
# MAIN SIMULATION
# ============================================================

def run_garch_gru_hybrid():
    """Run GARCH-GRU hybrid model for volatility forecasting"""
    
    # ============================================================
    # STEP 1: FETCH DATA
    # ============================================================
    print("=" * 60)
    print("GARCH-GRU HYBRID MODEL - 1-DAY AHEAD VERSION")
    print("=" * 60)
    print("\nFetching SPY data...")
    
    spy_data = yf.download('SPY', 
                          start=datetime(2010, 1, 1), 
                          end=datetime(2024, 12, 31), 
                          progress=False, 
                          auto_adjust=True)
    
    if isinstance(spy_data.columns, pd.MultiIndex):
        spy_data.columns = spy_data.columns.get_level_values(0)
    
    spy = spy_data.copy()
    print(f"Downloaded {len(spy)} trading days")
    
    # ============================================================
    # STEP 2: CALCULATE RETURNS AND VOLATILITY MEASURES
    # ============================================================
    print("\nCalculating features...")
    
    # Calculate log returns (signed returns to capture leverage effect)
    spy['returns'] = 100 * np.log(spy['Close'] / spy['Close'].shift(1))
    
    # Calculate GKYZ volatility (target variable)
    spy['gkyz_vol'] = calculate_gkyz_volatility(spy, n=10)
    
    print(f"Mean return: {spy['returns'].mean():.4f}%")
    print(f"Std deviation: {spy['returns'].std():.4f}%")
    print(f"Mean GKYZ vol: {spy['gkyz_vol'].mean():.4f}%")
    
    # ============================================================
    # STEP 3: FIT GARCH MODEL FOR VOLATILITY FORECASTS
    # ============================================================
    print("\nFitting GARCH(1,1) model...")
    
    returns_clean = spy['returns'].dropna()
    garch_model = arch_model(returns_clean, vol='GARCH', p=1, q=1, dist='normal')
    garch_result = garch_model.fit(disp='off', show_warning=False)
    
    # Get GARCH volatility forecasts
    spy['garch_vol'] = np.nan
    spy.loc[returns_clean.index, 'garch_vol'] = garch_result.conditional_volatility
    
    print(f"GARCH parameters:")
    print(f"  omega: {garch_result.params['omega']:.6f}")
    print(f"  alpha: {garch_result.params['alpha[1]']:.6f}")
    print(f"  beta: {garch_result.params['beta[1]']:.6f}")
    print(f"  persistence: {garch_result.params['alpha[1]'] + garch_result.params['beta[1]']:.6f}")
    
    # Clean data - using 3 features matching garch_gru_minimal
    spy_clean = spy[['returns', 'gkyz_vol', 'garch_vol']].dropna()
    print(f"Clean data points: {len(spy_clean)}")
    
    # ============================================================
    # STEP 4: CREATE SEQUENCES
    # ============================================================
    print("\nCreating sequences (1-day ahead)...")
    
    # Use 5-day sequences to match garch_gru_minimal.py
    sequence_length = 5
    X, y = create_sequences(spy_clean, seq_len=sequence_length)
    
    print(f"Created {len(X)} sequences of length {sequence_length}")
    print(f"Input shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Note: Using 1-day ahead prediction (input t-4 to t-1, predict t)")
    
    # ============================================================
    # STEP 5: SPLIT DATA
    # ============================================================
    print("\nSplitting data (60/20/20)...")
    
    train_size = int(0.6 * len(X))
    val_size = int(0.2 * len(X))
    test_size = len(X) - train_size - val_size
    
    # Split as numpy arrays first (matching garch_gru_minimal)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X[train_size+val_size:]
    y_test = y[train_size+val_size:]
    
    print(f"Train: {len(X_train)} samples")
    print(f"Validation: {len(X_val)} samples")
    print(f"Test: {len(X_test)} samples")
    print(f"Observations per parameter (~100 params): {len(X_train)/100:.1f}")
    
    # ============================================================
    # STEP 6: BUILD AND TRAIN HYBRID MODEL
    # ============================================================
    print("\nBuilding GARCH-GRU hybrid model...")
    
    # Match garch_gru_minimal architecture: 4 hidden units, dropout=0.3
    model = GARCHGRUHybrid(input_dim=3, hidden_dim=4, output_dim=1, dropout=0.3)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model architecture:")
    print(f"  Input features: 3 (returns, gkyz_vol, garch_vol)")
    print(f"  GRU layer: 4 units")
    print(f"  Dropout: 0.3")
    print(f"  Dense layer: 1 unit")
    print(f"  Total trainable parameters: {total_params}")
    
    # Training setup matching gru_utils
    print("\nTraining hybrid model...")
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
    
    # Create data loaders
    batch_size = 32
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Loss and optimizer (matching gru_utils)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training parameters
    epochs = 100
    patience = 10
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
            loss = criterion(outputs, batch_y)
            loss.backward()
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
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print progress
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print(f"\nTraining completed:")
    print(f"  Best epoch: {epoch - patience_counter}")
    print(f"  Best val loss: {best_val_loss:.6f}")
    
    # ============================================================
    # STEP 7: EVALUATE ON TEST SET
    # ============================================================
    print("\nEvaluating hybrid model on test set...")
    
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test)
        gru_pred_test = model(X_test_tensor).numpy().flatten()
    
    # For GARCH baseline, align with test set (adjusted for 1-day ahead)
    test_start_idx = train_size + val_size + sequence_length
    test_end_idx = test_start_idx + len(y_test)
    garch_pred_test = spy_clean['garch_vol'].iloc[test_start_idx:test_end_idx].values
    
    # Ensure same length
    min_len = min(len(y_test), len(garch_pred_test), len(gru_pred_test))
    y_test = y_test[:min_len]
    garch_pred_test = garch_pred_test[:min_len]
    gru_pred_test = gru_pred_test[:min_len]
    
    # Calculate MSE for both models
    garch_mse = np.mean((y_test - garch_pred_test)**2)
    gru_mse = np.mean((y_test - gru_pred_test)**2)
    
    # Calculate MAE
    garch_mae = np.mean(np.abs(y_test - garch_pred_test))
    gru_mae = np.mean(np.abs(y_test - gru_pred_test))
    
    print(f"\nTest Results (1-Day Ahead):")
    print(f"GARCH MSE: {garch_mse:.6f}")
    print(f"GRU Hybrid MSE: {gru_mse:.6f}")
    print(f"MSE Improvement: {(1 - gru_mse/garch_mse)*100:.2f}%")
    print(f"\nMAE comparison:")
    print(f"  GARCH: {garch_mae:.6f}")
    print(f"  GRU Hybrid: {gru_mae:.6f}")
    
    # ============================================================
    # STEP 8: SAMPLE PREDICTIONS
    # ============================================================
    print("\nSample predictions (first 10):")
    print("-" * 60)
    print("Actual    | GARCH    | Hybrid   | GARCH Err | Hybrid Err")
    print("-" * 60)
    
    for i in range(min(10, len(y_test))):
        actual = y_test[i]
        garch_pred = garch_pred_test[i]
        hybrid_pred = gru_pred_test[i]
        garch_error = actual - garch_pred
        hybrid_error = actual - hybrid_pred
        print(f"{actual:9.4f} | {garch_pred:8.4f} | {hybrid_pred:8.4f} | {garch_error:9.4f} | {hybrid_error:10.4f}")
    
    # ============================================================
    # STEP 9: STATISTICS SUMMARY
    # ============================================================
    print("\nModel Statistics:")
    print("-" * 40)
    
    print(f"Hybrid predictions - Mean: {gru_pred_test.mean():.4f}, Std: {gru_pred_test.std():.4f}")
    print(f"GARCH predictions - Mean: {garch_pred_test.mean():.4f}, Std: {garch_pred_test.std():.4f}")
    print(f"Actual values - Mean: {y_test.mean():.4f}, Std: {y_test.std():.4f}")
    
    # Correlations
    hybrid_corr = np.corrcoef(gru_pred_test, y_test)[0, 1]
    garch_corr = np.corrcoef(garch_pred_test, y_test)[0, 1]
    print(f"\nCorrelations with actual:")
    print(f"  GARCH-GRU Hybrid: {hybrid_corr:.4f}")
    print(f"  GARCH-only: {garch_corr:.4f}")
    
    print("\n" + "=" * 60)
    print("GARCH-GRU HYBRID MODEL COMPLETE (1-DAY AHEAD)")
    print("=" * 60)
    print(f"✓ Model trained with {total_params} parameters")
    print(f"✓ Improvement over GARCH: {(1 - gru_mse/garch_mse)*100:.2f}%")
    print(f"✓ Using proper 1-day ahead forecasting")
    
    return model, gru_pred_test, y_test, garch_pred_test

# ============================================================
# RUN SIMULATION
# ============================================================

if __name__ == "__main__":
    model, hybrid_preds, actuals, garch_preds = run_garch_gru_hybrid()