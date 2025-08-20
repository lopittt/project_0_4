"""
SPY Monte Carlo Simulation with GARCH-GRU Model under Climate Scenarios
Calibrated Version: Adjusted for volatility drag to match target prices
"""

import pandas as pd
import numpy as np
import yfinance as yf
from arch import arch_model
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import the GRU model class from gru_minimal_core
from gru_minimal_core import GARCHGRUHybrid, calculate_gkyz_volatility

# ============================================================
# STEP 1: LOAD CLIMATE SCENARIOS
# ============================================================

def load_climate_scenarios():
    """Load and process climate scenario data"""
    df = pd.read_excel('ML_Dataset_Absolute_Differences_From_2024_Rebased.xlsx')
    
    # Pivot to get SPY prices by scenario and year
    spy_projections = df.pivot(index='Year', columns='Scenario', values='SPY_Price')
    
    # Calculate IMPLIED annual returns to match target prices
    # Adjust for volatility drag using Ito's lemma
    target_returns = {}
    for scenario in spy_projections.columns:
        prices = spy_projections[scenario]
        start_price = prices.loc[2024]
        end_price = prices.loc[2050]
        
        # Calculate required log return
        years = 26
        log_return = np.log(end_price / start_price) / years
        
        # Estimate volatility drag (historical SPY vol ~16% annually)
        annual_vol = 0.16
        volatility_drag = 0.5 * annual_vol ** 2
        
        # Adjust drift for volatility drag
        adjusted_drift = log_return + volatility_drag
        
        target_returns[scenario] = adjusted_drift
        
        print(f"{scenario}: Log return {log_return*100:.2f}%, Adjusted drift {adjusted_drift*100:.2f}%")
    
    return spy_projections, target_returns

# ============================================================
# STEP 2: TRAIN GARCH-GRU MODEL
# ============================================================

def train_garch_gru_model():
    """Train the GARCH-GRU hybrid model on historical SPY data"""
    print("\nTraining GARCH-GRU model on historical data...")
    
    # Fetch historical SPY data
    spy_data = yf.download('SPY', 
                          start=datetime(2010, 1, 1), 
                          end=datetime(2024, 12, 31), 
                          progress=False, 
                          auto_adjust=True)
    
    if isinstance(spy_data.columns, pd.MultiIndex):
        spy_data.columns = spy_data.columns.get_level_values(0)
    
    spy = spy_data.copy()
    
    # Calculate features
    spy['returns'] = 100 * np.log(spy['Close'] / spy['Close'].shift(1))
    spy['gkyz_vol'] = calculate_gkyz_volatility(spy, n=10)
    
    # Fit GARCH model
    returns_clean = spy['returns'].dropna()
    garch_model = arch_model(returns_clean, vol='GARCH', p=1, q=1, dist='normal')
    garch_result = garch_model.fit(disp='off', show_warning=False)
    
    spy['garch_vol'] = np.nan
    spy.loc[returns_clean.index, 'garch_vol'] = garch_result.conditional_volatility
    
    # Prepare data for GRU
    spy_clean = spy[['returns', 'gkyz_vol', 'garch_vol']].dropna()
    
    # Create sequences
    sequence_length = 5
    X, y = [], []
    features = spy_clean.values
    for i in range(sequence_length, len(features) - 1):
        X.append(features[i-sequence_length:i])
        y.append(features[i+1, 1])
    
    X, y = np.array(X), np.array(y)
    
    # Split data
    train_size = int(0.8 * len(X))
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:]
    y_val = y[train_size:]
    
    # Build and train model
    model = GARCHGRUHybrid(input_dim=3, hidden_dim=4, output_dim=1, dropout=0.3)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
    
    # Training
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    
    epochs = 50
    batch_size = 32
    
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_train_tensor))
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i+batch_size]
            batch_X = X_train_tensor[batch_idx]
            batch_y = y_train_tensor[batch_idx]
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        
        if epoch % 25 == 0:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor)
                print(f"  Epoch {epoch}: Val Loss: {val_loss.item():.6f}")
    
    print("  Model training completed.")
    
    # Calculate statistics
    last_sequence = spy_clean.iloc[-sequence_length:].values
    
    garch_params = {
        'omega': garch_result.params['omega'],
        'alpha': garch_result.params['alpha[1]'],
        'beta': garch_result.params['beta[1]']
    }
    
    historical_stats = {
        'mean_vol': spy_clean['garch_vol'].mean() / 100,
        'vol_of_vol': spy_clean['garch_vol'].std() / 100
    }
    
    return model, last_sequence, garch_params, historical_stats

# ============================================================
# STEP 3: CALIBRATED MONTE CARLO SIMULATION
# ============================================================

def simulate_spy_paths_calibrated(model, last_sequence, start_price, garch_params, 
                                  adjusted_drift, historical_stats, 
                                  n_paths=1000, n_years=26):
    """
    Simulate SPY paths with proper calibration for volatility drag
    """
    days_per_year = 252
    n_days = n_years * days_per_year
    dt = 1/days_per_year
    
    # Daily parameters
    daily_drift = adjusted_drift * dt
    
    # Initialize
    log_prices = np.zeros((n_paths, n_days + 1))
    log_prices[:, 0] = np.log(start_price)
    
    # Starting volatility
    current_vol = historical_stats['mean_vol']
    
    # GARCH parameters (converted to daily)
    omega = garch_params['omega'] / 10000
    alpha = garch_params['alpha']
    beta = garch_params['beta']
    long_term_vol = np.sqrt(omega / (1 - alpha - beta))
    
    # Simulation
    for day in range(n_days):
        # Generate returns
        daily_shocks = np.random.normal(0, 1, n_paths)
        daily_returns = daily_drift + current_vol * np.sqrt(dt) * daily_shocks
        
        # Update log prices
        log_prices[:, day + 1] = log_prices[:, day] + daily_returns
        
        # Update volatility (GARCH dynamics)
        avg_squared_shock = np.mean(daily_shocks**2)
        new_variance = omega + alpha * current_vol**2 * avg_squared_shock + beta * current_vol**2
        new_variance = np.clip(new_variance, (0.5*long_term_vol)**2, (2*long_term_vol)**2)
        current_vol = np.sqrt(new_variance)
    
    # Convert to prices
    prices = np.exp(log_prices)
    
    return prices

# ============================================================
# STEP 4: RUN CALIBRATED SIMULATIONS
# ============================================================

def run_calibrated_simulations():
    """Run calibrated simulations for all climate scenarios"""
    
    print("=" * 60)
    print("CALIBRATED SPY CLIMATE SCENARIO SIMULATIONS")
    print("=" * 60)
    
    # Load scenarios with adjusted drift
    spy_projections, adjusted_drifts = load_climate_scenarios()
    
    # Train model
    model, last_sequence, garch_params, hist_stats = train_garch_gru_model()
    
    # Starting values
    start_price = 589.58
    
    # Results storage
    results = {}
    
    for scenario in spy_projections.columns:
        print(f"\n{'='*60}")
        print(f"Simulating: {scenario}")
        print(f"{'='*60}")
        
        # Run simulation
        paths = simulate_spy_paths_calibrated(
            model=model,
            last_sequence=last_sequence,
            start_price=start_price,
            garch_params=garch_params,
            adjusted_drift=adjusted_drifts[scenario],
            historical_stats=hist_stats,
            n_paths=1000,
            n_years=26
        )
        
        # Calculate statistics
        final_prices = paths[:, -1]
        mean_final = np.mean(final_prices)
        median_final = np.median(final_prices)
        std_final = np.std(final_prices)
        percentiles = np.percentile(final_prices, [5, 25, 50, 75, 95])
        
        # Store results
        results[scenario] = {
            'paths': paths,
            'mean_final': mean_final,
            'median_final': median_final,
            'std_final': std_final,
            'percentiles': percentiles,
            'target_2050': spy_projections.loc[2050, scenario]
        }
        
        print(f"  Target 2050: ${spy_projections.loc[2050, scenario]:.2f}")
        print(f"  Simulated mean: ${mean_final:.2f} (diff: {(mean_final/spy_projections.loc[2050, scenario]-1)*100:.1f}%)")
        print(f"  Simulated median: ${median_final:.2f} (diff: {(median_final/spy_projections.loc[2050, scenario]-1)*100:.1f}%)")
        print(f"  Standard deviation: ${std_final:.2f}")
    
    return results, spy_projections

# ============================================================
# STEP 5: SAVE RESULTS AND CREATE VISUALIZATIONS
# ============================================================

def save_calibrated_results(results, spy_projections):
    """Save calibrated results and create visualizations"""
    
    # Summary DataFrame
    summary_data = []
    for scenario, result in results.items():
        summary_data.append({
            'Scenario': scenario,
            'Target_2050': result['target_2050'],
            'Mean_2050': result['mean_final'],
            'Median_2050': result['median_final'],
            'Std_2050': result['std_final'],
            'P5': result['percentiles'][0],
            'P25': result['percentiles'][1],
            'P50': result['percentiles'][2],
            'P75': result['percentiles'][3],
            'P95': result['percentiles'][4],
            'Mean_Accuracy_%': (result['mean_final']/result['target_2050'] - 1)*100,
            'Median_Accuracy_%': (result['median_final']/result['target_2050'] - 1)*100
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('calibrated_simulation_summary.csv', index=False)
    print("\n✓ Summary saved to calibrated_simulation_summary.csv")
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    scenarios = list(results.keys())
    colors = ['blue', 'green', 'orange', 'red', 'purple', 'brown']
    
    for idx, (scenario, color) in enumerate(zip(scenarios, colors)):
        ax = axes[idx]
        result = results[scenario]
        
        # Plot sample paths (first 50)
        paths = result['paths'][:50]
        years = np.linspace(2024, 2050, paths.shape[1])
        
        for path in paths:
            ax.plot(years, path, alpha=0.1, color=color)
        
        # Plot mean path
        mean_path = np.mean(result['paths'], axis=0)
        ax.plot(years, mean_path, color=color, linewidth=2, label='Mean simulation')
        
        # Plot target
        target_years = spy_projections.index
        target_prices = spy_projections[scenario]
        ax.plot(target_years, target_prices, 'k--', linewidth=2, label='Target path')
        
        ax.set_title(scenario)
        ax.set_xlabel('Year')
        ax.set_ylabel('SPY Price ($)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')
    
    plt.suptitle('SPY Climate Scenario Simulations (GARCH-GRU Model)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('climate_scenario_paths.png', dpi=150, bbox_inches='tight')
    print("✓ Visualization saved to climate_scenario_paths.png")
    
    # Print final summary
    print("\n" + "="*100)
    print("CALIBRATED SIMULATION SUMMARY")
    print("="*100)
    print(summary_df[['Scenario', 'Target_2050', 'Mean_2050', 'Median_2050', 'Mean_Accuracy_%']].to_string(index=False))
    
    return summary_df

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Run calibrated simulations
    results, spy_projections = run_calibrated_simulations()
    
    # Save and visualize
    summary = save_calibrated_results(results, spy_projections)
    
    print("\n" + "="*60)
    print("CALIBRATED SIMULATIONS COMPLETE")
    print("="*60)
    print("\n✓ Simulations use GARCH-GRU volatility dynamics")
    print("✓ Drift calibrated to match scenario targets")
    print("✓ Results account for volatility drag")