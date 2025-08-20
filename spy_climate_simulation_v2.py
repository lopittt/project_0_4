"""
SPY Monte Carlo Simulation with GARCH-GRU Model under Climate Scenarios
Version 2: Fixed numerical stability issues
"""

import pandas as pd
import numpy as np
import yfinance as yf
from arch import arch_model
import torch
import torch.nn as nn
from datetime import datetime, timedelta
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
    target_returns = {}
    for scenario in spy_projections.columns:
        prices = spy_projections[scenario]
        start_price = prices.iloc[0]  # 2024 price
        end_price = prices.iloc[-2] if len(prices) > 26 else prices.iloc[-1]  # 2050 price
        
        # Calculate required annual return to reach target
        years = 26
        annual_return = (end_price / start_price) ** (1/years) - 1
        target_returns[scenario] = annual_return
    
    return spy_projections, target_returns

# ============================================================
# STEP 2: TRAIN GARCH-GRU MODEL
# ============================================================

def train_garch_gru_model():
    """Train the GARCH-GRU hybrid model on historical SPY data"""
    print("Training GARCH-GRU model on historical data...")
    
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
        y.append(features[i+1, 1])  # Target is next day's GKYZ volatility
    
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
    
    # Training setup
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Simplified training loop
    epochs = 50
    batch_size = 32
    
    for epoch in range(epochs):
        model.train()
        
        # Mini-batch training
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
        
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor)
                print(f"Epoch {epoch}: Val Loss: {val_loss.item():.6f}")
    
    print("Model training completed.")
    
    # Return model and last known state for simulation
    last_sequence = spy_clean.iloc[-sequence_length:].values
    last_price = spy['Close'].iloc[-1]
    
    # Also return GARCH parameters for simulation
    garch_params = {
        'omega': garch_result.params['omega'],
        'alpha': garch_result.params['alpha[1]'],
        'beta': garch_result.params['beta[1]']
    }
    
    # Calculate historical statistics for calibration
    historical_stats = {
        'mean_return': returns_clean.mean() / 100,  # Daily return in decimal
        'mean_vol': spy_clean['garch_vol'].mean() / 100,  # Daily vol in decimal
        'vol_of_vol': spy_clean['garch_vol'].std() / 100
    }
    
    print(f"Historical daily return: {historical_stats['mean_return']*100:.4f}%")
    print(f"Historical daily volatility: {historical_stats['mean_vol']*100:.4f}%")
    
    return model, last_sequence, last_price, garch_params, historical_stats

# ============================================================
# STEP 3: MONTE CARLO SIMULATION (FIXED)
# ============================================================

def simulate_spy_paths(model, last_sequence, start_price, garch_params, 
                       target_annual_return, historical_stats, n_paths=1000, n_years=26):
    """
    Simulate SPY paths using GARCH-GRU model with scenario-adjusted drift
    Fixed version with proper volatility scaling
    """
    # Setup
    days_per_year = 252
    n_days = n_years * days_per_year
    dt = 1/days_per_year
    
    # Calculate daily drift from annual target
    daily_drift = target_annual_return / days_per_year
    
    # Initialize paths
    log_prices = np.zeros((n_paths, n_days + 1))
    log_prices[:, 0] = np.log(start_price)
    
    # Initialize volatility (use historical average as starting point)
    current_vol = historical_stats['mean_vol']
    
    # GARCH parameters
    omega = garch_params['omega'] / 10000  # Convert to decimal daily
    alpha = garch_params['alpha']
    beta = garch_params['beta']
    
    # Long-term volatility for mean reversion
    long_term_vol = np.sqrt(omega / (1 - alpha - beta))
    
    print(f"Simulating {n_paths} paths over {n_years} years...")
    print(f"Target annual return: {target_annual_return*100:.2f}%")
    print(f"Daily drift: {daily_drift*100:.4f}%")
    print(f"Starting volatility: {current_vol*100:.2f}%")
    print(f"Long-term volatility: {long_term_vol*100:.2f}%")
    
    # Storage for recent returns (for GARCH update)
    recent_returns = np.zeros(n_paths)
    
    for day in range(n_days):
        # Generate daily returns with current volatility
        # Use standard GBM: dS/S = mu*dt + sigma*dW
        daily_shocks = np.random.normal(0, 1, n_paths)
        daily_returns = daily_drift + current_vol * daily_shocks
        
        # Update log prices
        log_prices[:, day + 1] = log_prices[:, day] + daily_returns
        
        # Update volatility using GARCH(1,1) dynamics
        # sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
        avg_squared_return = np.mean(daily_returns**2)
        new_variance = omega + alpha * avg_squared_return + beta * current_vol**2
        
        # Apply bounds to prevent explosion/collapse
        new_variance = np.clip(new_variance, (0.05*long_term_vol)**2, (3*long_term_vol)**2)
        current_vol = np.sqrt(new_variance)
        
        # Store recent returns for potential GRU update
        recent_returns = daily_returns
        
        # Every 5 days, use GRU for volatility adjustment (optional refinement)
        if day % 5 == 0 and day > 20:
            # Create simplified input for GRU (using average path statistics)
            avg_recent_return = np.mean(recent_returns) * 100  # Convert to percentage
            current_gkyz = current_vol * 100  # Convert to percentage
            current_garch = current_vol * 100
            
            # Create a dummy sequence (simplified)
            input_sequence = np.array([[[avg_recent_return, current_gkyz, current_garch]] * 5])
            input_tensor = torch.FloatTensor(input_sequence)
            
            # Get GRU prediction
            model.eval()
            with torch.no_grad():
                vol_pred = model(input_tensor).numpy()[0, 0] / 100  # Convert back to decimal
                
                # Blend GARCH and GRU predictions (conservative blend)
                vol_pred = np.clip(vol_pred, 0.001, 0.1)  # Reasonable bounds
                current_vol = 0.8 * current_vol + 0.2 * vol_pred
    
    # Convert log prices back to prices
    prices = np.exp(log_prices)
    
    return prices

# ============================================================
# STEP 4: RUN SIMULATIONS FOR ALL SCENARIOS
# ============================================================

def run_climate_simulations():
    """Main function to run simulations for all climate scenarios"""
    
    print("=" * 60)
    print("SPY CLIMATE SCENARIO SIMULATIONS")
    print("=" * 60)
    
    # Load scenarios
    spy_projections, target_returns = load_climate_scenarios()
    
    # Train model
    model, last_sequence, last_price, garch_params, hist_stats = train_garch_gru_model()
    
    # Starting values (Dec 31, 2024)
    start_date = datetime(2024, 12, 31)
    start_price = 589.58  # From scenario data
    
    # Run simulations for each scenario
    results = {}
    
    for scenario in spy_projections.columns:
        print(f"\n{'='*60}")
        print(f"Simulating: {scenario}")
        print(f"{'='*60}")
        
        # Get scenario-specific target return
        target_return = target_returns[scenario]
        
        # Run Monte Carlo simulation
        paths = simulate_spy_paths(
            model=model,
            last_sequence=last_sequence,
            start_price=start_price,
            garch_params=garch_params,
            target_annual_return=target_return,
            historical_stats=hist_stats,
            n_paths=1000,
            n_years=26
        )
        
        # Calculate statistics
        final_prices = paths[:, -1]
        mean_final = np.mean(final_prices)
        std_final = np.std(final_prices)
        percentiles = np.percentile(final_prices, [5, 25, 50, 75, 95])
        
        # Calculate annual prices (year-end)
        annual_indices = [252 * i for i in range(27)]  # 0, 252, 504, ...
        annual_prices = np.mean(paths[:, annual_indices], axis=0)
        
        # Store results
        results[scenario] = {
            'paths': paths,
            'mean_final': mean_final,
            'std_final': std_final,
            'percentiles': percentiles,
            'target_2050': spy_projections.loc[2050, scenario],
            'annual_means': annual_prices
        }
        
        print(f"Simulation complete for {scenario}")
        print(f"  Target 2050 price: ${spy_projections.loc[2050, scenario]:.2f}")
        print(f"  Simulated mean 2050: ${mean_final:.2f}")
        print(f"  Difference: {(mean_final/spy_projections.loc[2050, scenario] - 1)*100:.1f}%")
        print(f"  Volatility (std): ${std_final:.2f}")
    
    return results, spy_projections

# ============================================================
# STEP 5: SAVE RESULTS AND CREATE VISUALIZATIONS
# ============================================================

def save_simulation_results(results, spy_projections):
    """Save simulation results to CSV and create summary"""
    
    # Create summary DataFrame
    summary_data = []
    
    for scenario, result in results.items():
        summary_data.append({
            'Scenario': scenario,
            'Target_2050': result['target_2050'],
            'Simulated_Mean_2050': result['mean_final'],
            'Simulated_Std_2050': result['std_final'],
            'P5': result['percentiles'][0],
            'P25': result['percentiles'][1],
            'P50': result['percentiles'][2],
            'P75': result['percentiles'][3],
            'P95': result['percentiles'][4],
            'Match_Accuracy_%': (result['mean_final']/result['target_2050'] - 1)*100
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save summary
    summary_df.to_csv('climate_simulation_summary.csv', index=False)
    print("\nSummary saved to climate_simulation_summary.csv")
    
    # Save annual averages for each scenario
    annual_data = {}
    years = list(range(2024, 2051))
    
    for scenario, result in results.items():
        annual_data[scenario] = result['annual_means'][:27]  # 2024-2050
    
    annual_df = pd.DataFrame(annual_data, index=years)
    annual_df.to_csv('annual_average_prices.csv')
    print("Annual average prices saved to annual_average_prices.csv")
    
    # Save sample paths for each scenario (first 100 paths)
    for scenario, result in results.items():
        scenario_clean = scenario.replace(" ", "_").replace("°", "")
        paths_df = pd.DataFrame(result['paths'][:100].T)
        paths_df.to_csv(f'paths_{scenario_clean}.csv', index=False)
    
    print("Sample paths saved for each scenario")
    
    # Print final summary
    print("\n" + "="*100)
    print("SIMULATION SUMMARY")
    print("="*100)
    print(summary_df.to_string(index=False))
    
    return summary_df

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Run simulations
    results, spy_projections = run_climate_simulations()
    
    # Save results
    summary = save_simulation_results(results, spy_projections)
    
    print("\n" + "="*60)
    print("CLIMATE SCENARIO SIMULATIONS COMPLETE")
    print("="*60)
    print("\nKey insights:")
    print("- Simulations incorporate GARCH-GRU volatility dynamics")
    print("- Each scenario has different drift to match 2050 targets")
    print("- Results show distribution of possible paths")