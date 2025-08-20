"""
SPY Monte Carlo Simulation with GARCH-GRU Model under Climate Scenarios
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
    
    # Calculate annualized growth rates for each scenario
    growth_rates = {}
    for scenario in spy_projections.columns:
        prices = spy_projections[scenario]
        # Calculate year-over-year growth rates
        returns = prices.pct_change().dropna()
        growth_rates[scenario] = returns
    
    return spy_projections, growth_rates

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
        'mean_return': returns_clean.mean() / 100,  # Convert back to decimal
        'mean_vol': spy_clean['gkyz_vol'].mean() / 100,
        'vol_of_vol': spy_clean['gkyz_vol'].std() / 100
    }
    
    return model, last_sequence, last_price, garch_params, historical_stats

# ============================================================
# STEP 3: MONTE CARLO SIMULATION
# ============================================================

def simulate_spy_paths(model, last_sequence, start_price, garch_params, 
                       scenario_growth_rates, n_paths=1000, n_years=26):
    """
    Simulate SPY paths using GARCH-GRU model with scenario-adjusted drift
    """
    # Setup
    days_per_year = 252
    n_days = n_years * days_per_year
    dt = 1/days_per_year
    
    # Initialize paths
    prices = np.zeros((n_paths, n_days + 1))
    prices[:, 0] = start_price
    
    # Initialize volatility tracking
    current_vol = last_sequence[-1, 2] / 100  # Last GARCH vol in decimal
    
    # Convert scenario growth rates to daily
    if isinstance(scenario_growth_rates, pd.Series):
        annual_growth = scenario_growth_rates.mean()
    else:
        annual_growth = np.mean(scenario_growth_rates)
    daily_drift = annual_growth / days_per_year
    
    # Storage for features
    returns_history = []
    gkyz_history = []
    garch_history = []
    
    print(f"Simulating {n_paths} paths over {n_years} years...")
    print(f"Scenario-adjusted annual drift: {annual_growth*100:.2f}%")
    
    for day in range(n_days):
        # Get year for scenario adjustment
        year_idx = day // days_per_year
        
        # Adjust drift based on scenario year (if available)
        if isinstance(scenario_growth_rates, pd.Series) and year_idx < len(scenario_growth_rates):
            year_drift = scenario_growth_rates.iloc[year_idx] / days_per_year
        else:
            year_drift = daily_drift
        
        # Update GARCH volatility
        omega = garch_params['omega']
        alpha = garch_params['alpha']
        beta = garch_params['beta']
        
        # Generate returns with current volatility
        daily_returns = np.random.normal(year_drift, current_vol, n_paths)
        
        # Update prices
        prices[:, day + 1] = prices[:, day] * np.exp(daily_returns)
        
        # Update volatility using GARCH dynamics
        current_vol = np.sqrt(omega + alpha * daily_returns**2 + beta * current_vol**2)
        current_vol = np.mean(current_vol)  # Use average vol for next step
        
        # Every 5 days, potentially use GRU for volatility forecast
        if day % 5 == 0 and day > 0:
            # Prepare input sequence (simplified - using aggregate statistics)
            if len(returns_history) >= 5:
                recent_returns = returns_history[-5:]
                recent_gkyz = gkyz_history[-5:] if gkyz_history else [current_vol * 100] * 5
                recent_garch = garch_history[-5:] if garch_history else [current_vol * 100] * 5
                
                # Create input tensor
                input_features = np.array([[
                    [r * 100, g, v] for r, g, v in 
                    zip(recent_returns, recent_gkyz, recent_garch)
                ]])
                
                input_tensor = torch.FloatTensor(input_features)
                
                # Get GRU prediction
                model.eval()
                with torch.no_grad():
                    vol_pred = model(input_tensor).numpy()[0, 0] / 100
                    # Blend GARCH and GRU predictions
                    current_vol = 0.7 * current_vol + 0.3 * vol_pred
        
        # Store history
        avg_return = daily_returns.mean()
        returns_history.append(avg_return)
        garch_history.append(current_vol * 100)
        
        # Simplified GKYZ calculation
        if day > 10:
            recent_rets = returns_history[-10:]
            gkyz_vol = np.std(recent_rets) * 100
            gkyz_history.append(gkyz_vol)
    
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
    spy_projections, growth_rates = load_climate_scenarios()
    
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
        
        # Get scenario-specific growth rates
        scenario_rates = growth_rates[scenario]
        
        # Run Monte Carlo simulation
        paths = simulate_spy_paths(
            model=model,
            last_sequence=last_sequence,
            start_price=start_price,
            garch_params=garch_params,
            scenario_growth_rates=scenario_rates,
            n_paths=1000,
            n_years=26
        )
        
        # Calculate statistics
        final_prices = paths[:, -1]
        mean_final = np.mean(final_prices)
        std_final = np.std(final_prices)
        percentiles = np.percentile(final_prices, [5, 25, 50, 75, 95])
        
        # Store results
        results[scenario] = {
            'paths': paths,
            'mean_final': mean_final,
            'std_final': std_final,
            'percentiles': percentiles,
            'target_2050': spy_projections.loc[2050, scenario]
        }
        
        print(f"Simulation complete for {scenario}")
        print(f"  Target 2050 price: ${spy_projections.loc[2050, scenario]:.2f}")
        print(f"  Simulated mean 2050: ${mean_final:.2f}")
        print(f"  Difference: {(mean_final/spy_projections.loc[2050, scenario] - 1)*100:.1f}%")
    
    return results, spy_projections

# ============================================================
# STEP 5: SAVE RESULTS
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
            'Match_Accuracy': (result['mean_final']/result['target_2050'] - 1)*100
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save summary
    summary_df.to_csv('climate_simulation_summary.csv', index=False)
    print("\nSummary saved to climate_simulation_summary.csv")
    
    # Save sample paths for each scenario
    for scenario, result in results.items():
        # Save first 100 paths as example
        paths_df = pd.DataFrame(result['paths'][:100].T)
        paths_df.to_csv(f'paths_{scenario.replace(" ", "_")}.csv', index=False)
    
    print("Sample paths saved for each scenario")
    
    # Print final summary
    print("\n" + "="*80)
    print("SIMULATION SUMMARY")
    print("="*80)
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