import pandas as pd
import numpy as np
import yfinance as yf
from arch import arch_model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
import warnings
import random
import io
import matplotlib.pyplot as plt
import time

# Suppress warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION AND SEED SETTING
# ============================================================

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Configuration (from the provided script)
GARCH_WINDOW = 504
GKYZ_N = 10
SEQUENCE_LENGTH = 5
MINIMAL_HIDDEN_DIM = 4

# Simulation Parameters
TRAIN_END_DATE = datetime(2024, 12, 31)
SIM_END_DATE = datetime(2050, 12, 31)
# Number of Monte Carlo paths for robust statistical averaging
N_SIMULATIONS = 1000 

# ============================================================
# GRU MODEL DEFINITION (From gru_minimal_core_1day_enhanced.py)
# ============================================================

class GARCHGRUHybrid(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=MINIMAL_HIDDEN_DIM, output_dim=1, dropout=0.3):
        super(GARCHGRUHybrid, self).__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_output = gru_out[:, -1, :]
        last_output = self.dropout(last_output)
        output = self.fc(last_output)
        return output

# ============================================================
# DATA PREPARATION FUNCTIONS (From gru_minimal_core_1day_enhanced.py)
# ============================================================

def calculate_gkyz_volatility(data, n=GKYZ_N, scaling_window=GARCH_WINDOW):
    """Calculate Garman-Klass-Yang-Zhang volatility estimator (GKYZ) with Fiszeder scaling."""
    open_price = data['Open']
    high_price = data['High']
    low_price = data['Low']
    close_price = data['Close']
    close_prev = close_price.shift(1)
    
    term1 = np.log(open_price / close_prev) ** 2
    term2 = 0.5 * np.log(high_price / low_price) ** 2
    term3 = (2 * np.log(2) - 1) * np.log(close_price / open_price) ** 2
    
    gkyz_squared = (term1 + term2 - term3).rolling(n).mean()
    gkyz = np.sqrt(gkyz_squared)
    
    # Fiszeder Scaling
    returns = np.log(data['Close'] / data['Close'].shift(1))
    valid_data = pd.concat([returns, gkyz], axis=1).dropna()
    
    if len(valid_data) < scaling_window:
        return gkyz * 100

    initial_sample = valid_data.iloc[:scaling_window]
    initial_returns = initial_sample.iloc[:, 0]
    initial_gkyz = initial_sample.iloc[:, 1]

    a = np.sqrt(np.mean(initial_returns**2))
    b = np.sqrt(np.mean(initial_gkyz**2))
    
    scaling_factor = a / b if b != 0 else 1
    scaled_gkyz = gkyz * scaling_factor * 100
    
    return scaled_gkyz

def generate_rolling_garch_forecasts(returns, window_size=GARCH_WINDOW):
    """Generates 1-day ahead GARCH(1,1) forecasts using a rolling window (for training)."""
    print(f"\nGenerating GARCH(1,1) forecasts (Rolling window size: {window_size}). This is computationally intensive.")
    start_time = time.time()
    
    returns_clean = returns.dropna()
    forecasts = pd.Series(index=returns_clean.index, dtype=float)
    
    for i in range(window_size, len(returns_clean)):
        train_data = returns_clean.iloc[i-window_size:i]
            
        try:
            model = arch_model(train_data, vol='GARCH', p=1, q=1, dist='normal', mean='Zero')
            res = model.fit(disp='off', show_warning=False)
            fcast = res.forecast(horizon=1)
            # Forecast for time i (made at i-1)
            forecasts.iloc[i] = np.sqrt(fcast.variance.values[-1, 0])
            
        except Exception as e:
            if i > window_size and not np.isnan(forecasts.iloc[i-1]):
                 forecasts.iloc[i] = forecasts.iloc[i-1] # Persistence fallback
            else:
                forecasts.iloc[i] = train_data.std() # Historical volatility fallback

        if (i - window_size + 1) % 1000 == 0:
            print(f"Processed {i - window_size + 1} forecasts...")

    end_time = time.time()
    print(f"GARCH forecasting complete. Time taken: {(end_time - start_time)/60:.2f} minutes.")
    return forecasts

def create_sequences(data, seq_len=SEQUENCE_LENGTH):
    """Create sequences for GRU training."""
    features = data.values
    X, y = [], []
    for i in range(seq_len, len(features)):
        X.append(features[i-seq_len:i])
        y.append(features[i, 1]) # GKYZ volatility is at index 1
    return np.array(X), np.array(y)

# ============================================================
# MODEL TRAINING FUNCTION
# ============================================================

def train_garch_gru_hybrid():
    """
    Trains the GARCH-GRU hybrid model and returns necessary components for simulation.
    """
    print("=" * 60)
    print("PHASE 1: TRAINING GARCH-GRU HYBRID MODEL (Historical Data up to 2024)")
    print("=" * 60)
    
    # STEP 1: FETCH DATA
    print(f"\nFetching SPY data up to {TRAIN_END_DATE.date()}...")
    # Fetch up to TRAIN_END_DATE (inclusive by adding 1 day to end param)
    spy_data = yf.download('SPY', 
                          start=datetime(2008, 1, 1), 
                          end=TRAIN_END_DATE + timedelta(days=1), 
                          progress=False, 
                          auto_adjust=False)
    
    spy = spy_data.copy()
    # Ensure data is truncated exactly if yfinance downloaded extra
    spy = spy.loc[:TRAIN_END_DATE]

    print(f"Downloaded {len(spy)} trading days. Last day: {spy.index[-1].date()}")

    # STEP 2: CALCULATE RETURNS AND GKYZ VOLATILITY
    # Scaled by 100 for GARCH convention
    spy['returns'] = 100 * np.log(spy['Close'] / spy['Close'].shift(1))
    spy['gkyz_vol'] = calculate_gkyz_volatility(spy)
    
    # STEP 3: GENERATE GARCH VOLATILITY FORECASTS (Required for training features)
    spy['garch_forecast'] = generate_rolling_garch_forecasts(spy['returns'])
    
    # STEP 4: PREPARE DATA FOR ML
    features_list = ['returns', 'gkyz_vol', 'garch_forecast']
    data_clean = spy[features_list].dropna()
    # Focus modeling period post-2010
    data_modeling = data_clean[data_clean.index >= datetime(2010, 1, 1)].copy()

    # Split data (60/20/20 split for training)
    N = len(data_modeling)
    train_end = int(N * 0.6)
    val_end = int(N * 0.8)
    
    train_data = data_modeling.iloc[:train_end]
    
    # Feature Scaling
    scaler = StandardScaler()
    scaler.fit(train_data)
    
    def apply_scaling(df):
        return pd.DataFrame(scaler.transform(df), columns=df.columns, index=df.index)

    # Scale the entire dataset for sequence creation
    data_scaled = apply_scaling(data_modeling)
    
    # STEP 5: CREATE SEQUENCES
    X, y_scaled = create_sequences(data_scaled)
    
    # Align sequences with the split points
    X_train = X[:train_end-SEQUENCE_LENGTH]
    y_train_scaled = y_scaled[:train_end-SEQUENCE_LENGTH]
    X_val = X[train_end-SEQUENCE_LENGTH:val_end-SEQUENCE_LENGTH]
    y_val_scaled = y_scaled[train_end-SEQUENCE_LENGTH:val_end-SEQUENCE_LENGTH]
    
    # STEP 6: BUILD AND TRAIN HYBRID MODEL
    print("\nTraining hybrid model...")
    model = GARCHGRUHybrid(input_dim=3, hidden_dim=MINIMAL_HIDDEN_DIM, output_dim=1, dropout=0.3)
    
    # Setup tensors and loaders
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train_scaled).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val_scaled).reshape(-1, 1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Training loop
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    epochs = 100; patience = 15; best_val_loss = float('inf'); best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        val_loss /= len(val_dataset)
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}. Best Val Loss: {best_val_loss:.6f}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # ============================================================
    # PREPARE SIMULATION INPUTS (GARCH Recursion Parameters)
    # ============================================================
    
    # Estimate GARCH parameters using the most recent GARCH_WINDOW days for simulation recursion
    print("\nEstimating GARCH parameters on the last historical window for simulation recursion...")
    returns_for_garch = spy['returns'].dropna().iloc[-GARCH_WINDOW:]
    garch_model_sim = arch_model(returns_for_garch, vol='GARCH', p=1, q=1, dist='normal', mean='Zero')
    garch_res = garch_model_sim.fit(disp='off')
    garch_params = garch_res.params
    omega, alpha, beta = garch_params['omega'], garch_params['alpha[1]'], garch_params['beta[1]']
    print(f"GARCH Parameters: omega={omega:.6f}, alpha={alpha:.4f}, beta={beta:.4f}")

    # Get initial state (history) for GRU input (last SEQUENCE_LENGTH days)
    initial_history = data_modeling.iloc[-SEQUENCE_LENGTH:]
    
    # Get starting price
    start_price = spy.loc[TRAIN_END_DATE]['Close']
    if isinstance(start_price, pd.Series):
        start_price = float(start_price.iloc[0])
    else:
        start_price = float(start_price)
    print(f"Starting SPY price on {TRAIN_END_DATE.date()}: {start_price:.2f}")

    # Get initial GARCH variance for recursion
    # This is the conditional variance of the last historical day (T_hist)
    initial_garch_variance = garch_res.conditional_volatility.iloc[-1]**2

    simulation_inputs = {
        'model': model,
        'scaler': scaler,
        'garch_params': {'omega': omega, 'alpha': alpha, 'beta': beta},
        'initial_history': initial_history,
        'start_price': start_price,
        'initial_garch_variance': initial_garch_variance
    }
    
    return simulation_inputs

# ============================================================
# CLIMATE SCENARIO DATA PROCESSING (Log-Linear Interpolation)
# ============================================================

def process_climate_scenarios(csv_filepath, start_price):
    """
    Processes the climate scenario CSV file and interpolates daily expected returns.
    Uses log-linear interpolation between annual points.
    """
    climate_data_df = pd.read_csv(csv_filepath)
    
    # Filter data up to the simulation end year
    climate_data_df = climate_data_df[climate_data_df['Year'] <= SIM_END_DATE.year]

    # Define the simulation timeline (Business days)
    # Start the day after the training ends
    SIM_START_DATE = TRAIN_END_DATE + timedelta(days=1)
    daily_index = pd.bdate_range(start=SIM_START_DATE, end=SIM_END_DATE)
    
    scenario_daily_returns = {}

    for scenario_name in climate_data_df['Scenario'].unique():
        scenario_df = climate_data_df[climate_data_df['Scenario'] == scenario_name].copy()
        
        # Assume year-end prices for interpolation anchors
        scenario_df['Date'] = pd.to_datetime(scenario_df['Year'].astype(str) + '-12-31')
        scenario_df = scenario_df.set_index('Date')[['SPY_Price']]
        
        # Anchor the start of the simulation (TRAIN_END_DATE)
        # We must ensure the scenario trajectory starts at the actual historical price (start_price)
        
        # Identify the base price in the scenario data corresponding to the start year (e.g., 2024)
        start_year_anchor = pd.to_datetime(f"{TRAIN_END_DATE.year}-12-31")
        if start_year_anchor in scenario_df.index:
            scenario_base_price = scenario_df.loc[start_year_anchor]['SPY_Price']
            # Rebase the entire scenario trajectory
            scaling_factor = start_price / scenario_base_price
            scenario_df['SPY_Price'] = scenario_df['SPY_Price'] * scaling_factor
        else:
            # If the starting year anchor is missing, insert it
             scenario_df.loc[TRAIN_END_DATE] = start_price
             scenario_df = scenario_df.sort_index()

        # Ensure the TRAIN_END_DATE is present in the index for correct interpolation start
        if TRAIN_END_DATE not in scenario_df.index:
             scenario_df.loc[TRAIN_END_DATE] = start_price
             scenario_df = scenario_df.sort_index()

        # Reindex and interpolate
        combined_index = scenario_df.index.union(daily_index)
        daily_scenario = scenario_df.reindex(combined_index).sort_index()
        
        # Log-linear interpolation
        daily_scenario['Log_SPY_Price'] = np.log(daily_scenario['SPY_Price'])
        # Use 'time' interpolation for DatetimeIndex
        daily_scenario['Log_SPY_Price'] = daily_scenario['Log_SPY_Price'].interpolate(method='time')
        
        # Calculate expected daily log returns (μ_s_t) (Decimal)
        expected_returns_full = daily_scenario['Log_SPY_Price'].diff()

        # Filter to the simulation period (daily_index)
        expected_returns = expected_returns_full.reindex(daily_index)
        
        scenario_daily_returns[scenario_name] = expected_returns
    
    return scenario_daily_returns

# ============================================================
# SIMULATION FUNCTION (Vectorized Monte Carlo)
# ============================================================

def run_simulation(simulation_inputs, scenario_returns, scenario_name):
    """Runs the Monte Carlo simulation for a given scenario using vectorized operations."""
    print(f"\nRunning simulation for scenario: '{scenario_name}' (Paths: {N_SIMULATIONS})")
    
    # Extract inputs
    model = simulation_inputs['model']
    scaler = simulation_inputs['scaler']
    garch_params = simulation_inputs['garch_params']
    start_price = simulation_inputs['start_price']
    omega, alpha, beta = garch_params['omega'], garch_params['alpha'], garch_params['beta']
    
    # Scaler parameters for target (gkyz_vol, index 1)
    target_mean = scaler.mean_[1]
    target_std = scaler.scale_[1]

    # Simulation time horizon
    daily_returns = scenario_returns[scenario_name].dropna()
    total_days = len(daily_returns)
    
    if total_days == 0:
        print("No valid return data for this scenario.")
        return None

    # Initialize simulation paths
    price_paths = np.zeros((total_days, N_SIMULATIONS))
    
    # Initialize history buffer (SEQUENCE_LENGTH, N_SIMULATIONS, 3 features)
    # Features: returns (x100), gkyz_vol (x100), garch_forecast (x100)
    history = np.zeros((SEQUENCE_LENGTH, N_SIMULATIONS, 3))
    initial_history_df = simulation_inputs['initial_history']
    for i in range(SEQUENCE_LENGTH):
        # Replicate the initial history across all simulation paths
        history[i, :, :] = initial_history_df.iloc[i].values
        
    # Initialize GARCH variance for recursion (Shape: N_SIMULATIONS)
    # This tracks the variance (sigma^2_{t-1}) (scaled x100^2)
    current_garch_variance = np.full(N_SIMULATIONS, simulation_inputs['initial_garch_variance'])

    model.eval()
    
    # --- Daily Simulation Loop ---
    for t in range(total_days):
        # Day t
        
        # 1. Calculate GARCH forecast for day t using recursion (sigma^2_t)
        # sigma^2_t = omega + alpha * R^2_{t-1} + beta * sigma^2_{t-1}
        # R_{t-1} is the last return in the history buffer (index 0)
        last_return = history[-1, :, 0]
        # Update variance using the previous day's return and variance
        current_garch_variance = omega + alpha * (last_return**2) + beta * current_garch_variance
        # Ensure variance remains positive
        current_garch_variance = np.maximum(1e-6, current_garch_variance)
        
        # GARCH forecast for day t (sigma_t) (scaled x100)
        current_garch_forecast = np.sqrt(current_garch_variance)

        # 2. Prepare GRU input sequence (t-SeqLen to t-1)
        # History needs to be scaled. Reshape for scaling: (SEQUENCE_LENGTH * N_SIMULATIONS, 3)
        history_reshaped = history.reshape(-1, 3)
        
        # Apply scaling (Note: sklearn scaler expects 2D input)
        history_scaled = scaler.transform(history_reshaped)
        
        # Reshape for PyTorch (N_SIMULATIONS, SEQUENCE_LENGTH, 3)
        gru_input = history_scaled.reshape(SEQUENCE_LENGTH, N_SIMULATIONS, 3).transpose(1, 0, 2)
        gru_input_tensor = torch.FloatTensor(gru_input)
        
        # 3. Forecast volatility (V_t) using GRU
        with torch.no_grad():
            V_scaled = model(gru_input_tensor).numpy().flatten()
        
        # Inverse transform and ensure positivity (scaled x100)
        V = (V_scaled * target_std) + target_mean
        V = np.maximum(0.01, V)

        # 4. Calculate drift (D_t) with Ito adjustment
        # Get the expected daily log return (decimal) from the interpolated scenario path
        mu_daily = daily_returns.iloc[t] 
        
        # Calculate the drift for the log process (D_t), ensuring correct scaling.
        # The model uses returns and volatility scaled by 100.
        # D_t (x100) = (100 * mu_daily) - 0.5 * V_t^2 / 100
        drift_term = 100 * mu_daily
        # V is already scaled (x100). V^2 is (x100^2). Dividing by 100 scales it back to (x100).
        convexity_adjustment = 0.5 * (V**2) / 100
        D = drift_term - convexity_adjustment
        
        # 5. Simulate Return (R_t) (scaled x100)
        Z = np.random.normal(0, 1, N_SIMULATIONS)
        R = D + V * Z
        
        # 6. Update Price
        if t == 0:
            previous_price = start_price
        else:
            previous_price = price_paths[t-1, :]
            
        # Price_t = Price_{t-1} * exp(R_t / 100)
        price_paths[t, :] = previous_price * np.exp(R / 100)
        
        # 7. Update History buffer for the next step (t+1)
        
        # GKYZ Proxy: Use the forecasted volatility (V_t) as the proxy for realized volatility
        gkyz_proxy = V
        
        # Create the new history entry for day t
        # Contains: R_t, GKYZ_proxy_t, GARCH_forecast_t (all x100)
        new_history_entry = np.stack([R, gkyz_proxy, current_garch_forecast], axis=1)
        
        # Roll history forward
        history[:-1, :, :] = history[1:, :, :]
        history[-1, :, :] = new_history_entry

        if (t+1) % 2000 == 0:
            print(f"Simulated {t+1}/{total_days} days...")

    simulated_prices_df = pd.DataFrame(price_paths, index=daily_returns.index)
    
    return simulated_prices_df

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    
    # 1. Train the model and get simulation inputs
    # WARNING: This step is computationally intensive (takes several minutes).
    simulation_inputs = train_garch_gru_hybrid()
    
    # 2. Process Climate Scenarios
    # Load climate scenario data from CSV file
    climate_scenarios_file = 'climate_scenarios.csv'
    print(f"\nLoading climate scenarios from {climate_scenarios_file}")
    
    # Process scenarios using log-linear interpolation
    scenario_daily_returns = process_climate_scenarios(climate_scenarios_file, simulation_inputs['start_price'])
    
    # 3. Run Simulations
    print("\n" + "=" * 60)
    print("PHASE 2: STARTING MONTE CARLO SIMULATIONS")
    print("=" * 60)
    
    all_simulations = {}
    scenario_names = scenario_daily_returns.keys()
    
    start_time = time.time()
    for scenario in scenario_names:
        simulated_prices = run_simulation(simulation_inputs, scenario_daily_returns, scenario)
        if simulated_prices is not None:
            all_simulations[scenario] = simulated_prices
    
    end_time = time.time()
    print(f"\nTotal simulation time: {(end_time - start_time):.2f} seconds.")

    # 4. Analyze and Visualize Results
    print("\n" + "=" * 60)
    print("PHASE 3: RESULTS ANALYSIS")
    print("=" * 60)
    
    # Calculate the average path for each scenario
    average_paths = {}
    for scenario, prices in all_simulations.items():
        average_paths[scenario] = prices.mean(axis=1)
        
    average_paths_df = pd.DataFrame(average_paths)
    
    # Print final prices
    print("\nAverage Simulated SPY Price at the end of the period (2050-12-31):")
    # Use iloc[-1] as the exact date might vary slightly due to business day conventions
    final_prices = average_paths_df.iloc[-1].sort_values(ascending=False)
    print(final_prices.round(2))
    
    # ============================================================
    # LOAD ORIGINAL SCENARIO PROJECTIONS FOR COMPARISON
    # ============================================================
    
    def load_scenario_projections(csv_filepath, start_price):
        """Load and process the original scenario projections for plotting."""
        climate_data = pd.read_csv(csv_filepath)
        climate_data = climate_data[climate_data['Year'] <= SIM_END_DATE.year]
        
        scenario_projections = {}
        
        for scenario_name in climate_data['Scenario'].unique():
            scenario_df = climate_data[climate_data['Scenario'] == scenario_name].copy()
            
            # Create date index for year-end points
            scenario_df['Date'] = pd.to_datetime(scenario_df['Year'].astype(str) + '-12-31')
            scenario_df = scenario_df.set_index('Date')[['SPY_Price']]
            
            # Rebase to match the starting price
            start_year_anchor = pd.to_datetime(f"{TRAIN_END_DATE.year}-12-31")
            if start_year_anchor in scenario_df.index:
                scenario_base_price = scenario_df.loc[start_year_anchor]['SPY_Price']
                scaling_factor = start_price / scenario_base_price
                scenario_df['SPY_Price'] = scenario_df['SPY_Price'] * scaling_factor
            
            # Add the actual start date/price
            if TRAIN_END_DATE not in scenario_df.index:
                scenario_df.loc[TRAIN_END_DATE] = start_price
                scenario_df = scenario_df.sort_index()
            
            scenario_projections[scenario_name] = scenario_df['SPY_Price']
        
        return scenario_projections
    
    # Load original scenario projections
    scenario_projections = load_scenario_projections(climate_scenarios_file, simulation_inputs['start_price'])
    
    # ============================================================
    # CREATE COMPARISON PLOTS (2x3 MATRIX LAYOUT)
    # ============================================================
    
    print("\nCreating comparison plots...")
    
    # Create figure with 2x3 subplots (landscape orientation)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'SPY Climate Scenarios: Average Simulated Path vs Scenario Projection\n(N={N_SIMULATIONS} Monte Carlo paths)', 
                 fontsize=16, fontweight='bold')
    
    # Flatten axes for easier iteration
    axes = axes.flatten()
    
    # Define scenario order for consistent plotting
    scenario_order = ['Baseline', 'Below 2°C', 'Delayed transition', 
                      'Net Zero 2050', 'Disorderly', 'Current Policies']
    
    # Plot each scenario
    for idx, scenario in enumerate(scenario_order):
        if idx < len(axes) and scenario in average_paths_df.columns:
            ax = axes[idx]
            
            # Plot average simulated path
            ax.plot(average_paths_df.index, average_paths_df[scenario], 
                   label='Avg Simulated Path', color='blue', linewidth=2, alpha=0.8)
            
            # Plot original scenario projection
            if scenario in scenario_projections:
                proj_data = scenario_projections[scenario]
                ax.scatter(proj_data.index, proj_data.values, 
                          label='Scenario Projection', color='red', s=30, marker='o', zorder=5)
                # Connect the projection points with a dashed line
                ax.plot(proj_data.index, proj_data.values, 
                       color='red', linestyle='--', alpha=0.5, linewidth=1)
            
            # Formatting
            ax.set_title(f'{scenario}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Date', fontsize=10)
            ax.set_ylabel('SPY Price (USD)', fontsize=10)
            ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.3)
            ax.legend(loc='upper left', fontsize=9)
            
            # Format x-axis to show years
            ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(5))
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y'))
            ax.tick_params(axis='x', rotation=45)
            
            # Add final price annotations
            final_sim_price = average_paths_df[scenario].iloc[-1]
            ax.text(0.95, 0.95, f'Final Avg: ${final_sim_price:.0f}', 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=9)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # Save the figure
    output_filename = 'spy_scenario_comparison.png'
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"\nComparison plot saved as '{output_filename}'")
    plt.close(fig)  # Close figure instead of showing
    
    # ============================================================
    # CREATE INDIVIDUAL PATHS PLOTS (10 paths per scenario)
    # ============================================================
    
    print("\nCreating individual paths plots...")
    
    # Create figure with 2x3 subplots for individual paths
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 12))
    fig2.suptitle(f'SPY Climate Scenarios: Individual Simulated Paths vs Scenario Projection\n(Showing 10 sample paths from {N_SIMULATIONS} Monte Carlo simulations)', 
                  fontsize=16, fontweight='bold')
    
    # Flatten axes for easier iteration
    axes2 = axes2.flatten()
    
    # Number of individual paths to show
    N_PATHS_TO_SHOW = 10
    
    # Plot each scenario with individual paths
    for idx, scenario in enumerate(scenario_order):
        if idx < len(axes2) and scenario in all_simulations:
            ax = axes2[idx]
            
            # Get the full simulation data for this scenario
            full_paths = all_simulations[scenario]
            
            # Randomly sample 10 paths to display
            np.random.seed(42)  # For reproducibility
            sampled_indices = np.random.choice(full_paths.shape[1], N_PATHS_TO_SHOW, replace=False)
            
            # Plot individual simulated paths
            for i, path_idx in enumerate(sampled_indices):
                ax.plot(full_paths.index, full_paths.iloc[:, path_idx], 
                       color='blue', alpha=0.3, linewidth=0.8, 
                       label='Simulated Paths' if i == 0 else '')
            
            # Plot original scenario projection
            if scenario in scenario_projections:
                proj_data = scenario_projections[scenario]
                ax.scatter(proj_data.index, proj_data.values, 
                          label='Scenario Projection', color='red', s=40, marker='o', zorder=5)
                # Connect the projection points with a dashed line
                ax.plot(proj_data.index, proj_data.values, 
                       color='red', linestyle='--', alpha=0.7, linewidth=2)
            
            # Formatting
            ax.set_title(f'{scenario}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Date', fontsize=10)
            ax.set_ylabel('SPY Price (USD)', fontsize=10)
            ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.3)
            ax.legend(loc='upper left', fontsize=9)
            
            # Format x-axis to show years
            ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(5))
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y'))
            ax.tick_params(axis='x', rotation=45)
            
            # Add statistics annotation
            final_prices_sample = full_paths.iloc[-1, sampled_indices]
            mean_final = final_prices_sample.mean()
            std_final = final_prices_sample.std()
            ax.text(0.95, 0.95, f'Sample Mean: ${mean_final:.0f}\nSample Std: ${std_final:.0f}', 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=9)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # Save the figure
    output_filename2 = 'spy_scenario_individual_paths.png'
    plt.savefig(output_filename2, dpi=150, bbox_inches='tight')
    print(f"Individual paths plot saved as '{output_filename2}'")
    plt.close(fig2)  # Close figure instead of showing
    
    # Original visualization plots (commented out as requested for single PNG)
    # plt.figure(figsize=(14, 8))
    # for scenario in average_paths_df.columns:
    #     plt.plot(average_paths_df.index, average_paths_df[scenario], label=scenario)
    # 
    # plt.title(f'Average Simulated SPY Price Paths (GARCH-GRU Hybrid, N={N_SIMULATIONS})')
    # plt.xlabel('Date')
    # plt.ylabel('SPY Price (USD)')
    # plt.legend()
    # plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    # plt.show()

    # # Visualization (Log Scale)
    # plt.figure(figsize=(14, 8))
    # for scenario in average_paths_df.columns:
    #     plt.plot(average_paths_df.index, average_paths_df[scenario], label=scenario)
    # 
    # plt.title(f'Average Simulated SPY Price Paths (Log Scale)')
    # plt.xlabel('Date')
    # plt.ylabel('SPY Price (Log Scale)')
    # plt.yscale('log')
    # plt.legend()
    # plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    # plt.show()