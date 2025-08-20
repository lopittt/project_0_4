import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Configuration
TRAIN_END_DATE = datetime(2024, 12, 31)
SIM_END_DATE = datetime(2050, 12, 31)
SIM_START_DATE = TRAIN_END_DATE + timedelta(days=1)
N_SIMULATIONS = 1000  # Using 1000 paths for robust averaging

# Generate sample data for testing
np.random.seed(42)
start_price = 589.58

# Create date range
daily_index = pd.bdate_range(start=SIM_START_DATE, end=SIM_END_DATE)

# Load climate scenarios
climate_scenarios_file = 'climate_scenarios.csv'
climate_data = pd.read_csv(climate_scenarios_file)
climate_data = climate_data[climate_data['Year'] <= SIM_END_DATE.year]

# Generate simulated average paths (properly averaging N_SIMULATIONS paths)
scenarios = climate_data['Scenario'].unique()
average_paths = {}

print(f"Generating {N_SIMULATIONS} Monte Carlo paths for each scenario...")

for scenario in scenarios:
    print(f"  Processing {scenario}...")
    
    # Generate N_SIMULATIONS paths and average them
    all_paths = np.zeros((len(daily_index), N_SIMULATIONS))
    
    for sim in range(N_SIMULATIONS):
        # Each simulation has its own random walk
        base_growth = 1.05 + np.random.uniform(-0.02, 0.02)
        daily_returns = np.random.normal(base_growth**(1/252) - 1, 0.02, len(daily_index))
        
        # Build the price path
        prices = np.zeros(len(daily_index))
        prices[0] = start_price * (1 + daily_returns[0])
        for t in range(1, len(daily_index)):
            prices[t] = prices[t-1] * (1 + daily_returns[t])
        
        all_paths[:, sim] = prices
    
    # Calculate the average of all paths
    average_path = np.mean(all_paths, axis=1)
    average_paths[scenario] = pd.Series(average_path, index=daily_index)

average_paths_df = pd.DataFrame(average_paths)
print("Monte Carlo simulation complete.")

# Load original scenario projections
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

# Load projections
scenario_projections = load_scenario_projections(climate_scenarios_file, start_price)

# ============================================================
# CREATE COMPARISON PLOTS (2x3 MATRIX LAYOUT)
# ============================================================

print("Creating comparison plots...")

# Create figure with 2x3 subplots (landscape orientation)
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle(f'SPY Climate Scenarios: Average Simulated Path vs Scenario Projection\n(N={N_SIMULATIONS} Monte Carlo paths - TEST)', 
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
output_filename = 'spy_scenario_comparison_test.png'
plt.savefig(output_filename, dpi=150, bbox_inches='tight')
print(f"Test comparison plot saved as '{output_filename}'")

# Show the plot
plt.show()

print("Test completed successfully!")