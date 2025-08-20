import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Read the Excel file
df = pd.read_excel('ML_Dataset_Absolute_Differences_From_2024_Rebased.xlsx')

# Show unique scenarios
print('=== Available Climate Scenarios ===')
scenarios = df['Scenario'].unique()
print('Scenarios:', list(scenarios))
print('\nNumber of scenarios:', len(scenarios))

# Show year range
print('\n=== Year Range ===')
print('Years:', df['Year'].min(), 'to', df['Year'].max())
print('Number of years per scenario:', df.groupby('Scenario')['Year'].count().iloc[0])

# Show SPY projections for each scenario
print('\n=== SPY Price at Key Years by Scenario ===')
key_years = [2024, 2030, 2040, 2050]
for scenario in scenarios:
    scenario_data = df[df['Scenario'] == scenario]
    print(f'\n{scenario}:')
    for year in key_years:
        year_data = scenario_data[scenario_data['Year'] == year]
        if not year_data.empty:
            spy_price = year_data['SPY_Price'].values[0]
            print(f'  {year}: ${spy_price:.2f}')

# Calculate annualized growth rates for each scenario
print('\n=== Annualized Growth Rates (2024-2050) ===')
for scenario in scenarios:
    scenario_data = df[df['Scenario'] == scenario]
    start_price = scenario_data[scenario_data['Year'] == 2024]['SPY_Price'].values[0]
    end_price = scenario_data[scenario_data['Year'] == 2050]['SPY_Price'].values[0]
    years = 26
    growth_rate = (end_price / start_price) ** (1/years) - 1
    print(f'{scenario}: {growth_rate*100:.2f}% per year')