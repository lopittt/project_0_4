# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Core Development Philosophy

**Simplicity Above All**: Write code that reads like a well-structured Jupyter notebook - linear, clear, and educational.

## Development Principles

### 1. Library Usage
- **Always prefer established libraries** over custom implementations
- Use battle-tested solutions: pandas, numpy, scipy, scikit-learn, pytorch, etc.
- Only build custom when no suitable library exists
- Document library choices with brief rationale (except for the most obvious/popular ones)

### 2. Code Style: Minimal & Elegant
- **Linear flow**: Code should read top-to-bottom like a story
- **Single responsibility**: Each function does ONE thing well
- **Minimal abstractions**: Avoid unnecessary OOP, prefer functional style where sensible
- **Clear variable names**: `volatility_forecast` not `vol_f`
- **Short functions**: Aim for <15 lines per function
- **Minimal nesting**: Max 2 levels of indentation

### 3. Simplicity Over Robustness
- **No defensive programming** in exploratory phase
- **Minimal error handling**: Only catch errors that are expected and meaningful
- **No edge cases**: Focus on the happy path first
- **Avoid premature optimization**: Make it work, make it right, then (maybe) make it fast
- **No complex type hints**: Use only when they add clarity
- **No verbose docstrings**: Code should be self-documenting

### 4. Testing & Validation Protocol

**After EVERY code change:**
1. Run the main code to ensure no errors
2. Verify outputs match expectations
3. Run associated tests/checks

**Test Structure:**

- Keep tests separate from main flow
- Generate plots for visual inspection / sanity checks

**Test Types:**
- **Deterministic tests**: Known inputs → expected outputs
- **Statistical tests**: Distributions, ranges, correlations
- **Visual checks**: Plots for sanity checking
- **Intermediate outputs**: Print/save all meaningful results

### 5. Linear Workflow Structure

**Example:**

```python
# main.py - The entire workflow in one readable file

# Step 1: Load data
data = load_data()
print(f"Loaded {len(data)} records")

# Step 2: Process
processed = process_data(data)
print(f"Processing stats: {processed.describe()}")

# Step 3: Model
model = train_model(processed)
print(f"Model performance: {model.score()}")

# Save intermediate results for inspection
save_intermediate_results(processed, model)
```

### 6. Problem-Solving Approach

When encountering issues:
1. **First**: Try to simplify the implementation
2. **Second**: Refactor to avoid the edge case
3. **Third**: Use a more mainstream approach
4. **Last resort**: Add minimal handling if absolutely necessary

**Example:**
```python
# BAD: Complex error handling
try:
    result = complex_calculation()
except ValueError as e:
    logger.error(f"Calculation failed: {e}")
    result = fallback_calculation()
except TypeError as e:
    logger.error(f"Type error: {e}")
    result = default_value

# GOOD: Simplify to avoid errors
# Ensure inputs are clean upstream
result = simple_calculation(validated_input)
```

### 7. Output & Inspection Requirements

**Every significant calculation must be inspectable:**
```python
# Print intermediate results
print(f"Step X: {description}")
print(f"  Mean: {data.mean():.4f}")
print(f"  Std:  {data.std():.4f}")
print(f"  Range: [{data.min():.4f}, {data.max():.4f}]")

# Save for later inspection
results_df.to_csv('outputs/intermediate_results.csv')

# Generate diagnostic plots
plot_diagnostics(data)
plt.savefig('outputs/diagnostic_plot.png')
```

### 8. File Organization

```
project/
├── main.py              # Primary linear workflow
├── lib/                 # Minimal helper functions
│   └── utils.py        # Only if absolutely needed
├── tests/              # All tests separate from main code
│   ├── test_core.py   # Unit tests
│   └── checks.py      # Visual/statistical checks
├── outputs/            # All intermediate results
│   ├── figures/       # Diagnostic plots
│   └── data/          # Intermediate CSVs
└── notebooks/          # Exploratory analysis (optional)
```

### 9. Development Workflow

1. **Write simple version first** - Get it working
2. **Run and verify** - Check outputs make sense
3. **Add tests** - Ensure correctness
4. **Refactor if needed** - Only to simplify, not to add features
5. **Document decisions** - Brief comments on non-obvious choices

### 10. Code Review Checklist

Before considering code complete:
- [ ] Main workflow runs without errors
- [ ] All tests pass
- [ ] Intermediate outputs printed/saved
- [ ] Intermediate outputs look reasonable / as expected
- [ ] Visual checks look reasonable
- [ ] Code reads linearly top-to-bottom
- [ ] No unnecessary complexity
- [ ] Uses established libraries where possible
- [ ] Results match expected behavior

## Example Implementation Pattern

```python
# Good: Simple, linear, testable
import pandas as pd
import numpy as np
from established_library import robust_function

# Load
data = pd.read_csv('data.csv')
print(f"Loaded {len(data)} rows")

# Process
clean_data = data.dropna()
transformed = robust_function(clean_data)
print(f"Transformed shape: {transformed.shape}")

# Analyze
results = transformed.mean()
print(f"Results: {results}")

# Save
results.to_csv('outputs/results.csv')
print("Results saved to outputs/results.csv")
```

## What to Avoid

❌ Deep inheritance hierarchies
❌ Abstract base classes without clear benefit  
❌ Decorators that obscure logic
❌ Meta-programming
❌ Premature optimization
❌ Defensive programming without clear need
❌ Complex error handling chains
❌ Over-engineering for hypothetical future needs

## What to Embrace

✅ Flat, linear code structure
✅ Established libraries
✅ Simple functions with clear purposes
✅ Intermediate output inspection
✅ Separated test files
✅ Visual sanity checks
✅ Incremental development with verification
✅ Code that explains itself

## Remember

The goal is code that:
1. **Works correctly** (verified by tests)
2. **Is easy to understand** (linear flow)
3. **Is easy to modify** (simple structure)
4. **Shows its work** (intermediate outputs)

Complexity can always be added later if needed. Start simple, stay simple as long as possible.

### 11. Other Requirements
- Clearly label and separate each logical section of the code, for example:\
    # ============================================================
    # STEP 1: FETCH DATA
    # ============================================================
- The main workflow file/s should contain only the essential workflow. Logging, plotting, saving operations, etc. should be taken care of by helper module/s