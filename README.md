# Giacomini-Rossi Test

Python implementation of the Giacomini-Rossi fluctuation test for forecast comparison in unstable environments.

Based on Giacomini and Rossi, “Forecast Comparisons in Unstable Environments,” Journal of Applied Econometrics, 2010. The implementation ports the logic of the original Stata `giacross.ado` code. :contentReference[oaicite:0]{index=0}

## Repository contents

- `giacomini_rossi/`: Python package containing the implementation
- `demo.py`: example script using the included data
- `giacross_test_data.csv`: sample forecast comparison data
- `pyproject.toml`: modern Python package configuration

## Installation

Clone the repository:

```bash
git clone https://github.com/dietschleo/Giacomini-Rossi-Test.git
cd Giacomini-Rossi-Test
```

Install the package:

```bash
pip install -e .
```

Or for a regular installation:

```bash
pip install .
```

The main dependencies are NumPy, pandas, statsmodels, SciPy, and scikit-learn.

## Basic usage

Import the test function:

```python
from giacomini_rossi import fluctuation_test
```

Prepare two forecast loss series. For example, squared forecast errors:

```python
loss1 = (actual - forecast_1) ** 2
loss2 = (actual - forecast_2) ** 2
```

Run the fluctuation test:

```python
result = fluctuation_test(
    loss1=loss1,
    loss2=loss2,
    mu=0.5,
    lag_truncate=3,
    conf_level=0.05,
    side=2
)
```

The function returns a pandas DataFrame with:

* `time_idx`: ending index of each rolling window
* `dm_stat`: rolling Diebold-Mariano-style statistic
* `cv_low`: lower critical value for two-sided tests
* `cv_high`: upper critical value

The implementation computes the loss differential, rolls over windows of size `mu * T`, estimates HAC variance with `statsmodels.tsa.stattools.acovf`, and compares the statistic to built-in Giacomini-Rossi critical values. ([GitHub][2])

## Parameters

```python
fluctuation_test(loss1, loss2, mu=0.5, lag_truncate=0, conf_level=0.05, side=2)
```

### `loss1`, `loss2`

Arrays or pandas Series containing forecast losses.

Example:

```python
loss1 = (realized - model_forecast) ** 2
loss2 = (realized - benchmark_forecast) ** 2
```

### `mu`

Rolling window fraction.

Allowed values:

```python
0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
```

`mu=0.5` means each rolling window contains 50% of the sample. The code rounds `mu` to the nearest tenth before looking up critical values. ([GitHub][2])

### `lag_truncate`

Lag truncation parameter for HAC variance estimation.

Example:

```python
lag_truncate=3
```

Use `0` for no autocovariance lags.

### `conf_level`

Significance level.

Allowed values:

```python
0.05
0.10
```

### `side`

Test direction.

```python
side=2  # two-sided test
side=1  # one-sided test
```

## Running the demo

Run:

```bash
python demo.py
```

The demo loads `giacross_test_data.csv`, computes squared errors for the `forc` and `spf` forecasts against `realiz`, runs two examples, prints summary statistics, and saves plots as:

```text
GR_demo_1.png
GR_demo_2.png
```

The sample data contains columns `time`, `forc`, `realiz`, `spf`, and `pdate`. ([GitHub][3])

## Interpreting results

For a two-sided test:

```python
reject = abs(result["dm_stat"]) > result["cv_high"]
```

For a one-sided test:

```python
reject = result["dm_stat"] > result["cv_high"]
```

Rejections indicate periods where relative forecast performance is unstable or significantly different within the rolling window.

## Example with included data

```python
import pandas as pd
import numpy as np
from Giacomini_Rossi import fluctuation_test

data = pd.read_csv("giacross_test_data.csv")

loss_forc = (data["realiz"] - data["forc"]) ** 2
loss_spf = (data["realiz"] - data["spf"]) ** 2

mu = 60 / len(data)

result = fluctuation_test(
    loss1=loss_forc,
    loss2=loss_spf,
    mu=mu,
    lag_truncate=3,
    conf_level=0.05,
    side=2
)

critical_value = result["cv_high"].iloc[0]
supreme_statistic = np.max(np.abs(result["dm_stat"]))

print(result.head())
print("Supreme statistic:", supreme_statistic)
print("Critical value:", critical_value)
```
