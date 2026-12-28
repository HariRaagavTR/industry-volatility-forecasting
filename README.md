# Industry Volatility Forecasting

**Final project for ENM 5310, University of Pennsylvania, Fall 2026**

This project forecasts next-month volatility for 10 US industry portfolios and tests whether information from other industries improves those forecasts. A shared LSTM encodes each industry's own history, and a cross-industry attention layer models the connections between industries. Both LSTM models are implemented from scratch in JAX/Flax.

## Summary

**Does seeing other industries improve volatility forecasts? In this project, no.** A model that looks only at each industry's own past was more accurate than the same model with information from all 10 industries. Industries do move together, but the links the model learned from older data did not hold up in later decades. Simple statistical models also proved hard to beat, especially in crises.

## Motivation

Volatility is persistent, which makes it considerably more predictable than returns, and its forecasts inform risk management, option pricing, and portfolio sizing. Volatility also spreads across the market: a shock to one industry often coincides with higher volatility in others. This project examines whether attention can learn these connections directly from data, using a sample that covers a century of market history.

![Monthly realized volatility](figures/realized_volatility.png)

The plot shows consumer non-durables, energy and high-tech. High-volatility months cluster together, which is what makes volatility predictable. Major shocks such as 1929, 1987, 2008 and 2020 appear in all three industries, but their size differs: of the three, energy was hit hardest in 2008 and 2020, while high-tech stayed volatile for years around 2000.

## Data

The data are daily returns for the 10 Industry Portfolios from [Kenneth French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), covering 1926 to 2026.

| Component | Definition |
|---|---|
| Target | Next-month log realized volatility, computed from daily excess returns |
| Inputs | Previous 12 months of log volatility and returns for all 10 industries |
| Training period | 1926–1979 |
| Validation period | 1980–1999 |
| Test period | 2000–2026 |

Normalization statistics are computed from the training period only to prevent look-ahead bias.

## Methodology

| Model | Information used |
|---|---|
| Persistence (last month's volatility) | Industry's previous month |
| HAR (monthly version) | Industry's past average volatility |
| GARCH(1,1) | Industry's past daily returns |
| LSTM | Industry's previous 12 months |
| LSTM + attention | Previous 12 months of all 10 industries |

The two LSTM models differ only in the attention layer, so comparing them isolates the value of cross-industry information.

## Results

Forecasts are scored with two measures, averaged over all 10 industries and 322 test months. Lower is better for both.

- **MSE** is the average squared error of the log volatility forecast.
- **QLIKE** compares forecast and actual variance, and penalizes forecasts that are too low more than those that are too high.

| Model | MSE | QLIKE |
|---|---|---|
| Persistence (last month's volatility) | 0.1338 | 0.3454 |
| HAR (monthly version) | 0.1115 | 0.3541 |
| GARCH(1,1) | 0.1099 | **0.2532** |
| LSTM | **0.1076** | 0.3517 |
| LSTM + attention | 0.1123 | 0.3717 |

### Are the Differences Real?

A lower score can be luck, so the Diebold–Mariano test checks whether the gap between two models is larger than chance would explain. A p-value below 0.05 is treated as a real difference.

| Comparison | MSE p-value | QLIKE p-value | Result |
|---|---|---|---|
| LSTM vs. LSTM + attention | 0.007 | 0.002 | LSTM is better |
| LSTM vs. HAR | 0.116 | 0.797 | No clear difference |
| LSTM vs. GARCH(1,1) | 0.776 | 0.115 | No clear difference |

A permutation test leads to the same conclusions. The LSTM also beats the attention model on each of the 5 random seeds used for training, on both measures.

### Forecasts

![LSTM forecast](figures/lstm_forecast.png)

![GARCH forecast](figures/garch_forecast.png)

Both models follow the general level of energy volatility, and neither predicts the first month of a sudden shock. They differ in what happens next: GARCH(1,1) jumps close to the size of the 2008 and 2020 spikes about a month late, while the LSTM reacts only partially and stays smoother.

### Calm and Crisis Periods

![Forecast loss by period](figures/loss_by_period.png)

The test months are split into four crises (the dot-com crash, the 2008 financial crisis, COVID-19 and the 2022 bear market) and the remaining calm months. In calm months the LSTM has the lowest MSE. Across the four crises together, GARCH(1,1) is the most accurate on both metrics, and only in the dot-com period do the LSTM models beat it. Attention does not clearly help in crises: it is slightly better than the LSTM in the dot-com period and 2022, but has a higher MSE in the financial crisis and COVID-19. COVID-19 was the hardest period for every model.

### Attention Maps

![Attention maps](figures/attention_maps.png)

Each row shows how much an industry attends to the others, and equal attention would be 0.10 everywhere. The weights stay close to that, so the model does not focus on a few important industries. In calm months it looks slightly more at high-tech, and in crises it shifts slightly towards energy and utilities.

This is not because the industries are unrelated. The Diebold–Yilmaz measure, a standard way to quantify how volatility shocks spread, attributes about 83% of forecast error variance to shocks from other industries. Strong connections did not translate into better forecasts.

### Why Attention Does Not Help

![Ablation](figures/ablation.png)

To test whether the learned weights matter, they are replaced with equal weights for all industries and the model is retrained. This makes the forecasts even worse. So mixing in other industries is what hurts. Learned weights do slightly better than equal ones, but the gap is small. Bars show the average over 5 seeds, and the black lines show one standard deviation.

![MSE by period](figures/mse_by_period.png)

Attention fits the training period better than the LSTM, ties it on validation, and does worse on the test period. The links it learned before 1980 did not carry over to later decades. This is consistent with relationships between industries changing over time, although overfitting may also play a part.

## Running the Code

All code is in [french_monthly.ipynb](french_monthly.ipynb). Open it in Google Colab and select **Runtime → Run all**. The notebook installs its packages, downloads the data, trains the models and produces every table and figure. No GPU is needed.

## References

1. F. Corsi. A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2):174–196, 2009.
2. F. X. Diebold and K. Yilmaz. Better to give than to receive: Predictive directional measurement of volatility spillovers. *International Journal of Forecasting*, 28(1):57–66, 2012.
3. S. Hochreiter and J. Schmidhuber. Long short-term memory. *Neural Computation*, 9(8):1735–1780, 1997.
4. A. Vaswani et al. Attention is all you need. *Advances in Neural Information Processing Systems*, 30, 2017.
