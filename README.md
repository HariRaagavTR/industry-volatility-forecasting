# Industry Volatility Forecasting

**Final project for ENM 5310, University of Pennsylvania, Fall 2026**

This project forecasts next-month volatility for 10 US industry portfolios and tests whether information from other industries improves those forecasts. A shared LSTM encodes each industry's own history, and a cross-industry attention layer models the connections between industries. Both LSTM models are implemented from scratch in JAX/Flax.

## Summary

**Does seeing other industries improve volatility forecasts? In this project, no.** An LSTM that sees only each industry's own past was significantly more accurate than the same model with cross-industry attention, on both MSE (p = 0.007) and QLIKE (p = 0.002) in Diebold–Mariano tests. A permutation test agrees. The LSTM also had the lowest MSE of all five models, although not by a significant margin over HAR and GARCH(1,1).

## Motivation

Volatility is persistent, which makes it considerably more predictable than returns, and its forecasts inform risk management, option pricing, and portfolio sizing. Volatility also spreads across the market: a shock to one industry often coincides with higher volatility in others. This project examines whether attention can learn these connections directly from data, using a sample that covers a century of market history.

![Monthly realized volatility](figures/realized_volatility.png)

*Monthly realized volatility of consumer non-durables, energy and high-tech. High-volatility months cluster together, and major shocks appear in all three.*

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

Average loss of the log volatility forecasts over all 10 industries and 322 test months (2000–2026). Lower is better.

| Model | MSE | QLIKE |
|---|---|---|
| Persistence (last month's volatility) | 0.1338 | 0.3454 |
| HAR (monthly version) | 0.1115 | 0.3541 |
| GARCH(1,1) | 0.1099 | **0.2532** |
| LSTM | **0.1076** | 0.3517 |
| LSTM + attention | 0.1123 | 0.3717 |

- **GARCH(1,1) had the lowest loss in crises overall**, likely because it uses daily data.
- **Industries are strongly connected, but attention stayed nearly flat.** Diebold–Yilmaz spillovers account for about 83% of forecast error variance, yet the attention weights were close to equal across industries.

### Forecasts

![LSTM forecast](figures/lstm_forecast.png)

![GARCH forecast](figures/garch_forecast.png)

*Forecast and actual volatility of the Energy industry, for the LSTM (top) and GARCH(1,1) (bottom). GARCH gets much closer to the size of the 2008 and 2020 spikes, though about a month late, while the LSTM stays smoother.*

### Calm and Crisis Periods

![Forecast loss by period](figures/loss_by_period.png)

### Attention Maps

![Attention maps](figures/attention_maps.png)

*How much each industry (row) attends to the others (columns). Equal attention would be 0.10 everywhere.*

## References

1. F. Corsi. A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2):174–196, 2009.
2. F. X. Diebold and K. Yilmaz. Better to give than to receive: Predictive directional measurement of volatility spillovers. *International Journal of Forecasting*, 28(1):57–66, 2012.
3. S. Hochreiter and J. Schmidhuber. Long short-term memory. *Neural Computation*, 9(8):1735–1780, 1997.
4. A. Vaswani et al. Attention is all you need. *Advances in Neural Information Processing Systems*, 30, 2017.
