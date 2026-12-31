# Forecasting Daily Industry Volatility with LSTMs and Cross-Industry Attention

**Hari Raman**

This project forecasts next-day volatility for 30 US industry portfolios, using realized volatility built from 5-minute TAQ trade prices (2003-2025). It asks whether letting each industry see what is happening in the others improves its forecast. A shared LSTM that sees only an industry's own past is compared with the same LSTM plus a cross-industry attention block. Both models learn an embedding for each industry, are retrained every year on an expanding and on a rolling window, and are measured against standard baselines, including HAR with cross-industry terms.

**Status:** work in progress.

## Earlier Version

This project extends my ENM 5310 final project (University of Pennsylvania, Fall 2026), which forecast next-month volatility for 10 industries from Kenneth French's daily returns. That version, with its notebook, proposal and report, is saved exactly as submitted:

- Tag [`v1-enm5310`](https://github.com/HariRaagavTR/industry-volatility-forecasting/tree/v1-enm5310)
- Branch [`french-monthly-vol`](https://github.com/HariRaagavTR/industry-volatility-forecasting/tree/french-monthly-vol)

## Data

- **TAQ (millisecond trades, 2003-2025)** for the 5-minute prices, through WRDS.
- **CRSP** for each stock's industry code, market cap and permanent ID, through WRDS.
- **Kenneth French's Data Library** for the SIC code ranges of the 30 industries.

TAQ and CRSP can't be shared publicly under WRDS's terms, so cells that show them have their outputs removed in this repository.

## Running the Code

All code is in [main.ipynb](main.ipynb). It needs a WRDS account with access to TAQ and CRSP.

1. Install the packages (Python 3.12):
   ```
   pip install -r requirements.txt
   ```
2. Create a file called `.env` in this folder with your WRDS username:
   ```
   WRDS_USERNAME=your_username
   ```
3. Run the notebook from the top. The first connection asks for your password (and a Duo approval) and offers to save it.

The download and the training both take several hours. Every finished trading day is saved in `data/` and every trained model in `results/`, so the notebook can be stopped and rerun without starting over.
