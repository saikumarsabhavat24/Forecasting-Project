# 📈 StockVision – Tata Motors Stock Price Forecasting

**Sabhavat Sai Kumar | IIT Kharagpur**

**[Live Demo on Streamlit](https://forecasting-project-5gksmhjamwqzjenjwpkuet.streamlit.app/)**

An interactive Streamlit app that compares ARIMA and SARIMA forecasts with a last-close baseline. It starts with the 245 historical Tata Motors observations in this repository. No API key or notebook run is needed.

**Start here.** Open **Forecast** to explore the price path and its uncertainty. Use **Backtest** to check each model against known prices. Open **Data & diagnostics** to inspect the source values, stationarity tests and correlations. Each view includes CSV exports.

## Run locally

Use Python 3.12 and open a terminal in the directory containing `app.py`.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Visit [localhost:8501](http://localhost:8501). Use Ctrl+C to stop the server.

## Publish the branch

The source is based on [saikumarsabhavat24/Forecasting-Project at d4a1123](https://github.com/saikumarsabhavat24/Forecasting-Project/tree/d4a112309e7fe7da44444795ad3413929bbc07cc). The application entry point belongs in the root of that repository.

If you received the Git bundle, open a terminal in the folder containing it and run these commands. Git will prompt for GitHub access if needed. This creates a separate remote branch and leaves `main` untouched.

```bash
git clone -b stockvision StockVision.bundle StockVision-app
cd StockVision-app
git remote set-url origin https://github.com/saikumarsabhavat24/Forecasting-Project.git
git push -u origin stockvision
```

If you have only the ZIP, extract it. In GitHub, create a branch called `stockvision` from `main` and switch to it. Choose **Add file → Upload files** and drag the **contents** of the extracted StockVision directory into the repository root. Commit on that branch. Confirm that `app.py`, `requirements.txt`, `TATAMOTORS.NS.csv` and the `stockvision/` package are adjacent. Include `.streamlit/config.toml` for the intended theme, and `.github/workflows/test.yml` for CI. The Git bundle preserves hidden files automatically.

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that manages the repository.
2. Choose **Create app** and **Yup, I have an app**.
3. Enter the settings below. If you later merge the project, you can deploy from `main` instead.
4. Select **Deploy**. On the first load, check that Tata Motors shows 245 closes through 31 July 2024. Open **Backtest** and download a forecast to verify the running app.

| Setting | Value |
| --- | --- |
| Repository | `saikumarsabhavat24/Forecasting-Project` |
| Branch | `stockvision` |
| Main file path | `app.py` |
| Advanced settings → Python | `3.12` |
| Secrets | Leave empty for the sample and CSV uploads |

See the [official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). If the deployment cannot import `stockvision`, check for an extra nested directory or missing package files. A source ZIP or a Git bundle uploaded as one file cannot serve as the entry point.

## Data sources

- **Tata Motors** uses the local `TATAMOTORS.NS.csv` file, from 31 July 2023 through 31 July 2024. The app models the unadjusted `Close` column in INR. The sample is fixed and does not refresh.
- **Upload CSV** accepts one stock per UTF-8 file with 90–2,500 daily rows, up to 5 MB. Use comma-separated `Date` and `Close` columns. Other columns are ignored. Prices must be finite and positive. Use unique dates in YYYY-MM-DD format. The app sorts rows in time order and rejects duplicates, missing prices and invalid dates. It does not invent prices for missing sessions. Uploads are processed on the Streamlit server. The app does not save those files to disk or send them to the market data provider.
- **Alpha Vantage** is optional. The app requests the compact daily series via [TIME_SERIES_DAILY](https://www.alphavantage.co/documentation/#daily). Use a provider ticker such as `IBM` or `RELIANCE.BSE`. Coverage, quota and access depend on your provider account. Displayed prices retain their listing currency. Queries are cached per symbol for one hour.

For ticker lookup, put the following in **Streamlit Cloud → Advanced settings → Secrets**, in a local `.streamlit/secrets.toml` file, or set the corresponding environment variable. Keep real keys out of Git. On a public app, visitors share the server key's quota. Enable this option only if your data plan permits your intended use.

```toml
ALPHAVANTAGE_API_KEY = "replace-with-your-key"
```

## How forecasting works

For a horizon of 7, 15 or 30 observations, the app reserves the last **h** closes and fits each model on all earlier rows. Each model forecasts the entire test window from one cutoff without seeing the actual values in that window. The selected model then fits again on **all** observed closes to generate the separate forward forecast.

| Model | Specification |
| --- | --- |
| Last close | Repeats the last training close for every test step |
| ARIMA | (4, 1, 2) in the order p, d, q |
| SARIMA | (4, 1, 2) × (1, 0, 0, s), with s = 5, 12 or 21 observations |

The notebook's intended ARIMA order is preserved with the differencing term in the correct position. A single seasonal autoregressive term replaces the notebook's larger seasonal block to limit computation on a shared server. The 12-observation default follows the original experiment. It does not imply annual seasonality. Changing the cycle changes the SARIMA comparison. Changing the chart window changes only the visible history.

Both models use [statsmodels SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html) without exogenous features. The app excludes non-converged fits and reports the failure. Model-based 95% prediction intervals come from the forecast distribution. Future dates are weekday estimates and do not account for exchange holidays. The step number is authoritative.

### Reproducible example

On the bundled data with a 30-session horizon and cycle 12, training uses 215 rows through 18 June 2024. Testing covers 19 June through 31 July 2024. These are rounded results from the app, and numerical fitting may vary slightly across environments.

| Method | MAE (₹) | RMSE (₹) | MAPE |
| --- | ---: | ---: | ---: |
| SARIMA | 39.69 | 62.18 | 3.70% |
| Last close | 41.55 | 63.87 | 3.87% |
| ARIMA | 41.78 | 64.15 | 3.89% |

MAE is the mean absolute error. RMSE is the square root of the mean squared error. MAPE averages absolute relative errors and multiplies by 100. Lower is better. This example uses a different split and seasonal specification from the notebook. One historical window cannot establish a reliable advantage. Repeatedly choosing settings against this window also makes its scores optimistic. For further research, test across multiple earlier cutoffs and reserve a new final period for confirmation.

The ADF, ACF and PACF diagnostics use only the training segment. No automated feature selection is performed. The models do not account for dividends, splits, news, changes in business structure or other external events.

## Tests and Docker

Run these commands with the Python 3.12 environment activated.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m ruff check app.py stockvision tests
python -m pytest -q
```

Tests cover input validation, mocked provider responses, the chronological split, numerical predictions, interval bounds, failure handling and Streamlit interactions. They require no external credentials. GitHub Actions also builds the Docker image and checks its health endpoint on pushes and pull requests.

```bash
docker build -t stockvision .
docker run --rm -p 8501:8501 stockvision
```

The container runs as a non-root user on port 8501. Pass `-e ALPHAVANTAGE_API_KEY` before the image name to forward a key already set in your shell. The health endpoint is [/_stcore/health](http://localhost:8501/_stcore/health).

## Project files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, session caching and CSV exports |
| `stockvision/data.py` | Input validation and optional market data client |
| `stockvision/model.py` | Fitting, backtest, errors, intervals and diagnostics |
| `stockvision/charts.py` and `stockvision/style.css` | Plotly charts and responsive styling |
| `tests/` | Automated tests |
| `Stock Market Forecasting.ipynb` | Original exploratory notebook, preserved for reference |
| `TATAMOTORS.NS.csv` | Original historical sample |

The original repository README credits **T Vardhini** for the Tata Motors forecasting project. This Streamlit application builds on that notebook and data. The app requirements cover the deployed application. The exploratory notebook has separate plotting and analysis dependencies.

Educational forecasts only. This project does not provide investment advice.
