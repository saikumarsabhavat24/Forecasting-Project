# 📈 StockVision – Tata Motors Stock Price Forecasting

**Sabhavat Sai Kumar | IIT Kharagpur**

[Open StockVision](https://forecasting-project-5gksmhjamwqzjenjwpkuet.streamlit.app/)

Can ARIMA or SARIMA forecast closing prices more accurately than simply repeating the last known price? This Streamlit app lets you try both models, see a forecast and check how well each model performed on past prices.

## Try the app

1. Start with **Tata Motors**. The sample contains 245 daily closing prices in rupees from 31 July 2023 to 31 July 2024. To try another stock, choose **Upload CSV** and download the sample template.
2. Pick **ARIMA** or **SARIMA** and choose 7, 15 or 30 trading sessions. The chart shows the forecast and a 95% prediction interval. You can download the results as a CSV.
3. Open **Backtest** to compare predictions with actual prices. **Data & diagnostics** shows the price history and statistical checks.

For uploads, use a UTF-8 CSV with `Date` (YYYY-MM-DD) and `Close` (positive number) columns. Include 90 to 2,500 unique daily observations for one stock, up to 5 MB. The app sorts the dates and ignores other columns. It processes the uploaded file in memory.

## How the backtest works

With the default 30-session forecast, the app fits each model on the first 215 Tata Motors prices and checks its predictions against the last 30. The baseline repeats the 215th price for all 30 sessions.

| Method | MAE (₹) | RMSE (₹) | Mean absolute percentage error |
| --- | ---: | ---: | ---: |
| SARIMA | 39.69 | 62.18 | 3.70% |
| Last close | 41.55 | 63.87 | 3.87% |
| ARIMA | 41.78 | 64.15 | 3.89% |

Lower errors are better. These scores describe one historical period. The **Forecast** tab fits the selected model again using all available prices and estimates the next sessions from the last date in the file. Dates skip weekends but may include market holidays.

Both models use statsmodels with order (4, 1, 2). SARIMA adds a seasonal term (1, 0, 0, s). Under **Settings**, you can change the cycle from 12 sessions to 5 or 21.

## Run locally

Run these two commands in the project folder with Python 3.12 or 3.14.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The sample comes from `TATAMOTORS.NS.csv`. You can start the app directly without running the notebook.

## Deployment

[Streamlit Community Cloud](https://share.streamlit.io/) runs `app.py` from the `stockvision` branch of `saikumarsabhavat24/Forecasting-Project`. The app uses Python 3.14 and installs its libraries from `requirements.txt`. Pushing changes to this branch updates the same app. No API key or separate server is needed.

To run the tests locally, install `requirements-dev.txt` with pip and run `python -m pytest -q`.

## Credits

The original repository credits **T Vardhini** for the Tata Motors forecasting project. This Streamlit app builds on the original notebook and data.

For educational use only. Forecasts are not investment advice.
