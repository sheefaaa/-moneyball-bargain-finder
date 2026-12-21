# Moneyball Bargain Finder

A Streamlit dashboard comparing recorded football-player market valuations with
estimates from a Random Forest model.

## Try it online

Open the public app: https://moneyball-bargain-finder.streamlit.app/

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Dataset and methodology

`transfermarkt_players.csv` is a prepared subset of the
[Football Data from Transfermarkt dataset on Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores).
The Kaggle listing identifies the dataset as **CC0 1.0 Public Domain**. The
upstream data is sourced from Transfermarkt; this app is not affiliated with or
endorsed by Transfermarkt.

The CSV contains 7,996 players. Each row uses the player's latest available
valuation dated from June 12, 2025 through June 11, 2026, age on that valuation
date, and goals, assists, and minutes accumulated in the preceding 365 days.
Players with fewer than 90 minutes in that period are excluded. The upstream
dataset's latest valuation records are from June 12, 2026, so these values are
not live.

The dashboard uses five-fold cross-validation to estimate values for the
included players. A positive bargain score means the model estimate is above
the recorded valuation; it is a screening signal, not a confirmed transfer
opportunity. Market valuations are estimates, not transfer fees.
