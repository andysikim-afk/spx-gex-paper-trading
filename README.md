# SPX GEX Paper Trading v4

Live paper-trading version for SPX GEX research before auto-trading.

## Key design changes

- No direct `np.isnan()` / `float(None)` strategy flow: all numeric values go through safe helpers.
- Zero Gamma guard: out-of-range gamma flip is treated as `n/a`.
- Strong Negative Gamma is treated as volatility expansion, not automatically bearish.
- Far OTM Long Strangle is blocked. Long-vol is expressed as a near-spot dual debit spread.
- Expected-Move Iron Condor is included as a candidate when direction is unconfirmed.
- Paper trading stores MFE/MAE and uses defined-risk structures only.

## Install

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` with tastytrade and email credentials.

## Run dashboard

```bash
streamlit run app.py
```

## Run mailer/test

```bash
python gex_mailer.py --test
python gex_mailer.py --paper-entry
python gex_mailer.py --update
python gex_mailer.py --close
```

## GitHub

`.env`, paper CSV, state files, and cache files are ignored by default.

## Disclaimer

Research and paper-trading framework only. Not investment advice.


## v4.1 Premium-Aware Option Selection

This build removes far OTM long strangle entries from the paper-trading path.
When the strategy engine wants long volatility, the option selector now chooses
near-spot call and put debit spreads by target premium and distance limits:

- `LONG_VOL_LEG_TARGET_PREMIUM` controls the desired long-leg option premium.
- `PREMIUM_SELECT_MAX_DISTANCE_PTS` prevents strikes that are too far from spot.
- `PREMIUM_SELECT_EM_FRACTION` caps distance as a fraction of the 1D expected move.
- Paper trades record MFE/MAE on every update.

The goal is to avoid repeated losses from buying far OTM strangles that require
very large moves before expiration.
