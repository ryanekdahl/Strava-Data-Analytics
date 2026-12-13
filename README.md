# Strava Run Analytics

A Streamlit dashboard that rebuilds Strava's paid running analytics, **Fitness &
Freshness**, best-effort curves and race-time predictions, from a plain Strava data
export. It uses a training-load model that is written down in full, so every number
traces back to a formula in [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and a function
in `src/`.

It ships with a synthetic 16-month training history, GPS recordings included, so the
dashboard is populated the moment you start it. You don't need an account or API keys.

![dashboard](docs/screenshot.png)

## Quick start

You need [Python 3.12 or newer](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads). Then, in a terminal:

```bash
git clone https://github.com/ryanekdahl/Strava-Data-Project.git
cd Strava-Data-Project
python run.py          # on macOS/Linux you may need: python3 run.py
```

That's it. The first run takes a minute or two to install everything; then the dashboard
opens in your browser at http://localhost:8501, showing demo data. Stop it with Ctrl+C.

`run.py` keeps its virtual environment in `~/.venvs/strava`, outside the project folder,
so iCloud or OneDrive syncing can't break it. On a Mac you can instead double-click
`launch.command`, or open `run.py` in VS Code and press Run.

<details>
<summary>Prefer to set it up by hand?</summary>

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

</details>

## What's in it

| Tab | What you get |
|---|---|
| **Overview** | Distance, runs, time and elevation for the period, with the change from the previous period; weekly streaks; weekly and monthly volume |
| **Activities** | Search any run; pace heat map of the route, animated replay, elevation / pace / heart-rate profile with climbs shaded, and splits |
| **Routes** | Your most frequent routes, matched from GPS tracks, with the PR on each and its progression |
| **Best efforts** | True in-run bests from the GPS files, PRs within reach, Riegel race predictions and a race-time calculator |
| **Fitness & Freshness** | Fitness, Fatigue and Form (CTL / ATL / TSB) and the acute:chronic workload ratio. Rides, swims and other sessions count toward the load |
| **Heart rate** | Time in zones Z1–Z5, second by second when GPS files are present |
| **Sleep & readiness** | Upload an Apple Health export, or a CSV of sleep scores, to see how each morning's sleep score and readiness relate to that day's run |
| **Gear** | Distance on each shoe, with a warning near its retirement mileage |
| **Compare** | Two exports side by side (yours and a friend's, or two of your own years), including the runs you did together |

The sidebar picks the data source, the period (all time, recent months, a year or a
custom range), kilometres or miles, and your resting and max heart rate.

## Using your own data

1. **Request your archive.** On strava.com, go to **Settings → My Account → Download or
   Delete Your Account → Get Started → Request Your Archive**. Strava emails you a
   download link, usually within a few hours.
2. **Upload it.** Drag the `.zip` into the sidebar's **Your data** box. Don't unzip it
   first. Processing takes about a minute, and then every tab shows your own runs.
3. **Remove it** whenever you like with **Remove my data**. Only `activities.csv` and the
   `activities/` folder of GPS files are unpacked, into a private temporary folder for
   your session. Photos and messages in the archive are skipped.

If you'd rather not upload each time, unzip the archive and copy `activities.csv` and the
`activities/` folder into `data/raw/`. The app then offers **My export** as a data source
every time it starts. The GPS folder is optional, but without it you lose true best
efforts, routes, maps and per-second heart-rate zones.

**Privacy.** Run locally, nothing leaves your machine. The only network access is the
opt-in **Street map** switch, which loads map tiles from CARTO.

## How it works

The full derivations, constants and their justifications are in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md). In short:

- **Training load:** duration × intensity², where intensity is your threshold pace
  (the fastest tenth of your 5 km+ runs, grade-adjusted) divided by the run's pace.
  It is blended 50/50 with Banister's heart-rate TRIMP when heart rate was recorded.
- **Fitness / Fatigue / Form:** 42- and 7-day exponentially weighted averages of daily
  load, starting from zero. Form is yesterday's Fitness minus Fatigue.
- **Best efforts:** the fastest window of each distance anywhere inside any run,
  found exactly on the GPS track using moving time.
- **Race predictions:** Riegel, `T2 = T1 × (D2 / D1)^1.06`, from your best effort of
  the last 90 days.
- **ACWR:** mean daily load over 7 days ÷ over 28 days, with 0.8–1.3 shaded as the
  usual target band.

## Limitations

- The load model is a transparent proxy, not Strava's formula. The curves have the
  same shape, but the absolute numbers are not comparable to Relative Effort or TSS.
- Heart-rate defaults (60 / 190 bpm) are placeholders, so set your own in the
  sidebar. Zones and half of the load score depend on them.
- Without GPS files, best efforts and zones fall back to whole-run averages.
- Riegel's 1.06 exponent is a population fit and is optimistic for the marathon.
- Sleep and readiness links are correlations, not causes.
- ACWR thresholds are debated. Treat ACWR as a trend to watch, not a risk score.

## Deploying

The app deploys as-is to [Streamlit Community Cloud](https://share.streamlit.io): **New
app → this repository → `main` → `app.py`**, with Python 3.12+. Each visitor's uploads
stay in their own session folder.

## Development

```bash
pytest -q
```

```
app.py              Streamlit dashboard
src/                one module per metric (loader, training_load, performance, streams, ...)
tests/              a test_<module>.py per module, plus end-to-end app tests
docs/               methodology and screenshot
data/raw/           drop your own export here (git-ignored)
SPEC.md             the original project specification
```

The synthetic sample and all caches live outside the project folder, in
`~/Library/Caches/strava-run-analytics` on macOS or `~/.cache/strava-run-analytics`
elsewhere. Set `STRAVA_DATA_DIR` to use a different location. To regenerate the
sample by hand, run `python -m src.generate_sample`.
