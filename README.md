# 🦶 COP Analysis Dashboard

A **Center of Pressure (CoP)** analysis tool for dual force-plate balance assessments.  
Upload your session ZIP → pick a board set → get interactive charts + PDF report instantly.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

---

## Features

- 📦 Upload session ZIP directly in the browser — no local installation needed
- 🗂️ Auto-detects multiple board sets within a session
- 📍 Interactive CoP trajectory plot (zoom, pan, hover)
- 📈 Time series: CoP X/Y, weight distribution, velocity
- 📊 Key metrics: Max Excursion, Sway Area, ML/AP Sway, Mean Velocity
- 📑 Downloadable PDF and TXT reports

## Expected ZIP Structure

```
SessionD_YYYY-MM-DD_THH-MM-SS/
├── assessment/
│   ├── *-1-1.csv        ← Board set 1, Board 1
│   ├── *-1-2.csv        ← Board set 1, Board 2
│   ├── *-2-1.csv        ← Board set 2, Board 1 (optional)
│   └── *-2-2.csv        ← Board set 2, Board 2 (optional)
├── Board_setup/
│   └── devicesetup.csv
├── Rawdata/
└── Gamedata/
```

## CoP Computation

Each board reports CoP in its local frame (centered at origin):
- **x** ∈ [−30, +30] cm
- **y** ∈ [−22.5, +22.5] cm

Global frame mapping (two 60×45 cm boards side by side):
| Board | Global X | Global Y |
|-------|----------|----------|
| Left  | `local_x + 30` → [0, 60] | `local_y + 22.5` |
| Right | `local_x + 90` → [60, 120] | `local_y + 22.5` |

Combined CoP = weighted average by force (N).

## Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/cop-analysis.git
cd cop-analysis
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud

See the [deployment guide](#deployment) below.
