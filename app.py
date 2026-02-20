import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import os
import io
import re
import zipfile
import tempfile
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER

# ─────────────────────── PAGE CONFIG ────────────────────────
st.set_page_config(
    page_title="COP Analysis",
    page_icon="🦶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────── CUSTOM CSS ─────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem; border-radius: 16px; margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .main-header h1 { color: #e2e8f0; font-size: 2rem; font-weight: 700; margin: 0; }
    .main-header p  { color: #94a3b8; margin: 0.4rem 0 0 0; font-size: 0.95rem; }

    .metric-card {
        background: #1e293b; border: 1px solid #334155; border-radius: 12px;
        padding: 1.2rem 1.5rem; text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(0,0,0,0.3); }
    .metric-label { color: #94a3b8; font-size: 0.75rem; font-weight: 500;
                    text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 0.4rem; }
    .metric-value { color: #f1f5f9; font-size: 1.6rem; font-weight: 700; }
    .metric-unit  { color: #64748b; font-size: 0.75rem; font-weight: 400; margin-left: 2px; }

    .section-header {
        color: #e2e8f0; font-size: 1.1rem; font-weight: 600;
        margin: 1.5rem 0 1rem 0; padding-bottom: 0.5rem;
        border-bottom: 1px solid #334155;
    }
    .upload-zone {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        border: 2px dashed #334155; border-radius: 16px;
        padding: 3rem; text-align: center; margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #2563eb); color: white;
        border: none; border-radius: 8px; padding: 0.6rem 1.5rem;
        font-weight: 600; font-size: 0.9rem; width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        transform: translateY(-1px); box-shadow: 0 4px 15px rgba(59,130,246,0.4);
    }
    .result-box {
        background: #0f172a; border: 1px solid #1e3a5f; border-radius: 12px;
        padding: 1.5rem; font-family: 'Courier New', monospace;
        font-size: 0.85rem; color: #7dd3fc; line-height: 1.8; white-space: pre-wrap;
    }
    div[data-testid="stExpander"] {
        background: #1e293b; border: 1px solid #334155; border-radius: 12px;
    }
    /* Style the file uploader */
    div[data-testid="stFileUploader"] > div {
        background: #1e293b; border: 1px dashed #334155 !important;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════ ANALYSIS FUNCTIONS ═════════════════════

def calculate_time(df, time_col='devtime'):
    df = df.copy()
    df['time'] = df[time_col] - df[time_col].iloc[0]
    return df

def interpolate_dataframe(df1, df2):
    df2_i = pd.DataFrame()
    for col in df2.columns:
        if col == 'time':
            df2_i[col] = df1['time'].values
        elif col == 'ID':
            df2_i[col] = df2[col].iloc[0]
        elif pd.api.types.is_numeric_dtype(df2[col]):
            df2_i[col] = np.interp(df1['time'].values, df2['time'].values, df2[col].values)
        else:
            df2_i[col] = df2[col].iloc[0]
    return df2_i

def combine_cop(df1, df2, b_layout):
    """
    Combine CoP from two 60×45 cm boards placed side by side.
    Each board's local CoP is centered at (0,0):
      x ∈ [-30, +30], y ∈ [-22.5, +22.5]
    Global frame: LEFT board → [0,60], RIGHT board → [60,120], y → [0,45]
    """
    board_half_x = 30
    board_width  = 60
    y_shift      = 22.5

    if "Left_board" in b_layout.columns and "Right_board" in b_layout.columns:
        left_id = int(b_layout.iloc[0, 1])
    else:
        left_id = int(b_layout.iloc[0, 0])

    df_left, df_right = (df1, df2) if df1["ID"].iloc[0] == left_id else (df2, df1)

    time = df_left["time"].reset_index(drop=True)
    Wl = np.asarray(df_left["F"]);  Xl = np.asarray(df_left["x"]);  Yl = np.asarray(df_left["y"])
    Wr = np.asarray(df_right["F"]); Xr = np.asarray(df_right["x"]); Yr = np.asarray(df_right["y"])

    total = Wl + Wr; total[total == 0] = np.nan

    Xl_g = Xl + board_half_x
    Xr_g = Xr + board_half_x + board_width
    Yl_g = Yl + y_shift
    Yr_g = Yr + y_shift

    return pd.DataFrame({
        "time":   time,
        "CoP_x":  (Wl * Xl_g + Wr * Xr_g) / total,
        "CoP_y":  (Wl * Yl_g + Wr * Yr_g) / total,
        "CoP1_x": Xl_g, "CoP1_y": Yl_g,
        "CoP2_x": Xr_g, "CoP2_y": Yr_g,
        "Total_Weight":            total,
        "Left_Weight_Percentage":  (Wl / total) * 100,
        "Right_Weight_Percentage": (Wr / total) * 100,
    })

def hampel_filter(signal, window_size=5, n_sigmas=3):
    s = pd.Series(signal) if not isinstance(signal, pd.Series) else signal.copy()
    rm   = s.rolling(window=2*window_size, center=True).median()
    diff = np.abs(s - rm)
    mad  = diff.rolling(window=2*window_size, center=True).median()
    out  = diff > n_sigmas * 1.4826 * mad
    s[out] = rm[out]
    return s

def compute_sway_metrics(cop_x, cop_y):
    mx, my = np.nanmean(cop_x), np.nanmean(cop_y)
    dist   = np.sqrt((cop_x - mx)**2 + (cop_y - my)**2)
    sx, sy = np.nanstd(cop_x), np.nanstd(cop_y)
    chi    = 2.4477
    w, h   = 2*chi*sx, 2*chi*sy
    return {"Max_Excursion": np.nanmax(dist), "Sway_Area": np.pi*(w/2)*(h/2),
            "Mean_X": mx, "Mean_Y": my, "Ellipse_W": w, "Ellipse_H": h}

def calculate_cop_ranges(cop_df):
    mn_x, mx_x = cop_df['CoP_x'].min(), cop_df['CoP_x'].max()
    mn_y, mx_y = cop_df['CoP_y'].min(), cop_df['CoP_y'].max()
    t  = cop_df['time'].values
    dt = np.diff(t, prepend=t[0]); dt[dt == 0] = np.nan
    dx = np.diff(cop_df['CoP_x'].values, prepend=cop_df['CoP_x'].values[0])
    dy = np.diff(cop_df['CoP_y'].values, prepend=cop_df['CoP_y'].values[0])
    vel = np.sqrt((dx/dt)**2 + (dy/dt)**2)
    return {"min_CoP_x": mn_x, "max_CoP_x": mx_x,
            "min_CoP_y": mn_y, "max_CoP_y": mx_y,
            "AP_sway_range": mx_y - mn_y, "ML_sway_range": mx_x - mn_x,
            "cop_velocity": vel, "mean_velocity": np.nanmean(vel)}

def run_analysis(b1_bytes, b2_bytes, b_layout):
    cop_b1 = pd.read_csv(io.BytesIO(b1_bytes))
    cop_b2 = pd.read_csv(io.BytesIO(b2_bytes))
    cop_b1 = calculate_time(cop_b1.drop(columns=['systime'], errors='ignore'))
    cop_b2 = calculate_time(cop_b2.drop(columns=['systime'], errors='ignore'))
    ds_b2  = interpolate_dataframe(cop_b1, cop_b2)
    combined = combine_cop(cop_b1, ds_b2, b_layout)
    fx = hampel_filter(combined['CoP_x'])
    fy = hampel_filter(combined['CoP_y'])
    exc   = compute_sway_metrics(fx.values, fy.values)
    rngs  = calculate_cop_ranges(combined)
    avg_l = np.nanmean(combined['Left_Weight_Percentage'])
    avg_r = np.nanmean(combined['Right_Weight_Percentage'])
    return combined, fx, fy, exc, rngs, avg_l, avg_r


# ═══════════════════ ZIP LOADING ════════════════════════════

def detect_board_sets_from_files(file_map):
    """
    file_map: dict of {filename: bytes}
    Returns list of {label, b1_name, b2_name}
    """
    csvs = sorted([
        f for f in file_map
        if f.endswith('.csv') and 'min_max' not in f.lower()
    ])

    pairs = {}
    for f in csvs:
        m = re.match(r'^(.+)-([12])\.csv$', f)
        if m:
            stem, board_num = m.group(1), m.group(2)
            if stem not in pairs: pairs[stem] = {}
            pairs[stem][board_num] = f

    sets = []
    for stem, boards in sorted(pairs.items()):
        if '1' in boards and '2' in boards:
            sets.append({
                "label":  stem,
                "b1_name": boards['1'],
                "b2_name": boards['2'],
            })

    if not sets and len(csvs) >= 2:
        sets.append({
            "label":  csvs[0].replace('.csv', ''),
            "b1_name": csvs[0],
            "b2_name": csvs[1],
        })
    return sets


def load_session_from_zip(uploaded_file):
    """
    Extract ZIP in memory. Returns:
      sets        – list of board-set dicts
      file_map    – {filename: bytes} for assessment CSVs
      b_layout    – DataFrame from devicesetup.csv
      session_name – string
    """
    file_map     = {}   # assessment CSVs
    b_layout     = None
    session_name = "Session"

    with zipfile.ZipFile(uploaded_file) as zf:
        names = zf.namelist()

        for name in names:
            basename = os.path.basename(name)
            parts    = name.replace("\\", "/").split("/")

            # Grab session name from top-level folder
            if len(parts) >= 2 and not session_name.startswith("Session"):
                session_name = parts[0]

            # assessment CSVs
            if "assessment" in parts and basename.endswith(".csv") and "min_max" not in basename.lower():
                file_map[basename] = zf.read(name)

            # devicesetup.csv
            if "Board_setup" in parts and basename == "devicesetup.csv":
                b_layout = pd.read_csv(io.BytesIO(zf.read(name)))

        # Derive session name from zip root folder
        roots = {n.replace("\\", "/").split("/")[0] for n in names if "/" in n}
        if roots:
            session_name = sorted(roots)[0]

    if b_layout is None:
        raise FileNotFoundError("devicesetup.csv not found inside the ZIP.")
    if not file_map:
        raise FileNotFoundError("No assessment CSV files found inside the ZIP.")

    sets = detect_board_sets_from_files(file_map)
    if not sets:
        raise FileNotFoundError("No paired board CSV files found in 'assessment' folder.")

    return sets, file_map, b_layout, session_name


# ═══════════════════ PLOTLY CHARTS ══════════════════════════

DARK   = '#0f172a'; PANEL  = '#1e293b'; GRID   = '#334155'
BLUE   = '#60a5fa'; GREEN  = '#34d399'; ORANGE = '#fb923c'
PURPLE = '#a78bfa'; RED    = '#f87171'; TEXT   = '#e2e8f0'; MUTED = '#94a3b8'

def _ellipse_xy(cx, cy, a, b, n=300):
    t = np.linspace(0, 2*np.pi, n)
    return cx + (a/2)*np.cos(t), cy + (b/2)*np.sin(t)

def _base_ax():
    return dict(gridcolor=GRID, zerolinecolor=GRID, showline=True, linecolor=GRID)

def plot_trajectory(fx, fy, exc, session_name):
    ex, ey = _ellipse_xy(exc['Mean_X'], exc['Mean_Y'], exc['Ellipse_W'], exc['Ellipse_H'])
    fig = go.Figure()
    fig.add_vline(x=60, line=dict(color=GRID, dash='dot', width=1.5))
    fig.add_annotation(x=30,  y=43.5, text="Left Board",  showarrow=False, font=dict(color=MUTED, size=11))
    fig.add_annotation(x=90, y=43.5, text="Right Board", showarrow=False, font=dict(color=MUTED, size=11))
    fig.add_trace(go.Scatter(x=fx, y=fy, mode='lines',
        line=dict(color=BLUE, width=1.2), opacity=0.75, name='CoP Path',
        hovertemplate='X: %{x:.2f} cm<br>Y: %{y:.2f} cm<extra></extra>'))
    fig.add_trace(go.Scatter(x=ex, y=ey, mode='lines',
        line=dict(color=RED, width=2, dash='dash'), name='95% Confidence Ellipse'))
    fig.add_trace(go.Scatter(x=[exc['Mean_X']], y=[exc['Mean_Y']], mode='markers',
        marker=dict(color=RED, size=12, symbol='x', line=dict(width=2.5, color=RED)),
        name='Mean CoP',
        hovertemplate=f"Mean X: {exc['Mean_X']:.2f} cm<br>Mean Y: {exc['Mean_Y']:.2f} cm<extra></extra>"))
    fig.update_layout(
        title=dict(text=f'CoP Trajectory  ·  {session_name}', font=dict(color=TEXT, size=13)),
        paper_bgcolor=DARK, plot_bgcolor=PANEL, font=dict(color=MUTED, size=11),
        xaxis=dict(**_base_ax(), range=[0, 120], title='CoP X (cm)', dtick=20, fixedrange=False),
        yaxis=dict(**_base_ax(), range=[0, 45],  title='CoP Y (cm)', dtick=5,  fixedrange=False,
                   scaleanchor='x', scaleratio=1),
        legend=dict(bgcolor='rgba(30,41,59,0.85)', bordercolor=GRID, borderwidth=1, font=dict(color=TEXT)),
        height=480, margin=dict(l=55, r=20, t=50, b=45),
        dragmode='zoom',
        modebar_add=['zoom', 'pan', 'zoomIn2d', 'zoomOut2d', 'resetScale2d'],
    )
    return fig

def plot_timeseries(combined, fx, fy, cop_ranges):
    time  = combined['time'].values
    avg_l = np.nanmean(combined['Left_Weight_Percentage'])
    avg_r = np.nanmean(combined['Right_Weight_Percentage'])
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=('CoP X – Time Series', 'CoP Y – Time Series',
                        'Weight Distribution (%)', 'CoP Velocity (cm/s)'),
        horizontal_spacing=0.10, vertical_spacing=0.16)

    fig.add_trace(go.Scatter(x=time, y=fx, mode='lines', line=dict(color=BLUE, width=1),
        name='CoP X', hovertemplate='t=%{x:.1f}s  X=%{y:.2f}cm<extra></extra>'), row=1, col=1)
    fig.add_hline(y=np.nanmean(fx), line=dict(color=RED, dash='dash', width=1.2),
        annotation_text=f'mean {np.nanmean(fx):.2f}', annotation_font_color=RED, row=1, col=1)

    fig.add_trace(go.Scatter(x=time, y=fy, mode='lines', line=dict(color=GREEN, width=1),
        name='CoP Y', hovertemplate='t=%{x:.1f}s  Y=%{y:.2f}cm<extra></extra>'), row=1, col=2)
    fig.add_hline(y=np.nanmean(fy), line=dict(color=RED, dash='dash', width=1.2),
        annotation_text=f'mean {np.nanmean(fy):.2f}', annotation_font_color=RED, row=1, col=2)

    fig.add_trace(go.Bar(x=['Left', 'Right'], y=[avg_l, avg_r],
        marker_color=[ORANGE, PURPLE],
        text=[f'{avg_l:.1f}%', f'{avg_r:.1f}%'], textposition='outside',
        textfont=dict(color=TEXT, size=13), name='Weight %',
        hovertemplate='%{x}: %{y:.2f}%<extra></extra>'), row=2, col=1)
    fig.add_hline(y=50, line=dict(color=GRID, dash='dash', width=1),
        annotation_text='50% balance', annotation_font_color=MUTED, row=2, col=1)

    vel   = cop_ranges['cop_velocity']
    vel_c = np.where(np.isfinite(vel), vel, np.nan)
    fig.add_trace(go.Scatter(x=time[:len(vel_c)], y=vel_c, mode='lines',
        line=dict(color=PURPLE, width=0.9), opacity=0.85, name='Velocity',
        hovertemplate='t=%{x:.1f}s  v=%{y:.2f}cm/s<extra></extra>'), row=2, col=2)
    fig.add_hline(y=cop_ranges['mean_velocity'],
        line=dict(color=GREEN, dash='dash', width=1.5),
        annotation_text=f"mean {cop_ranges['mean_velocity']:.2f}",
        annotation_font_color=GREEN, row=2, col=2)

    fig.update_layout(
        paper_bgcolor=DARK, plot_bgcolor=PANEL, font=dict(color=MUTED, size=11),
        height=580, showlegend=False, margin=dict(l=55, r=20, t=55, b=45))
    for ax in fig.layout:
        if ax.startswith('xaxis') or ax.startswith('yaxis'):
            fig.layout[ax].update(**_base_ax())
    for ann in fig.layout.annotations:
        ann.update(font=dict(color=TEXT, size=12))
    fig.update_yaxes(range=[0, 115], row=2, col=1)
    return fig


# ═══════════════════ PDF REPORT ═════════════════════════════

def _static_traj_png(fx, fy, exc):
    fig, ax = plt.subplots(figsize=(7, 3.2), facecolor=DARK)
    ax.set_facecolor(PANEL)
    ax.plot(fx, fy, color=BLUE, alpha=0.65, linewidth=0.8)
    ex, ey = _ellipse_xy(exc['Mean_X'], exc['Mean_Y'], exc['Ellipse_W'], exc['Ellipse_H'])
    ax.plot(ex, ey, color=RED, linewidth=1.5, linestyle='--')
    ax.scatter([exc['Mean_X']], [exc['Mean_Y']], color=RED, s=55, marker='x', linewidths=2)
    ax.set_xlim(0, 120); ax.set_ylim(0, 45)
    ax.axvline(60, color=GRID, linewidth=0.8, linestyle=':')
    ax.set_xlabel('CoP X (cm)', color=MUTED, fontsize=9)
    ax.set_ylabel('CoP Y (cm)', color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.4)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight', facecolor=DARK)
    plt.close(fig)
    buf.seek(0)
    return buf

def generate_pdf(metrics, session_name, set_label, fx, fy, exc):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    title_s   = ParagraphStyle('T', parent=styles['Title'], fontSize=18,
                                textColor=colors.HexColor('#1e40af'), alignment=TA_CENTER, spaceAfter=4)
    sub_s     = ParagraphStyle('S', parent=styles['Normal'], fontSize=10,
                                textColor=colors.HexColor('#64748b'), alignment=TA_CENTER, spaceAfter=16)
    section_s = ParagraphStyle('H', parent=styles['Heading2'], fontSize=13,
                                textColor=colors.HexColor('#1e40af'), spaceBefore=14, spaceAfter=6)
    body_s    = ParagraphStyle('B', parent=styles['Normal'], fontSize=10, leading=16)

    story = [
        Paragraph("Center of Pressure Analysis Report", title_s),
        Paragraph(f"Session: {session_name}  ·  Set: {set_label}", sub_s),
        Spacer(1, 0.3*cm),
        RLImage(_static_traj_png(fx, fy, exc), width=15*cm, height=6.8*cm),
        Spacer(1, 0.4*cm),
        Paragraph("CoP Metrics Summary", section_s),
    ]
    rows = [
        ['Parameter', 'Value', 'Unit'],
        ['Max CoP Excursion',  f"{metrics['Max_Excursion']:.3f}", 'cm'],
        ['Sway Area (95% CI)', f"{metrics['Sway_Area']:.3f}",    'cm²'],
        ['Mean CoP Velocity',  f"{metrics['mean_velocity']:.3f}",'cm/s'],
        ['ML Sway Range',      f"{metrics['ML_sway_range']:.3f}",'cm'],
        ['AP Sway Range',      f"{metrics['AP_sway_range']:.3f}",'cm'],
        ['Min CoP X',          f"{metrics['min_CoP_x']:.3f}",   'cm'],
        ['Max CoP X',          f"{metrics['max_CoP_x']:.3f}",   'cm'],
        ['Min CoP Y',          f"{metrics['min_CoP_y']:.3f}",   'cm'],
        ['Max CoP Y',          f"{metrics['max_CoP_y']:.3f}",   'cm'],
        ['Left Weight %',      f"{metrics['Left_pct']:.2f}",    '%'],
        ['Right Weight %',     f"{metrics['Right_pct']:.2f}",   '%'],
    ]
    t = Table(rows, colWidths=[8*cm, 4*cm, 3*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',     (0,0), (-1,0),  colors.HexColor('#1e40af')),
        ('TEXTCOLOR',      (0,0), (-1,0),  colors.white),
        ('FONTNAME',       (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',       (0,0), (-1,-1), 10),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8fafc'), colors.white]),
        ('GRID',           (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
        ('ALIGN',          (1,0), (-1,-1), 'CENTER'),
        ('VALIGN',         (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING',     (0,0), (-1,-1), 6),
        ('BOTTOMPADDING',  (0,0), (-1,-1), 6),
        ('LEFTPADDING',    (0,0), (0,-1),  10),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph("Clinical Interpretation", section_s))
    sym = ("Good bilateral symmetry (within 10%)."
           if abs(metrics['Left_pct'] - 50) < 10
           else "Notable asymmetry detected — consider targeted rehabilitation.")
    story.append(Paragraph(
        f"<b>Balance:</b> Left {metrics['Left_pct']:.1f}% / Right {metrics['Right_pct']:.1f}%. {sym}<br/><br/>"
        f"<b>Sway:</b> ML {metrics['ML_sway_range']:.2f} cm, AP {metrics['AP_sway_range']:.2f} cm. "
        f"Max excursion {metrics['Max_Excursion']:.2f} cm.<br/><br/>"
        f"<b>Velocity:</b> Mean CoP velocity {metrics['mean_velocity']:.2f} cm/s.", body_s))
    doc.build(story)
    buf.seek(0)
    return buf


# ═══════════════════ UI HELPERS ═════════════════════════════

def metric_card(label, value, unit=''):
    return (f'<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}'
            f'<span class="metric-unit">{unit}</span></div></div>')


# ═══════════════════ MAIN UI ════════════════════════════════

st.markdown("""
<div class="main-header">
  <h1>🦶 COP Analysis Dashboard</h1>
  <p>Upload your session ZIP to compute Center of Pressure metrics from dual force-plate data.</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    hampel_window = st.slider("Hampel Filter Window", 3, 15, 5, 1)
    hampel_sigma  = st.slider("Hampel Sigma",         1, 5,  3, 1)

    st.markdown("---")
    st.markdown("### 📁 Expected ZIP Structure")
    st.code("""SessionD.../
├── assessment/
│   ├── *-1-1.csv  ← Set 1 Board 1
│   ├── *-1-2.csv  ← Set 1 Board 2
│   ├── *-2-1.csv  ← Set 2 (optional)
│   └── *-2-2.csv  ← Set 2 (optional)
├── Board_setup/
│   └── devicesetup.csv
├── Rawdata/
└── Gamedata/""", language="text")

    st.markdown("---")
    st.markdown("### ℹ️ How to use")
    st.markdown(
        "1. Right-click your **SessionD…** folder\n"
        "2. → **Send to** → **Compressed (ZIP)**\n"
        "3. Upload the ZIP here\n"
        "4. Select a board set if multiple found\n"
        "5. Click **▶ Analyse**\n\n"
        "**Chart controls:**\n"
        "- 🖱 Drag to zoom · Double-click to reset\n"
        "- Toolbar (top-right): pan / zoom in / out"
    )

    st.markdown("---")
    st.markdown("### 🔗 Source Code")
    st.markdown("[View on GitHub](https://github.com)")

# ── Step 1: Upload ZIP ───────────────────────────────────────
st.markdown('<div class="section-header">📂 Step 1 — Upload Session ZIP</div>',
            unsafe_allow_html=True)

uploaded_zip = st.file_uploader(
    "Upload your session ZIP file",
    type=["zip"],
    label_visibility="collapsed",
    help="Right-click your SessionD folder → Send to → Compressed ZIP"
)

if not uploaded_zip:
    st.markdown("""
    <div class="upload-zone">
      <h3 style="color:#94a3b8;margin:0 0 0.5rem 0;">📦 Drop your Session ZIP here</h3>
      <p style="color:#64748b;margin:0 0 1rem 0;font-size:0.9rem;">
        ZIP must contain <code>assessment/</code> and <code>Board_setup/</code> folders.
      </p>
      <p style="color:#475569;margin:0;font-size:0.8rem;">
        Windows: Right-click folder → Send to → Compressed (zipped) folder
      </p>
    </div>""", unsafe_allow_html=True)
    st.stop()

# Parse ZIP (cache by file name + size to avoid re-parsing on every interaction)
zip_key = f"{uploaded_zip.name}_{uploaded_zip.size}"
if st.session_state.get('zip_key') != zip_key:
    with st.spinner("📦 Reading ZIP..."):
        try:
            sets, file_map, b_layout, session_name = load_session_from_zip(uploaded_zip)
            st.session_state['zip_key']      = zip_key
            st.session_state['sets']         = sets
            st.session_state['file_map']     = file_map
            st.session_state['b_layout']     = b_layout
            st.session_state['session_name'] = session_name
        except Exception as e:
            st.error(f"❌ {e}"); st.stop()

sets         = st.session_state['sets']
file_map     = st.session_state['file_map']
b_layout     = st.session_state['b_layout']
session_name = st.session_state['session_name']

st.success(f"✅ **{session_name}**  —  {len(sets)} board set(s) found")

# ── Step 2: Board Set Selection ──────────────────────────────
st.markdown('<div class="section-header">🗂️ Step 2 — Select Board Set</div>',
            unsafe_allow_html=True)

if len(sets) == 1:
    st.info(f"Single board set: **{sets[0]['label']}**")
    selected_idx = 0
else:
    short_labels = []
    for i, s in enumerate(sets):
        m = re.search(r'(\d{4}-\d{2}-\d{2}[_T]\d{2}[-:]\d{2}[-:]\d{2})', s['label'])
        short = m.group(1) if m else s['label'][-30:]
        short_labels.append(f"Set {i+1}  ·  {short}")

    selected_idx = st.radio(
        "Choose the board set to analyse:",
        options=list(range(len(sets))),
        format_func=lambda i: short_labels[i],
        horizontal=True,
    )

chosen = sets[selected_idx]
with st.expander("📄 File pair details", expanded=False):
    c1, c2 = st.columns(2)
    c1.markdown(f"**Board 1:** `{chosen['b1_name']}`")
    c2.markdown(f"**Board 2:** `{chosen['b2_name']}`")

# ── Step 3: Analyse ──────────────────────────────────────────
st.markdown('<div class="section-header">▶ Step 3 — Run Analysis</div>',
            unsafe_allow_html=True)

analyse_btn = st.button("▶  Analyse Selected Set")

if not analyse_btn:
    st.stop()

with st.spinner("⚙️ Running COP analysis..."):
    try:
        combined, fx, fy, exc, rngs, avg_l, avg_r = run_analysis(
            file_map[chosen['b1_name']],
            file_map[chosen['b2_name']],
            b_layout)
    except Exception as e:
        st.error(f"❌ Analysis error: {e}"); st.exception(e); st.stop()

# ── Metrics ───────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 Key Metrics</div>', unsafe_allow_html=True)
cols = st.columns(6)
for col, (lbl, val, unit) in zip(cols, [
    ("Max Excursion", f"{exc['Max_Excursion']:.2f}", "cm"),
    ("Sway Area",     f"{exc['Sway_Area']:.2f}",     "cm²"),
    ("Mean Velocity", f"{rngs['mean_velocity']:.2f}", "cm/s"),
    ("ML Sway",       f"{rngs['ML_sway_range']:.2f}", "cm"),
    ("AP Sway",       f"{rngs['AP_sway_range']:.2f}", "cm"),
    ("Left / Right",  f"{avg_l:.1f} / {avg_r:.1f}",  "%"),
]):
    col.markdown(metric_card(lbl, val, unit), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Trajectory ────────────────────────────────────────────────
st.markdown('<div class="section-header">📍 CoP Trajectory  '
            '<span style="font-size:0.8rem;color:#64748b;font-weight:400;">'
            '(drag to zoom · double-click to reset)</span></div>',
            unsafe_allow_html=True)
st.plotly_chart(plot_trajectory(fx.values, fy.values, exc, session_name),
    use_container_width=True,
    config={'scrollZoom': True, 'displayModeBar': True,
            'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            'toImageButtonOptions': {'format': 'png', 'scale': 2}})

# ── Time Series ───────────────────────────────────────────────
st.markdown('<div class="section-header">📈 Time Series & Distributions</div>',
            unsafe_allow_html=True)
st.plotly_chart(plot_timeseries(combined, fx.values, fy.values, rngs),
    use_container_width=True,
    config={'scrollZoom': True, 'displayModeBar': True})

# ── Raw data ──────────────────────────────────────────────────
with st.expander("🔬 Raw Combined CoP Data", expanded=False):
    st.dataframe(combined.head(50), use_container_width=True)

# ── Report ────────────────────────────────────────────────────
st.markdown('<div class="section-header">📄 Analysis Report</div>', unsafe_allow_html=True)
report_text = f"""Center of Pressure (CoP) Metrics
===================================
Session  : {session_name}
Set      : {chosen['label']}
Board 1  : {chosen['b1_name']}
Board 2  : {chosen['b2_name']}
===================================

CoP Excursion Range  : {exc['Max_Excursion']:.4f} cm
CoP Mean Velocity    : {rngs['mean_velocity']:.4f} cm/s
Sway Area (95% CI)   : {exc['Sway_Area']:.4f} cm²

CoP Range – X Axis
  Min CoP_x          : {rngs['min_CoP_x']:.4f} cm
  Max CoP_x          : {rngs['max_CoP_x']:.4f} cm

CoP Range – Y Axis
  Min CoP_y          : {rngs['min_CoP_y']:.4f} cm
  Max CoP_y          : {rngs['max_CoP_y']:.4f} cm

Sway Ranges
  ML (Mediolateral)  : {rngs['ML_sway_range']:.4f} cm
  AP (Anterior-Post) : {rngs['AP_sway_range']:.4f} cm

Weight Distribution
  Left  %            : {avg_l:.4f} %
  Right %            : {avg_r:.4f} %

==================================="""
st.markdown(f'<div class="result-box">{report_text}</div>', unsafe_allow_html=True)

# ── Downloads ─────────────────────────────────────────────────
st.markdown('<div class="section-header">⬇️ Downloads</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    st.download_button("📄 Download Text Report",
        data=report_text.encode('utf-8'),
        file_name=f"COP_{session_name}_{chosen['label']}.txt",
        mime="text/plain")
with c2:
    metrics_d = {**exc, **rngs, 'Left_pct': avg_l, 'Right_pct': avg_r}
    metrics_d.pop('cop_velocity', None)
    pdf_buf = generate_pdf(metrics_d, session_name, chosen['label'], fx.values, fy.values, exc)
    st.download_button("📑 Download PDF Report",
        data=pdf_buf,
        file_name=f"COP_{session_name}_{chosen['label']}.pdf",
        mime="application/pdf")

st.markdown("---")
st.markdown('<p style="text-align:center;color:#64748b;font-size:0.8rem;">'
            'COP Analysis Dashboard · Built with Streamlit</p>',
            unsafe_allow_html=True)
