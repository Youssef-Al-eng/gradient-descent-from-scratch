import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from optimizers import (
    SGD, RMSProp, Adam,
    generate_linear_data, run_linear_regression, mse_loss,
    generate_binary_data, run_logistic_regression, bce_loss,
    sigmoid, accuracy
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gradient Descent Visualizer",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}
.stApp { background: #0a0e1a; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f1526 !important;
    border-right: 1px solid #1e2d4a;
}
section[data-testid="stSidebar"] * { color: #c8d8f0 !important; }

/* Main header */
.main-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #4fc3f7 0%, #7c4dff 50%, #e040fb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
    letter-spacing: -1px;
}
.sub-header {
    color: #4a6080;
    font-size: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 0;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #111827, #1a2540);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 8px 0;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #4fc3f7; }
.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #4a6080;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: #4fc3f7;
    margin-top: 4px;
}
.metric-value.green { color: #4ade80; }
.metric-value.purple { color: #a78bfa; }
.metric-value.orange { color: #fb923c; }

/* Section titles */
.section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #4a6080;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-bottom: 1px solid #1e2d4a;
    padding-bottom: 8px;
    margin-bottom: 16px;
    margin-top: 24px;
}

/* Optimizer badges */
.opt-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    margin: 2px;
}
.badge-sgd { background: #1a2a1a; color: #4ade80; border: 1px solid #4ade80; }
.badge-adam { background: #1a1a2a; color: #a78bfa; border: 1px solid #a78bfa; }
.badge-rms { background: #2a1a1a; color: #fb923c; border: 1px solid #fb923c; }

/* Run button */
div.stButton > button {
    background: linear-gradient(135deg, #4fc3f7, #7c4dff) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 1px !important;
    padding: 12px 28px !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
div.stButton > button:hover { opacity: 0.85 !important; }

/* Plot container */
.plot-container {
    background: #0f1526;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 4px;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib dark theme ────────────────────────────────────────────────────
DARK_BG   = "#0a0e1a"
PANEL_BG  = "#0f1526"
GRID_COL  = "#1e2d4a"
TEXT_COL  = "#8aa8c8"
CYAN      = "#4fc3f7"
PURPLE    = "#a78bfa"
ORANGE    = "#fb923c"
GREEN     = "#4ade80"
PINK      = "#e040fb"

OPT_COLORS = {"SGD": GREEN, "RMSProp": ORANGE, "Adam": PURPLE}

def apply_dark_style(fig):
    fig.patch.set_facecolor(PANEL_BG)

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(DARK_BG)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color(GRID_COL)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.set_title(title, color="#c8d8f0", fontsize=11, fontweight='bold', pad=10,
                 fontfamily='monospace')
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color=GRID_COL, linewidth=0.5, alpha=0.7)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p style="font-family:JetBrains Mono;font-size:1.2rem;font-weight:700;color:#4fc3f7;">⚙ CONFIG</p>', unsafe_allow_html=True)

    task = st.selectbox("Task", ["Linear Regression", "Logistic Regression"], index=0)

    st.markdown('<div class="section-title">Optimizer Selection</div>', unsafe_allow_html=True)
    use_sgd   = st.checkbox("SGD",      value=True)
    use_adam  = st.checkbox("Adam",     value=True)
    use_rms   = st.checkbox("RMSProp",  value=True)

    st.markdown('<div class="section-title">Hyperparameters</div>', unsafe_allow_html=True)
    lr       = st.slider("Learning Rate", 1e-4, 0.5, 0.05, step=0.001, format="%.4f")
    epochs   = st.slider("Epochs", 50, 1000, 300, step=50)
    use_mini = st.checkbox("Mini-batch SGD", value=False)
    batch_sz = st.slider("Batch Size", 8, 128, 32, step=8, disabled=not use_mini)

    st.markdown('<div class="section-title">Data</div>', unsafe_allow_html=True)
    n_samples = st.slider("Samples", 50, 500, 150, step=50)
    noise     = st.slider("Noise Level", 0.0, 2.0, 0.4, step=0.05)
    seed      = st.number_input("Random Seed", value=42, step=1)

    run_btn = st.button("▶  RUN EXPERIMENT")

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">∇ Gradient Descent Lab</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">optimizer comparison · loss landscape · convergence analysis</p>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Defaults in session state ────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

# ── Run experiment ───────────────────────────────────────────────────────────
if run_btn:
    optimizers = []
    if use_sgd:  optimizers.append(SGD(lr=lr))
    if use_rms:  optimizers.append(RMSProp(lr=lr))
    if use_adam: optimizers.append(Adam(lr=lr))
    if not optimizers:
        st.warning("Select at least one optimizer.")
        st.stop()

    batch = batch_sz if use_mini else None
    np.random.seed(int(seed))

    if task == "Linear Regression":
        X, y = generate_linear_data(n_samples, noise, int(seed))
        results = []
        for opt in optimizers:
            losses, params, ph = run_linear_regression(X, y, opt, epochs, batch)
            results.append({"name": opt.name, "losses": losses, "params": params, "history": ph})
        st.session_state.results = {"task": "linear", "X": X, "y": y, "results": results}

    else:
        X, y = generate_binary_data(n_samples, int(seed))
        results = []
        for opt in optimizers:
            losses, params = run_logistic_regression(X, y, opt, epochs, batch)
            acc = accuracy(X, y, params["w"], params["b"])
            results.append({"name": opt.name, "losses": losses, "params": params, "accuracy": acc})
        st.session_state.results = {"task": "logistic", "X": X, "y": y, "results": results}

# ── Visualize ────────────────────────────────────────────────────────────────
data = st.session_state.results

if data is None:
    # Welcome state
    st.markdown("""
    <div style="text-align:center;padding:80px 40px;background:#0f1526;border:1px dashed #1e2d4a;border-radius:16px;margin-top:20px;">
        <div style="font-family:JetBrains Mono;font-size:3rem;color:#1e2d4a;">∂L/∂w</div>
        <div style="color:#4a6080;font-family:JetBrains Mono;font-size:0.85rem;margin-top:12px;">
            Configure parameters in the sidebar and click RUN EXPERIMENT
        </div>
        <div style="margin-top:24px;display:flex;justify-content:center;gap:12px;flex-wrap:wrap;">
            <span class="opt-badge badge-sgd">SGD</span>
            <span class="opt-badge badge-adam">Adam</span>
            <span class="opt-badge badge-rms">RMSProp</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

results = data["results"]
X, y = data["X"], data["y"]

# ── Metrics row ──────────────────────────────────────────────────────────────
cols = st.columns(len(results) + 1)
with cols[0]:
    label = "Final MSE" if data["task"] == "linear" else "Final BCE"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Task</div>
        <div class="metric-value" style="font-size:1rem;margin-top:6px;">
            {"📈 Linear Reg." if data["task"]=="linear" else "🔵 Logistic Reg."}
        </div>
    </div>""", unsafe_allow_html=True)

color_cls = {"SGD": "green", "Adam": "purple", "RMSProp": "orange"}
for i, r in enumerate(results):
    final_loss = r["losses"][-1]
    extra = f'<div class="metric-label" style="margin-top:10px;">Accuracy</div><div class="metric-value {color_cls[r["name"]]}" style="font-size:1rem;">{r["accuracy"]*100:.1f}%</div>' if "accuracy" in r else ""
    with cols[i + 1]:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{r["name"]}</div>
            <div class="metric-value {color_cls[r["name"]]}">{final_loss:.5f}</div>
            <div class="metric-label" style="margin-top:6px;">Final Loss</div>
            {extra}
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Plots ─────────────────────────────────────────────────────────────────────
if data["task"] == "linear":
    fig = plt.figure(figsize=(18, 10), facecolor=PANEL_BG)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Loss curves
    ax1 = fig.add_subplot(gs[0, :2])
    apply_dark_style(fig)
    style_ax(ax1, "Loss Curves", "Epoch", "MSE Loss")
    for r in results:
        ax1.plot(r["losses"], color=OPT_COLORS[r["name"]], lw=2, label=r["name"], alpha=0.9)
        ax1.axhline(r["losses"][-1], color=OPT_COLORS[r["name"]], lw=0.8, ls=":", alpha=0.5)
    ax1.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=10)

    # 2. Log scale loss
    ax2 = fig.add_subplot(gs[0, 2])
    style_ax(ax2, "Log-Scale Loss", "Epoch", "log(MSE)")
    for r in results:
        ax2.semilogy(r["losses"], color=OPT_COLORS[r["name"]], lw=2, label=r["name"], alpha=0.9)
    ax2.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=9)

    # 3. Fit line
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "Fitted Lines", "X", "y")
    ax3.scatter(X, y, color=CYAN, s=18, alpha=0.4, zorder=2)
    xr = np.linspace(X.min(), X.max(), 200)
    for r in results:
        w, b = r["params"]["w"], r["params"]["b"]
        ax3.plot(xr, w * xr + b, color=OPT_COLORS[r["name"]], lw=2, label=r["name"])
    ax3.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=9)

    # 4. Weight trajectory
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "Weight Trajectory (w)", "Epoch", "w value")
    for r in results:
        ws = [h["w"] for h in r["history"]]
        ax4.plot(ws, color=OPT_COLORS[r["name"]], lw=1.8, label=r["name"])
        ax4.axhline(ws[-1], color=OPT_COLORS[r["name"]], lw=0.7, ls="--", alpha=0.4)
    ax4.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=9)

    # 5. Loss contour + param path
    ax5 = fig.add_subplot(gs[1, 2])
    style_ax(ax5, "Loss Landscape", "w", "b")
    w_range = np.linspace(-1, 5, 80)
    b_range = np.linspace(-2, 4, 80)
    W, B = np.meshgrid(w_range, b_range)
    Z = np.array([[mse_loss(X, y, wi, bi) for wi in w_range] for bi in b_range])
    cmap = LinearSegmentedColormap.from_list("dark_blue", [DARK_BG, "#1e3a5f", CYAN])
    ax5.contourf(W, B, Z, levels=30, cmap=cmap, alpha=0.85)
    ax5.contour(W, B, Z, levels=12, colors=GRID_COL, linewidths=0.5, alpha=0.5)
    for r in results:
        ws = [h["w"] for h in r["history"]]
        bs = [h["b"] for h in r["history"]]
        ax5.plot(ws, bs, color=OPT_COLORS[r["name"]], lw=1.5, alpha=0.9, label=r["name"])
        ax5.scatter(ws[-1], bs[-1], color=OPT_COLORS[r["name"]], s=60, zorder=5)
    ax5.scatter([0], [0], color="white", marker="x", s=80, zorder=6, label="Start")
    ax5.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=8)

    st.markdown('<div class="plot-container">', unsafe_allow_html=True)
    st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

else:
    # Logistic regression
    fig = plt.figure(figsize=(18, 8), facecolor=PANEL_BG)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # 1. Loss curves
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "BCE Loss Curves", "Epoch", "Binary Cross-Entropy")
    for r in results:
        ax1.plot(r["losses"], color=OPT_COLORS[r["name"]], lw=2, label=r["name"])
    ax1.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=10)

    # 2. Decision boundaries
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "Decision Boundaries", "Feature 1", "Feature 2")
    xx = np.linspace(X[:, 0].min() - .5, X[:, 0].max() + .5, 200)
    yy = np.linspace(X[:, 1].min() - .5, X[:, 1].max() + .5, 200)
    XX, YY = np.meshgrid(xx, yy)
    grid = np.c_[XX.ravel(), YY.ravel()]
    ax2.scatter(X[y == 0, 0], X[y == 0, 1], color=CYAN, s=20, alpha=0.5, label="Class 0")
    ax2.scatter(X[y == 1, 0], X[y == 1, 1], color=PINK, s=20, alpha=0.5, label="Class 1")
    for r in results:
        probs = sigmoid(grid @ r["params"]["w"] + r["params"]["b"]).reshape(XX.shape)
        ax2.contour(XX, YY, probs, levels=[0.5], colors=[OPT_COLORS[r["name"]]], linewidths=2)
    ax2.legend(facecolor=DARK_BG, labelcolor="white", framealpha=0.8, fontsize=9)

    # 3. Accuracy bar
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "Final Accuracy", "Optimizer", "Accuracy (%)")
    names = [r["name"] for r in results]
    accs  = [r["accuracy"] * 100 for r in results]
    clrs  = [OPT_COLORS[n] for n in names]
    bars  = ax3.bar(names, accs, color=clrs, alpha=0.85, width=0.5)
    for bar, acc in zip(bars, accs):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{acc:.1f}%", ha="center", va="bottom", color="white",
                 fontsize=11, fontfamily="monospace", fontweight="bold")
    ax3.set_ylim(0, 110)
    ax3.tick_params(axis='x', colors='white')

    st.markdown('<div class="plot-container">', unsafe_allow_html=True)
    st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Convergence table ────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Convergence Summary</div>', unsafe_allow_html=True)
cols = st.columns(len(results))
for i, r in enumerate(results):
    losses = r["losses"]
    best_epoch = int(np.argmin(losses))
    reduction  = (losses[0] - losses[-1]) / (losses[0] + 1e-10) * 100
    extra_row  = f"<tr><td>Accuracy</td><td>{r['accuracy']*100:.2f}%</td></tr>" if "accuracy" in r else ""
    with cols[i]:
        st.markdown(f"""
        <div class="metric-card">
            <span class="opt-badge badge-{'sgd' if r['name']=='SGD' else 'adam' if r['name']=='Adam' else 'rms'}">{r["name"]}</span>
            <table style="width:100%;margin-top:10px;font-family:JetBrains Mono;font-size:0.8rem;color:#8aa8c8;border-collapse:collapse;">
                <tr><td>Initial Loss</td><td style="color:#c8d8f0;text-align:right">{losses[0]:.5f}</td></tr>
                <tr><td>Final Loss</td><td style="color:#c8d8f0;text-align:right">{losses[-1]:.5f}</td></tr>
                <tr><td>Best Epoch</td><td style="color:#c8d8f0;text-align:right">{best_epoch}</td></tr>
                <tr><td>Reduction</td><td style="color:#4ade80;text-align:right">{reduction:.1f}%</td></tr>
                {extra_row}
            </table>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
