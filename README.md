# ∇ Gradient Descent Visualizer

A professional, interactive tool for exploring gradient descent optimization algorithms from scratch — built with pure NumPy and Streamlit.

---

## Features

### Optimizers (Pure NumPy)
| Optimizer | Key Parameters |
|-----------|---------------|
| **SGD**      | Learning rate |
| **Adam**     | lr, β₁=0.9, β₂=0.999, ε=1e-8 |
| **RMSProp**  | lr, decay=0.9, ε=1e-8 |

All support **mini-batch mode** with configurable batch size.

### Tasks
- **Linear Regression** — MSE loss, with loss landscape contour + weight trajectory
- **Logistic Regression** — BCE loss, decision boundaries, accuracy comparison

### Visualizations
- 📉 **Loss curves** (linear + log scale)
- 🗺️ **Loss landscape contour** with optimizer path overlay
- 📍 **Weight trajectory** over epochs
- 🔵 **Decision boundaries** (logistic)
- 📊 **Accuracy bars** + convergence summary table

---

## Quick Start

```bash
# 1. Install dependencies
pip install streamlit numpy matplotlib scikit-learn

# 2. Run the app
python -m streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## Project Structure

```text
gradient_descent_visualizer/
├── app.py          # Streamlit UI + visualizations
├── optimizers.py   # SGD, Adam, RMSProp from scratch + data generators
├── README.md
└── Test.png
```

---

## How It Works

### Gradient Descent Core

For **linear regression** (MSE):

```math
∂L/∂w = (2/n) Σ (ŷᵢ - yᵢ) xᵢ
∂L/∂b = (2/n) Σ (ŷᵢ - yᵢ)
```

For **logistic regression** (BCE):

```math
∂L/∂w = (1/n) Xᵀ (σ(Xw+b) - y)
∂L/∂b = (1/n) Σ (σ(Xw+b) - y)
```

### Adam Update Rule

```math
m = β₁m + (1-β₁)g
v = β₂v + (1-β₂)g²
m̂ = m / (1-β₁ᵗ)
v̂ = v / (1-β₂ᵗ)
θ = θ - lr · m̂ / (√v̂ + ε)
```

---

## Configuration Options

| Parameter | Range | Description |
|-----------|-------|-------------|
| Learning Rate | 0.0001–0.5 | Step size per update |
| Epochs | 50–1000 | Training iterations |
| Batch Size | 8–128 | Mini-batch size (if enabled) |
| Samples | 50–500 | Dataset size |
| Noise | 0.0–2.0 | Data noise level |
| Seed | any int | Reproducibility |

---

## Dependencies

```text
streamlit>=1.28
numpy>=1.24
matplotlib>=3.7
scikit-learn>=1.3
```

---

## 📸 Application Preview

<p align="center">
  <img src="Test.png" width="1000"/>
</p>

# 👨‍💻 Author

Developed by Youssef Alaa.