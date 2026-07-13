# nonlinear_puf.py
# Three nonlinear photonic PUF architectures as per Professor Lao's direction
# Benchmarked against MLP, LSTM, and Transformer attack models
# Compared directly against linear baseline

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from puf_network import mzi_transfer

# ─────────────────────────────────────────────
# FIXED PARAMETERS
# ─────────────────────────────────────────────
SIGMA        = 0.30   # calibrated SOI fabrication variation
N_STAGES     = 8
N_CHIPS      = 20
N_CHALLENGES = 500
N_ATTACK     = 3000

# ─────────────────────────────────────────────
# ARCHITECTURE 1: LINEAR BASELINE
# Standard MZI chain — no nonlinearity
# ─────────────────────────────────────────────
def linear_response(offsets, challenge):
    field = np.array([1, 0], dtype=complex)
    for offset, c in zip(offsets, challenge):
        field = mzi_transfer(c + offset) @ field
    return float(abs(field[1])**2)

# ─────────────────────────────────────────────
# ARCHITECTURE 2: KERR EFFECT
# Intensity-dependent phase shift after each MZI stage
# Physical basis: silicon third-order optical nonlinearity
# Δφ_kerr = γ × |E|² × L
# γ ≈ 100 /W/m for silicon waveguide
# L = 1mm waveguide segment
# Creates self-referential mapping — output intensity
# feeds back into phase, breaking smooth ML-learnable structure
# ─────────────────────────────────────────────
KERR_GAMMA = 100.0    # nonlinear coefficient (/W/m)
KERR_L     = 1e-3     # waveguide segment length (m)
KERR_SCALE = 0.5      # input power scaling (W) — keeps Δφ in 0-1 rad range

def kerr_response(offsets, challenge):
    field = np.array([1, 0], dtype=complex)
    for offset, c in zip(offsets, challenge):
        # Standard MZI transfer
        field = mzi_transfer(c + offset) @ field
        # Intensity-dependent phase shift (Kerr effect)
        intensity    = abs(field[0])**2 * KERR_SCALE
        kerr_phase   = KERR_GAMMA * intensity * KERR_L
        # Apply nonlinear phase to both field components
        field[0]    *= np.exp(1j * kerr_phase)
        field[1]    *= np.exp(1j * kerr_phase * abs(field[1])**2)
    return float(abs(field[1])**2)

# ─────────────────────────────────────────────
# ARCHITECTURE 3: RING RESONATOR BISTABILITY
# Nonlinear Lorentzian response near resonance
# Physical basis: thermo-optic bistability in SOI ring resonators
# Near resonance, small input changes → large output jumps
# Self-consistent equation: T = f(T) creates multiple stable states
# Much harder for ML to learn than smooth cosine transfer function
# ─────────────────────────────────────────────
RING_Q         = 10000    # quality factor (typical SOI ring)
RING_NL_COEFF  = 50.0     # nonlinear feedback strength

def ring_transfer(detuning, input_power, nl_coeff=RING_NL_COEFF, Q=RING_Q):
    """
    Self-consistent nonlinear ring resonator transfer function.
    Solves T = 1/(1 + (2(δ + nl_coeff×T×P)/κ)²) iteratively.
    """
    kappa = 1.0 / Q
    T = 0.5  # initial guess
    for _ in range(50):  # iterate to self-consistency
        effective_detuning = detuning + nl_coeff * T * input_power
        T_new = 1.0 / (1.0 + (2 * effective_detuning / kappa)**2)
        if abs(T_new - T) < 1e-8:
            break
        T = T_new
    return float(np.clip(T, 0, 1))

def ring_bistable_response(offsets, challenge):
    """
    Chain of nonlinear ring resonators.
    Each ring's detuning set by challenge + fabrication offset.
    Output of one ring feeds as input power to next.
    """
    power = 1.0  # normalized input power
    for offset, c in zip(offsets, challenge):
        detuning = c + offset
        power    = ring_transfer(detuning, power)
    return float(power)

# ─────────────────────────────────────────────
# ARCHITECTURE 4: OPTO-ELECTRONIC FEEDBACK
# Output intensity fed back to modulate next stage phase
# Physical basis: photodetector + electro-optic modulator loop
# Creates chaotic dynamics similar to Ikeda map
# Nonlinear feedback: φ_fb = α × tanh(β × P_out)
# ─────────────────────────────────────────────
FEEDBACK_ALPHA = np.pi    # feedback gain (rad)
FEEDBACK_BETA  = 5.0      # nonlinear gain

def feedback_response(offsets, challenge):
    """
    MZI chain with opto-electronic feedback.
    After each stage, output power modulates next stage's phase
    through a nonlinear tanh function — creating chaotic dynamics.
    """
    field    = np.array([1, 0], dtype=complex)
    fb_phase = 0.0  # initial feedback phase

    for offset, c in zip(offsets, challenge):
        # Apply challenge + fabrication offset + feedback phase
        total_phase = c + offset + fb_phase
        field       = mzi_transfer(total_phase) @ field
        # Compute nonlinear feedback for next stage
        output_power = abs(field[1])**2
        fb_phase     = FEEDBACK_ALPHA * np.tanh(
            FEEDBACK_BETA * output_power
        )

    return float(abs(field[1])**2)

# ─────────────────────────────────────────────
# PYTORCH ATTACK MODELS
# ─────────────────────────────────────────────
class LSTMAttack(nn.Module):
    def __init__(self, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers,
                            batch_first=True, dropout=0.1)
        self.fc   = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(1)

class TransformerAttack(nn.Module):
    def __init__(self, d_model=32, nhead=4, layers=2):
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model, nhead, 128, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.fc(self.transformer(self.embed(x)).mean(1)).squeeze(1)

def train_torch(model, X, y, epochs=150, lr=0.001):
    opt    = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader  = DataLoader(
        TensorDataset(torch.FloatTensor(X).unsqueeze(-1),
                      torch.FloatTensor(y)),
        batch_size=32, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

def eval_torch(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = model(
            torch.FloatTensor(X).unsqueeze(-1)).numpy()
    return float(np.sqrt(np.mean((y - preds)**2)))

# ─────────────────────────────────────────────
# FHD METRICS
# ─────────────────────────────────────────────
def binarize(r):
    return (r > 0.5).astype(int)

def fhd(a, b):
    return float(np.mean(a != b))

def compute_fhd(get_resp, chips, challenges):
    bin_resps = []
    for chip in chips:
        resp = np.array([get_resp(chip, c) for c in challenges])
        bin_resps.append(binarize(resp))
    inter_fhds = [fhd(bin_resps[i], bin_resps[j])
                  for i in range(len(chips))
                  for j in range(i+1, len(chips))]
    inter = float(np.mean(inter_fhds))
    clean = np.array([get_resp(chips[0], c) for c in challenges])
    noisy = clean + np.random.normal(0, 0.01, clean.shape)
    intra = fhd(binarize(clean), binarize(noisy))
    return inter, intra

# ─────────────────────────────────────────────
# FULL BENCHMARK FUNCTION
# ─────────────────────────────────────────────
def benchmark(label, get_resp):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")

    # Generate chips
    chips = [
        np.random.default_rng(i).normal(0, SIGMA, N_STAGES)
        for i in range(N_CHIPS)
    ]
    challenges = np.random.uniform(
        0, 2*np.pi, size=(N_CHALLENGES, N_STAGES))

    # FHD
    inter, intra = compute_fhd(get_resp, chips, challenges)
    functional   = "YES" if inter >= 0.3 else "NO"
    print(f"  Inter FHD: {inter:.4f}  "
          f"Intra FHD: {intra:.4f}  "
          f"Functional: {functional}")

    # CRP dataset
    X = np.random.uniform(0, 2*np.pi, size=(N_ATTACK, N_STAGES))
    y = np.array([get_resp(chips[0], c) for c in X])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42)
    baseline = float(np.std(y_te))
    print(f"  Baseline RMSE: {baseline:.4f}")

    # MLP
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 64), max_iter=500, random_state=42)
    mlp.fit(X_tr, y_tr)
    mlp_rmse = float(np.sqrt(np.mean(
        (y_te - mlp.predict(X_te))**2)))
    mlp_red  = (baseline - mlp_rmse) / baseline * 100
    print(f"  MLP:         RMSE={mlp_rmse:.4f}  "
          f"attack reduction={mlp_red:.1f}%")

    # LSTM
    lstm = LSTMAttack()
    train_torch(lstm, X_tr, y_tr)
    lstm_rmse = eval_torch(lstm, X_te, y_te)
    lstm_red  = (baseline - lstm_rmse) / baseline * 100
    print(f"  LSTM:        RMSE={lstm_rmse:.4f}  "
          f"attack reduction={lstm_red:.1f}%")

    # Transformer
    tfm = TransformerAttack()
    train_torch(tfm, X_tr, y_tr)
    tfm_rmse = eval_torch(tfm, X_te, y_te)
    tfm_red  = (baseline - tfm_rmse) / baseline * 100
    print(f"  Transformer: RMSE={tfm_rmse:.4f}  "
          f"attack reduction={tfm_red:.1f}%")

    return inter, intra, mlp_red, lstm_red, tfm_red, functional

# ─────────────────────────────────────────────
# RUN ALL ARCHITECTURES
# ─────────────────────────────────────────────
print("NONLINEAR PUF ARCHITECTURE BENCHMARK")
print(f"σ={SIGMA} rad | N={N_STAGES} stages | "
      f"{N_CHIPS} chips | {N_ATTACK} attack CRPs")

results = {}

results["Linear (baseline)"] = benchmark(
    "Linear MZI chain (baseline)", linear_response)

results["Kerr effect"] = benchmark(
    "Kerr-effect nonlinearity", kerr_response)

results["Ring bistable"] = benchmark(
    "Ring resonator bistability", ring_bistable_response)

results["OE feedback"] = benchmark(
    "Opto-electronic feedback", feedback_response)

# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n" + "="*80)
print("SUMMARY — attack reduction % "
      "(negative = attack fails = MORE secure)")
print("="*80)
print(f"{'Architecture':<22} {'Inter FHD':<11} {'OK?':<8} "
      f"{'MLP %':<10} {'LSTM %':<10} {'Transformer %'}")
print("-"*80)
for label, (inter, intra, mlp, lstm, tfm, func) in results.items():
    print(f"{label:<22} {inter:<11.4f} {func:<8} "
          f"{mlp:<10.1f} {lstm:<10.1f} {tfm:.1f}")

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
labels     = list(results.keys())
inter_fhds = [results[l][0] for l in labels]
mlp_reds   = [results[l][2] for l in labels]
lstm_reds  = [results[l][3] for l in labels]
tfm_reds   = [results[l][4] for l in labels]

x   = np.arange(len(labels))
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    f"Nonlinear Photonic PUF Architectures (σ={SIGMA} rad)\n"
    "Negative attack reduction = attack fails = more secure",
    fontsize=12, fontweight='bold')

# Left: uniqueness
axes[0].bar(x, inter_fhds, 0.5, color="#378ADD", alpha=0.85)
axes[0].axhline(0.5, color='green', linestyle='--',
                alpha=0.7, label='Ideal (0.5)')
axes[0].axhline(0.3, color='red', linestyle='--',
                alpha=0.7, label='Min viable (0.3)')
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=15, ha='right')
axes[0].set_ylabel("Inter-chip FHD")
axes[0].set_title("PUF Uniqueness")
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3, axis='y')

# Right: attack resistance
w = 0.25
axes[1].bar(x - w, mlp_reds,  w, color="#378ADD",
            alpha=0.85, label="MLP")
axes[1].bar(x,     lstm_reds, w, color="#1D9E75",
            alpha=0.85, label="LSTM")
axes[1].bar(x + w, tfm_reds,  w, color="#E07B39",
            alpha=0.85, label="Transformer")
axes[1].axhline(0, color='red', linestyle='--', alpha=0.6)
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, rotation=15, ha='right')
axes[1].set_ylabel("Attack reduction vs baseline (%)")
axes[1].set_title("ML Attack Resistance\n(all three attackers)")
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig("nonlinear_benchmark.png", dpi=150)
plt.show()
