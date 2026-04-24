"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Implements a feed-forward network with learnable gate parameters
that drive weights to zero via L1 sparsity regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import json
import os

# ─────────────────────────────────────────────
# Part 1: Prunable Linear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A fully-connected layer augmented with learnable gate_scores.

    For each weight w_ij, a gate g_ij = sigmoid(s_ij) multiplies the weight:
        pruned_weight = w * sigmoid(gate_scores)

    The sigmoid keeps gates in (0, 1). L1 regularisation on the gates
    drives them toward 0 (pruned), while the task loss keeps important
    weights non-zero.

    Gradients flow through both `weight` and `gate_scores` automatically
    because all operations are differentiable PyTorch ops.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias — initialised the same way as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores — initialised to +2 so sigmoid(2) ≈ 0.88,
        # giving every gate a high starting value that L1 must overcome.
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features) * 2.0)

        # Kaiming uniform for weights (same default as nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in = in_features
        bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gates are in (0, 1) — sigmoid is differentiable everywhere
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise gating: zero gate → weight contributes nothing
        pruned_weights = self.weight * gates

        # Standard affine transform using pruned weights
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached for analysis)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below `threshold` (i.e. effectively pruned)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# Network definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32×32×3 → 10 classes).
    All linear layers are PrunableLinear; activations are ReLU.
    """

    def __init__(self):
        super().__init__()
        # Flatten 3×32×32 = 3072 input features
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512,  256)
        self.fc4 = PrunableLinear(256,  10)

        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)
        self.drop = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.drop(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

    def prunable_layers(self):
        """Yield all PrunableLinear layers."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values across every PrunableLinear layer.

        Why L1?  The L1 penalty adds a constant gradient (-λ or +λ) pointing
        toward zero for every gate, irrespective of its current magnitude.
        Unlike L2, which only weakly pushes small values, L1 can drive them
        all the way to (effectively) zero, producing true sparsity.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            total = total + gates.abs().sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Network-wide fraction of pruned weights."""
        total = pruned = 0
        for layer in self.prunable_layers():
            gates = layer.get_gates()
            pruned += (gates < threshold).sum().item()
            total  += gates.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Collect every gate value into a flat numpy array."""
        parts = [layer.get_gates().cpu().numpy().ravel()
                 for layer in self.prunable_layers()]
        return np.concatenate(parts)


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 256, data_dir: str = "./data"):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    train_ds = datasets.CIFAR10(data_dir, train=True,  download=True, transform=transform_train)
    test_ds  = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform_test)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# Training & evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, lam: float, device):
    model.train()
    total_loss = cls_loss_sum = sparse_loss_sum = 0.0
    correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(images)

        # Classification loss (Cross-Entropy)
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation (L1 on gates)
        sparse_loss = model.sparsity_loss()

        # Combined loss
        loss = cls_loss + lam * sparse_loss
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss     += loss.item()
        cls_loss_sum   += cls_loss.item()
        sparse_loss_sum += sparse_loss.item()
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)

    n = len(loader)
    return {
        "loss":         total_loss / n,
        "cls_loss":     cls_loss_sum / n,
        "sparse_loss":  sparse_loss_sum / n,
        "accuracy":     correct / total,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def train_model(lam: float, epochs: int, device, data_dir: str):
    """Train a fresh model with sparsity coefficient λ = lam."""
    print(f"\n{'='*60}")
    print(f"  Training with λ = {lam}")
    print(f"{'='*60}")

    train_loader, test_loader = get_cifar10_loaders(data_dir=data_dir)
    model = SelfPruningNet().to(device)

    optimizer = optim.Adam([
        {"params": [p for n, p in model.named_parameters() if "gate_scores" not in n], "lr": 3e-3},
        {"params": [p for n, p in model.named_parameters() if "gate_scores" in n],     "lr": 1e-1},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer, lam, device)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            val_acc  = evaluate(model, test_loader, device)
            sparsity = model.overall_sparsity()
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss {stats['loss']:.4f} | "
                f"Train Acc {stats['accuracy']*100:.1f}% | "
                f"Val Acc {val_acc*100:.1f}% | "
                f"Sparsity {sparsity*100:.1f}%"
            )
            history.append({
                "epoch":    epoch,
                "val_acc":  val_acc,
                "sparsity": sparsity,
                **stats,
            })

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.overall_sparsity()
    print(f"\n  ✓ Final Test Accuracy : {final_acc*100:.2f}%")
    print(f"  ✓ Final Sparsity      : {final_sparsity*100:.2f}%")

    return model, final_acc, final_sparsity, history


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(models_dict: dict, save_path: str):
    """
    Plot gate-value distributions for each λ.
    A successful result shows a large spike near 0 (pruned weights)
    and a secondary cluster away from 0 (retained weights).
    """
    n = len(models_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), facecolor="#0d1117")

    colors = ["#58a6ff", "#3fb950", "#f78166"]  # blue, green, red

    for ax, (lam, model), color in zip(axes, models_dict.items(), colors):
        gates = model.all_gate_values()

        ax.set_facecolor("#161b22")
        ax.hist(gates, bins=100, color=color, alpha=0.85, edgecolor="none",
                range=(0, 1))
        ax.set_title(f"λ = {lam}", color="white", fontsize=14, fontweight="bold")
        ax.set_xlabel("Gate Value", color="#8b949e", fontsize=11)
        ax.set_ylabel("Count", color="#8b949e", fontsize=11)
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        # Annotate fraction near 0
        near_zero = (gates < 0.01).sum() / len(gates)
        ax.annotate(
            f"{near_zero*100:.1f}% pruned\n(gate < 0.01)",
            xy=(0.05, 0.80), xycoords="axes fraction",
            color="white", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#30363d", alpha=0.8),
        )

    fig.suptitle("Gate Value Distributions — Self-Pruning Network",
                 color="white", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor="#0d1117", edgecolor="none")
    plt.close()
    print(f"\n  Plot saved → {save_path}")


def plot_tradeoff(results: dict, save_path: str):
    """Accuracy vs Sparsity trade-off for different λ values."""
    lambdas   = list(results.keys())
    accs      = [results[l]["accuracy"] * 100 for l in lambdas]
    sparsities = [results[l]["sparsity"] * 100 for l in lambdas]

    fig, ax1 = plt.subplots(figsize=(8, 5), facecolor="#0d1117")
    ax1.set_facecolor("#161b22")

    color_acc = "#58a6ff"
    color_sp  = "#3fb950"

    ax1.plot(lambdas, accs, "o-", color=color_acc, linewidth=2.5,
             markersize=9, label="Test Accuracy (%)")
    ax1.set_xlabel("λ (Sparsity Coefficient)", color="#8b949e", fontsize=12)
    ax1.set_ylabel("Test Accuracy (%)", color=color_acc, fontsize=12)
    ax1.tick_params(axis="y", labelcolor=color_acc, colors="#8b949e")
    ax1.tick_params(axis="x", colors="#8b949e")

    ax2 = ax1.twinx()
    ax2.set_facecolor("#161b22")
    ax2.plot(lambdas, sparsities, "s--", color=color_sp, linewidth=2.5,
             markersize=9, label="Sparsity (%)")
    ax2.set_ylabel("Sparsity (%)", color=color_sp, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=color_sp, colors="#8b949e")

    for spine in ax1.spines.values():
        spine.set_edgecolor("#30363d")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               facecolor="#30363d", labelcolor="white", fontsize=10)

    ax1.set_title("λ Trade-off: Accuracy vs Sparsity",
                  color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor="#0d1117", edgecolor="none")
    plt.close()
    print(f"  Plot saved → {save_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs   = 40           # increase to 50–80 for best accuracy
    data_dir = "./data"
    lambdas  = [1e-3, 1e-2, 5e-2]   # low, medium, high sparsity pressure

    print(f"\nDevice : {device}")
    print(f"Epochs : {epochs}")
    print(f"λ values to sweep: {lambdas}\n")

    os.makedirs("outputs", exist_ok=True)

    results     = {}
    trained_models = {}

    for lam in lambdas:
        model, acc, sparsity, history = train_model(lam, epochs, device, data_dir)
        results[lam] = {"accuracy": acc, "sparsity": sparsity, "history": history}
        trained_models[lam] = model

        # Save checkpoint
        torch.save(model.state_dict(), f"outputs/model_lambda_{lam}.pt")

    # ── Summary Table ──────────────────────────────
    print("\n" + "="*60)
    print(f"{'λ':>12}  {'Test Accuracy':>14}  {'Sparsity (%)':>13}")
    print("="*60)
    for lam in lambdas:
        acc = results[lam]["accuracy"] * 100
        sp  = results[lam]["sparsity"] * 100
        print(f"{lam:>12.1e}  {acc:>13.2f}%  {sp:>12.2f}%")
    print("="*60)

    # Save numeric results
    serialisable = {str(k): {"accuracy": v["accuracy"], "sparsity": v["sparsity"]}
                    for k, v in results.items()}
    with open("outputs/results.json", "w") as f:
        json.dump(serialisable, f, indent=2)
    print("\n  Results saved → outputs/results.json")

    # ── Plots ──────────────────────────────────────
    plot_gate_distribution(trained_models, "outputs/gate_distributions.png")
    plot_tradeoff(results, "outputs/tradeoff.png")

    print("\n  All done! Check the outputs/ directory.\n")


if __name__ == "__main__":
    main()
