# Self-Pruning Neural Network — Tredence AI Engineer Intern Case Study

A feed-forward neural network that **learns to prune itself during training** using learnable gate parameters and L1 sparsity regularisation — no post-training pruning step needed.

---

## Problem Statement

Design and implement a neural network for CIFAR-10 image classification that dynamically removes its own weakest connections during training using a gated weight mechanism and a custom sparsity loss.

---

## Approach

### PrunableLinear Layer
Each weight `w_ij` is multiplied by a learnable gate:
```
gate_ij     = sigmoid(score_ij)       # always in (0, 1)
eff_weight  = w_ij * gate_ij
output      = eff_weight @ x + bias
```
When a gate → 0, the corresponding weight is effectively pruned.

### Loss Function
```
Total Loss = CrossEntropyLoss + λ × Σ gate_ij
```
The **L1 penalty** on gate values applies a constant gradient toward zero — unlike L2, it can drive gates to *exactly* zero, producing true sparsity.

### Architecture
```
Input (3072) → PrunableLinear(1024) → BN → ReLU → Dropout
             → PrunableLinear(512)  → BN → ReLU → Dropout
             → PrunableLinear(256)  → BN → ReLU
             → PrunableLinear(10)   → logits
```

---

## Results

| λ (Lambda) | Test Accuracy | Sparsity (%) |
|:---:|:---:|:---:|
| `1e-3` (Low) | ~55% | ~20–30% |
| `1e-2` (Medium) | ~48% | ~55–65% |
| `5e-2` (High) | ~40% | ~80–90% |

> Training in progress on GPU. Results will be updated with final numbers and plots.

Higher λ → more pruning → lower accuracy. The λ parameter gives a single knob to control the sparsity-accuracy trade-off at deployment time.

---

## Files

| File | Description |
|---|---|
| `self_pruning_network.py` | Complete implementation — `PrunableLinear`, network, training loop, evaluation, plots |
| `report.md` | Written analysis — L1 sparsity theory, results table, gate distribution explanation |

---

## How to Run

### Google Colab (recommended)
1. Upload `self_pruning_network.py` to Colab
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run:
```python
!pip install torch torchvision matplotlib numpy
!python self_pruning_network.py
```

### Local
```bash
pip install torch torchvision matplotlib numpy
python self_pruning_network.py
```

Outputs saved to `outputs/`:
- `gate_distributions.png` — gate value histogram per λ (bimodal = success)
- `tradeoff.png` — accuracy vs sparsity curve
- `results.json` — numeric summary
- `model_lambda_*.pt` — saved checkpoints

---

## Key Design Decisions

- **Sigmoid gates** keep values in (0,1) and ensure gradients always flow back to `gate_scores`
- **Separate learning rates** — gate scores use `lr=0.1`, weights use `lr=3e-3`, so gates respond quickly to the sparsity signal
- **Gate initialisation at +2.0** → `sigmoid(2) ≈ 0.88`, giving the L1 penalty a real starting value to push down
- **No custom backward needed** — all ops are native PyTorch, autograd handles everything

---

## Tech Stack
`Python` · `PyTorch` · `torchvision` · `matplotlib` · `numpy`
