"""
GENESIS Experiment: Memorization Capacity Scaling Laws

Tests whether neural network memorization capacity follows an area law
(proportional to boundary parameters) or a volume law (proportional to
total parameters).

Method (Zhang et al., 2017):
  - Train networks on random label assignments
  - Binary search for maximum N that achieves 100% training accuracy
  - Compare capacity scaling against total params vs boundary params

Experiments:
  1. Depth scaling at constant width (the decisive test)
  2. Width scaling at constant depth
  3. Power law fitting: C ~ V^alpha vs C ~ A^beta
  4. BIC model comparison

Usage:
    python genesis_memorization.py                    # Run all experiments
    python genesis_memorization.py --exp depth        # Depth scaling only
    python genesis_memorization.py --exp width        # Width scaling only
    python genesis_memorization.py --exp scaling      # Power law analysis
    python genesis_memorization.py --device cuda      # Use GPU
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ─── MLP Construction ────────────────────────────────────────────────

def make_mlp(input_dim, hidden_dim, depth, output_dim):
    """Build an MLP with given depth and width.

    Args:
        input_dim: input feature dimension
        hidden_dim: width of all hidden layers
        depth: number of hidden layers (minimum 1)
        output_dim: number of output classes

    Returns:
        nn.Sequential model
    """
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    for _ in range(depth - 1):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def count_params(model):
    """Total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def boundary_params(input_dim, hidden_dim, output_dim):
    """Boundary parameters: input interface + output interface.

    Area = (input_dim * hidden_dim + hidden_dim)   [first layer weights + bias]
         + (hidden_dim * output_dim + output_dim)   [last layer weights + bias]
    """
    return (input_dim * hidden_dim + hidden_dim) + (hidden_dim * output_dim + output_dim)


# ─── Memorization Test ───────────────────────────────────────────────

def can_memorize(model, n_samples, input_dim, output_dim, device,
                 max_epochs=2000, lr=0.01, threshold=0.999):
    """Test whether a model can memorize n_samples random label assignments.

    Args:
        model: nn.Module to test
        n_samples: number of samples to memorize
        input_dim: feature dimension
        output_dim: number of classes
        device: torch device
        max_epochs: maximum training epochs
        lr: learning rate
        threshold: accuracy threshold to consider memorized

    Returns:
        (success: bool, final_accuracy: float, epochs_used: int)
    """
    model = model.to(device)
    model.train()

    # Generate random data with random labels
    X = torch.randn(n_samples, input_dim, device=device)
    y = torch.randint(0, output_dim, (n_samples,), device=device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(max_epochs):
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        # Check accuracy every 50 epochs
        if (epoch + 1) % 50 == 0 or epoch == max_epochs - 1:
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                acc = (preds == y).float().mean().item()
                if acc >= threshold:
                    return True, acc, epoch + 1

    # Final check
    with torch.no_grad():
        logits = model(X)
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean().item()

    return acc >= threshold, acc, max_epochs


def find_capacity(input_dim, hidden_dim, depth, output_dim, device,
                  low=10, high=5000, max_epochs=2000, lr=0.01, verbose=True):
    """Binary search for memorization capacity.

    Returns the maximum N that the architecture can memorize.
    """
    best_n = low

    while low <= high:
        mid = (low + high) // 2

        # Fresh model each time
        model = make_mlp(input_dim, hidden_dim, depth, output_dim)
        success, acc, epochs = can_memorize(
            model, mid, input_dim, output_dim, device,
            max_epochs=max_epochs, lr=lr
        )

        if verbose:
            status = "OK" if success else "FAIL"
            print(f"    N={mid:5d}  acc={acc:.3f}  epochs={epochs:4d}  [{status}]")

        if success:
            best_n = mid
            low = mid + 1
        else:
            high = mid - 1

    return best_n


# ─── Experiment 1: Depth Scaling at Constant Width ───────────────────

def exp_depth_scaling(device, output_dir):
    """The decisive test: fix width, increase depth.
    If capacity saturates, area law is supported.
    If capacity grows linearly, volume law is supported.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Depth Scaling at Constant Width")
    print("=" * 60)

    input_dim = 32
    output_dim = 10
    widths = [64, 128, 256]
    depths = [1, 2, 4, 6, 8, 10, 14, 18]

    results = []

    for width in widths:
        print(f"\n--- Width = {width} ---")
        area = boundary_params(input_dim, width, output_dim)
        print(f"  Boundary params (constant): {area}")

        for depth in depths:
            model = make_mlp(input_dim, width, depth, output_dim)
            volume = count_params(model)
            print(f"\n  Depth={depth:2d}  Total params={volume:,}")

            capacity = find_capacity(
                input_dim, width, depth, output_dim, device,
                low=10, high=3000, max_epochs=2000
            )

            results.append({
                "width": width,
                "depth": depth,
                "total_params": volume,
                "boundary_params": area,
                "capacity": capacity,
            })
            print(f"  >> Capacity: {capacity}")

    # Save results
    path = os.path.join(output_dir, "depth_scaling.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {path}")

    # Print summary table
    print(f"\n{'Width':>6} {'Depth':>6} {'Params':>10} {'Boundary':>10} {'Capacity':>10}")
    print("-" * 50)
    for r in results:
        print(f"{r['width']:6d} {r['depth']:6d} {r['total_params']:10,} {r['boundary_params']:10,} {r['capacity']:10d}")

    return results


# ─── Experiment 2: Width Scaling at Constant Depth ───────────────────

def exp_width_scaling(device, output_dir):
    """Fix depth, increase width. If capacity grows with width,
    boundary parameters matter.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Width Scaling at Constant Depth")
    print("=" * 60)

    input_dim = 32
    output_dim = 10
    depth = 4
    widths = [16, 32, 64, 96, 128, 192, 256, 384, 512]

    results = []

    for width in widths:
        model = make_mlp(input_dim, width, depth, output_dim)
        volume = count_params(model)
        area = boundary_params(input_dim, width, output_dim)
        print(f"\n  Width={width:3d}  Params={volume:,}  Boundary={area:,}")

        capacity = find_capacity(
            input_dim, width, depth, output_dim, device,
            low=10, high=5000, max_epochs=2000
        )

        results.append({
            "width": width,
            "depth": depth,
            "total_params": volume,
            "boundary_params": area,
            "capacity": capacity,
        })
        print(f"  >> Capacity: {capacity}")

    path = os.path.join(output_dir, "width_scaling.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {path}")

    print(f"\n{'Width':>6} {'Params':>10} {'Boundary':>10} {'Capacity':>10}")
    print("-" * 42)
    for r in results:
        print(f"{r['width']:6d} {r['total_params']:10,} {r['boundary_params']:10,} {r['capacity']:10d}")

    return results


# ─── Experiment 3: Power Law Fitting ─────────────────────────────────

def exp_scaling_analysis(output_dir):
    """Load results from experiments 1 and 2, fit power laws,
    compare area vs volume models using BIC.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Scaling Analysis (Area Law vs Volume Law)")
    print("=" * 60)

    from scipy import stats
    from scipy.optimize import curve_fit

    # Load all results
    all_results = []
    for fname in ["depth_scaling.json", "width_scaling.json"]:
        path = os.path.join(output_dir, fname)
        if os.path.exists(path):
            with open(path) as f:
                all_results.extend(json.load(f))

    if not all_results:
        print("No results found. Run depth and width experiments first.")
        return

    # Extract arrays
    capacities = np.array([r["capacity"] for r in all_results], dtype=float)
    volumes = np.array([r["total_params"] for r in all_results], dtype=float)
    areas = np.array([r["boundary_params"] for r in all_results], dtype=float)

    # Filter out zero capacities
    mask = capacities > 0
    capacities = capacities[mask]
    volumes = volumes[mask]
    areas = areas[mask]

    n = len(capacities)
    print(f"\n  Data points: {n}")

    # Log-log linear regression: log(C) = alpha * log(V) + c1
    log_c = np.log(capacities)
    log_v = np.log(volumes)
    log_a = np.log(areas)

    # Volume law fit
    slope_v, intercept_v, r_v, p_v, se_v = stats.linregress(log_v, log_c)
    resid_v = log_c - (slope_v * log_v + intercept_v)
    ss_v = np.sum(resid_v ** 2)
    bic_v = n * np.log(ss_v / n) + 2 * np.log(n)  # 2 params: slope + intercept

    # Area law fit
    slope_a, intercept_a, r_a, p_a, se_a = stats.linregress(log_a, log_c)
    resid_a = log_c - (slope_a * log_a + intercept_a)
    ss_a = np.sum(resid_a ** 2)
    bic_a = n * np.log(ss_a / n) + 2 * np.log(n)

    print(f"\n  Volume law:  C ~ V^{slope_v:.3f}   R^2={r_v**2:.4f}   BIC={bic_v:.2f}")
    print(f"  Area law:    C ~ A^{slope_a:.3f}   R^2={r_a**2:.4f}   BIC={bic_a:.2f}")
    print(f"\n  BIC difference (volume - area): {bic_v - bic_a:.2f}")

    if bic_a < bic_v:
        print("  >> Area law is preferred (lower BIC)")
    elif bic_v < bic_a:
        print("  >> Volume law is preferred (lower BIC)")
    else:
        print("  >> Models are indistinguishable")

    # Depth saturation test: for each width, does capacity plateau?
    print("\n  Depth saturation test:")
    depth_data_path = os.path.join(output_dir, "depth_scaling.json")
    if os.path.exists(depth_data_path):
        with open(depth_data_path) as f:
            depth_results = json.load(f)

        widths_seen = sorted(set(r["width"] for r in depth_results))
        for w in widths_seen:
            subset = [r for r in depth_results if r["width"] == w]
            subset.sort(key=lambda r: r["depth"])
            caps = [r["capacity"] for r in subset]
            deps = [r["depth"] for r in subset]

            if len(caps) >= 3:
                # Check if later depths show diminishing returns
                early_gain = caps[len(caps)//2] - caps[0]
                late_gain = caps[-1] - caps[len(caps)//2]
                ratio = late_gain / max(early_gain, 1)
                saturated = "SATURATES" if ratio < 0.3 else "GROWS"
                print(f"    Width={w:3d}: depths {deps[0]}-{deps[-1]}, "
                      f"capacity {caps[0]}-{caps[-1]}, "
                      f"early_gain={early_gain}, late_gain={late_gain}, "
                      f"[{saturated}]")

    # Save analysis
    analysis = {
        "n_points": n,
        "volume_law": {
            "exponent": float(slope_v),
            "r_squared": float(r_v ** 2),
            "bic": float(bic_v),
        },
        "area_law": {
            "exponent": float(slope_a),
            "r_squared": float(r_a ** 2),
            "bic": float(bic_a),
        },
        "bic_difference_volume_minus_area": float(bic_v - bic_a),
        "preferred": "area" if bic_a < bic_v else "volume",
    }

    path = os.path.join(output_dir, "scaling_analysis.json")
    with open(path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to {path}")

    return analysis


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GENESIS: Memorization Capacity Scaling Laws")
    parser.add_argument("--exp", choices=["depth", "width", "scaling", "all"], default="all",
                        help="Which experiment to run (default: all)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (default: cuda if available)")
    parser.add_argument("--output-dir", default="results",
                        help="Output directory (default: results)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"GENESIS: Memorization Capacity Scaling Laws")
    print(f"  Device: {device}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {args.output_dir}/")

    t0 = time.time()

    if args.exp in ("depth", "all"):
        exp_depth_scaling(device, args.output_dir)

    if args.exp in ("width", "all"):
        exp_width_scaling(device, args.output_dir)

    if args.exp in ("scaling", "all"):
        exp_scaling_analysis(args.output_dir)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
