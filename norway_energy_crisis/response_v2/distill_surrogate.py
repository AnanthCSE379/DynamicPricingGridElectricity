"""Post-hoc distillation surrogate: explain the 3-layer Transformer with Polynomial Regression.

Trains Linear (79 params), Degree-2 Polynomial (269 params), and Degree-2 + Cubic
(274 params) models to mimic the saved `response_refinement_v3` Transformer ensemble
(`A_seed42_price`, `A_seed7_price`, `A_seed2026_price`), then measures:
  1. Surrogate fidelity (R^2 and RMSE vs. Transformer predictions at 1h/24h/48h/72h)
  2. Where the Transformer diverges from Degree-2 physics (residual by hour-of-day)
  3. Direct Temperature-Demand & Price-Demand curve agreement (Transformer vs. Poly)
  4. Explicit polynomial coefficients explaining the Transformer's learned rules.
"""

import argparse
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from norway_energy_crisis.clean_data import save_json
from norway_energy_crisis.response_v2.data import ConsumerData, TransitionSampler, origins_for
from norway_energy_crisis.response_v2.evaluate import actuals, forecast, summarize
from norway_energy_crisis.response_v2.model import SOFT_CAP, load_model, rollout, soft_ceiling
from norway_energy_crisis.response_v2.poly_surrogate import (
    PolynomialConsumerModel,
    extract_core_features,
    inspect_coefficients,
)


def load_teacher_ensemble(run_root, device="cpu"):
    run_root = Path(run_root)
    paths = [run_root / f"A_seed{s}_price/best.pt" for s in (42, 7, 2026)]
    return [load_model(p, device)[0] for p in paths]


@torch.no_grad()
def teacher_step(teachers, history, static, price, calendar, soft_cap=SOFT_CAP):
    scaled = torch.stack(
        [m(history, static, price, calendar, True) for m in teachers]
    ).mean(0)
    return soft_ceiling(scaled, soft_cap) if soft_cap is not None else scaled


def distill_ridge_init(
    student, teachers, data, n_samples=120000, ridge_alpha=100.0, device="cpu"
):
    """Initialize student weights by Ridge regression on Teacher 1-step predictions."""
    sampler = TransitionSampler(data, data.primary, seed=42)
    h, t, _ = sampler.sample(n_samples)
    inputs = data.inputs(h, t, 1, future_temperatures=True).to(device)
    with torch.no_grad():
        teacher_scaled = []
        for start in range(0, n_samples, 2048):
            sl = slice(start, start + 2048)
            teacher_scaled.append(
                teacher_step(
                    teachers,
                    inputs.history[sl],
                    inputs.static[sl],
                    inputs.prices[sl, 0],
                    inputs.calendar[sl, 0],
                    soft_cap=None,
                )
            )
        y_scaled = torch.cat(teacher_scaled, dim=0).clamp_min(1e-4)
        y_logit = y_scaled + torch.log(-torch.expm1(-y_scaled))

        core = extract_core_features(
            inputs.history, inputs.prices[:, 0], inputs.calendar[:, 0], True
        )
        parts = [core]
        if student.pair_i.numel() > 0:
            parts.append(core[:, student.pair_i] * core[:, student.pair_j])
        if student.cubic_idx.numel() > 0:
            parts.append(core[:, student.cubic_idx] ** 3)
        poly = torch.cat(parts, dim=-1)
        mean = poly.mean(dim=0)
        std = poly.std(dim=0).clamp_min(1e-3)
        student.poly_mean.copy_(mean)
        student.poly_std.copy_(std)

        X = torch.cat([(poly - mean) / std, inputs.static], dim=-1)
        X_aug = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=-1)
        # Solve on CPU if linalg.solve has MPS limitations
        X_cpu = X_aug.cpu()
        y_cpu = y_logit.cpu()
        XtX = X_cpu.T @ X_cpu
        reg = torch.eye(XtX.shape[0]) * ridge_alpha
        reg[-1, -1] = 0.0
        w = torch.linalg.solve(XtX + reg, X_cpu.T @ y_cpu).to(device)
        student.linear.weight.data.copy_(w[:-1].unsqueeze(0))
        student.linear.bias.data.copy_(w[-1:].clone())


def build_teacher_rollout_pool(teachers, data, n_trajs=3072, horizon=48, device="cpu"):
    """Generate shared multi-step Teacher rollouts once for fast student distillation."""
    sampler = TransitionSampler(data, data.primary, seed=7)
    h, t, _ = sampler.sample(n_trajs)
    inputs_list, preds_list = [], []
    with torch.no_grad():
        for start in range(0, n_trajs, 256):
            sl = slice(start, start + 256)
            inp = data.inputs(h[sl], t[sl], horizon, future_temperatures=True).to(device)
            pred = rollout(teachers, inp, horizon, soft_cap=SOFT_CAP).cpu()
            inputs_list.append(inp.to("cpu"))
            preds_list.append(pred)
    return inputs_list, preds_list


def distill_rollout(student, pool, data, steps=600, batch_size=128, device="cpu"):
    """Fine-tune student to match cached Teacher multi-step rollouts (1h -> 6h -> 24h -> 48h)."""
    student.train()
    inputs_list, preds_list = pool
    train_mean = float(
        np.mean(data.demand[data.primary[:, None], np.flatnonzero(data.partitions == 0)])
    )
    loss_scale = max(train_mean**2, 1e-6)
    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    rng = np.random.default_rng(13)

    for step in range(1, steps + 1):
        frac = step / steps
        horizon = 1 if frac < 0.15 else (6 if frac < 0.35 else (24 if frac < 0.65 else 48))
        chunk_idx = int(rng.integers(len(inputs_list)))
        inp_chunk = inputs_list[chunk_idx]
        pred_chunk = preds_list[chunk_idx]
        n = pred_chunk.shape[0]
        pick = rng.integers(n, size=min(batch_size, n))
        # Slice random batch from chunk
        from norway_energy_crisis.response_v2.data import tensor_inputs
        temps = inp_chunk.temperatures[pick, :horizon] if inp_chunk.temperatures is not None else None
        inp = tensor_inputs(
            inp_chunk.history[pick],
            inp_chunk.static[pick],
            inp_chunk.scales[pick],
            inp_chunk.prices[pick, :horizon],
            inp_chunk.calendar[pick, :horizon],
            temperatures=temps,
        ).to(device)
        teacher_pred = pred_chunk[pick, :horizon].to(device)
        student_pred = rollout(student, inp, horizon, soft_cap=SOFT_CAP)
        pointwise = torch.mean((student_pred - teacher_pred) ** 2)
        energy_bias_sq = torch.mean(
            (student_pred.mean(1) - teacher_pred.mean(1)) ** 2
        )
        loss = (pointwise + 0.25 * energy_bias_sq) / loss_scale
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()
        sched.step()
    student.eval()


def fidelity_metrics(student_pred, teacher_pred):
    """Compute R^2 and RMSE of student relative to teacher across horizons."""
    out = {}
    for end in (1, 6, 24, 48, 72):
        s = student_pred[:, :, :end].astype(np.float64)
        t = teacher_pred[:, :, :end].astype(np.float64)
        diff = s - t
        sse = float(np.sum(diff**2))
        sst = float(np.sum((t - t.mean()) ** 2))
        r2 = 1.0 - sse / max(sst, 1e-12)
        rmse = float(np.sqrt(np.mean(diff**2)))
        corr = float(np.corrcoef(s.ravel(), t.ravel())[0, 1])
        out[f"{end}h"] = {"r2": r2, "rmse_vs_teacher": rmse, "corr": corr}
    # Residual by hour-of-day (0..23) over 72h
    err = student_pred.astype(np.float64) - teacher_pred.astype(np.float64)
    rmse_by_tod = [
        float(np.sqrt(np.mean(err[:, :, h::24] ** 2))) for h in range(24)
    ]
    bias_by_tod = [float(np.mean(err[:, :, h::24])) for h in range(24)]
    out["residual_by_hour_of_day_rmse"] = rmse_by_tod
    out["residual_by_hour_of_day_bias"] = bias_by_tod
    return out


def make_distill_plots(
    output, results, teacher_pred, poly_pred, teachers, poly_model, data, device
):
    output = Path(output)
    # 1. Fidelity & Residual-by-hour plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    horizons = [1, 6, 24, 48, 72]
    colors = {"linear": "#ff7f0e", "poly_deg2": "#2ca02c", "poly_deg2_cubic": "#d62728"}
    for name, res in results.items():
        r2s = [res["fidelity"][f"{h}h"]["r2"] for h in horizons]
        axes[0].plot(
            horizons,
            r2s,
            "o-",
            lw=2.2,
            color=colors[name],
            label=f"{name} (72h R²={r2s[-1]:.3f})",
        )
    axes[0].set_xlabel("Forecast Horizon (hours)")
    axes[0].set_ylabel("Fidelity $R^2$ vs. Transformer")
    axes[0].set_title("How Much of the 424K-Param Transformer Do Polynomials Explain?")
    axes[0].set_xticks(horizons)
    axes[0].set_ylim(0.75, 1.0)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    hod = np.arange(24)
    for name in ("linear", "poly_deg2"):
        axes[1].plot(
            hod,
            results[name]["fidelity"]["residual_by_hour_of_day_rmse"],
            "o-",
            lw=2.0,
            color=colors[name],
            label=f"||Transformer − {name}|| RMSE",
        )
    axes[1].set_xlabel("Hour of Day (0–23)")
    axes[1].set_ylabel("Residual RMSE vs. Transformer (kWh)")
    axes[1].set_title("Where Transformer Attention Differs From Degree-2 Physics")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "distill_fidelity_and_residuals.png", dpi=160)
    plt.close(fig)

    # 2. Transformer vs. Distilled Poly_Deg2: Temperature Curve & Price Curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    val_origins = origins_for(data.partitions, 1, 1, daily=True)[:10]
    hh = data.primary[:150]
    batch = data.inputs(hh, np.repeat(val_origins[0], len(hh)), 1, future_temperatures=True).to(device)
    base_hist = batch.history.clone()

    t_mean = float(data.state["temperature_mean"])
    t_std = float(data.state["temperature_std"])
    temps_c = np.linspace(-20.0, 20.0, 41)
    t_trans, t_poly = [], []
    with torch.no_grad():
        for tc in temps_c:
            tz = float((tc - t_mean) / t_std)
            h_mod = base_hist.clone()
            h_mod[:, :, 2] = tz
            qt = teacher_step(teachers, h_mod, batch.static, batch.prices[:, 0], batch.calendar[:, 0])
            qp = soft_ceiling(poly_model(h_mod, batch.static, batch.prices[:, 0], batch.calendar[:, 0]))
            t_trans.append(float((qt * batch.scales).mean()))
            t_poly.append(float((qp * batch.scales).mean()))

    axes[0].plot(temps_c, t_trans, lw=2.5, color="#1f77b4", label="Transformer Ensemble (424K×3)")
    axes[0].plot(temps_c, t_poly, lw=2.2, ls="--", color="#2ca02c", label="Distilled Poly Deg-2 (269 params)")
    axes[0].set_xlabel("Outdoor Temperature (°C)")
    axes[0].set_ylabel("Mean Predicted Load (kWh)")
    axes[0].set_title("Temperature-Demand Response: Transformer vs. Distilled Poly")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    prices_nok = np.linspace(0.05, 2.00, 40)
    p_trans, p_poly = [], []
    with torch.no_grad():
        for pn in prices_nok:
            pz = torch.full_like(batch.prices[:, 0], float(data.features.base.price(pn)))
            qt = teacher_step(teachers, base_hist, batch.static, pz, batch.calendar[:, 0])
            qp = soft_ceiling(poly_model(base_hist, batch.static, pz, batch.calendar[:, 0]))
            p_trans.append(float((qt * batch.scales).mean()))
            p_poly.append(float((qp * batch.scales).mean()))

    axes[1].plot(prices_nok, p_trans, lw=2.5, color="#1f77b4", label="Transformer Ensemble (424K×3)")
    axes[1].plot(prices_nok, p_poly, lw=2.2, ls="--", color="#2ca02c", label="Distilled Poly Deg-2 (269 params)")
    axes[1].set_xlabel("Candidate Next-Hour Price (NOK/kWh)")
    axes[1].set_ylabel("Mean Predicted Load (kWh)")
    axes[1].set_title("Price-Demand Response: Transformer vs. Distilled Poly")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output / "distill_physics_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleaned", default="norway_energy_crisis/cleaned")
    parser.add_argument("--data", default="norway_energy_crisis/prepared")
    parser.add_argument(
        "--prepared-v2", default="norway_energy_crisis/runs/response_refinement_v3/prepared"
    )
    parser.add_argument("--teacher-root", default="norway_energy_crisis/runs/response_refinement_v3")
    parser.add_argument("--output", default="norway_energy_crisis/runs/poly_distill_v1")
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {args.device}", flush=True)
    data = ConsumerData(args.cleaned, args.data, args.prepared_v2)
    teachers = load_teacher_ensemble(args.teacher_root, args.device)
    test_days = origins_for(data.partitions, 2, 72, daily=True)
    truth = actuals(data, test_days, 72)

    cached_teacher = Path(args.teacher_root) / "predictions/test_revised_ensemble.npz"
    if cached_teacher.exists():
        print(f"Loading cached Transformer Ensemble test predictions from {cached_teacher}...", flush=True)
        teacher_pred = np.load(cached_teacher)["prediction"]
    else:
        print("Computing Transformer Ensemble 72h test predictions...", flush=True)
        teacher_pred = forecast(
            teachers, data, test_days, 72, args.device, batch_size=256, future_temperatures=True, soft_cap=SOFT_CAP
        )
    teacher_summary = summarize(teacher_pred, truth, data, test_days)
    print(
        f"  Teacher Ensemble: 1h={teacher_summary['rmse_1h']:.5f}, "
        f"24h={teacher_summary['rmse_24h']:.5f}, "
        f"48h={teacher_summary['rmse_48h']:.5f}, 72h={teacher_summary['rmse_72h']:.5f}",
        flush=True,
    )

    print("Generating shared Teacher 48h rollout pool...", flush=True)
    pool = build_teacher_rollout_pool(teachers, data, n_trajs=2560, horizon=48, device=args.device)

    configs = [
        ("linear", 1, False),
        ("poly_deg2", 2, False),
        ("poly_deg2_cubic", 2, True),
    ]
    results = {}
    students = {}

    for name, degree, inc_cubic in configs:
        print(f"Distilling Transformer -> {name}...", flush=True)
        student = PolynomialConsumerModel(
            data.features.static.shape[1], degree=degree, include_cubic=inc_cubic
        ).to(args.device)
        distill_ridge_init(student, teachers, data, n_samples=50000, ridge_alpha=100.0, device=args.device)
        distill_rollout(student, pool, data, steps=600, batch_size=128, device=args.device)
        pred = forecast(
            [student], data, test_days, 72, args.device, batch_size=256, future_temperatures=True, soft_cap=SOFT_CAP
        )
        fid = fidelity_metrics(pred, teacher_pred)
        truth_sum = summarize(pred, truth, data, test_days)
        coef = inspect_coefficients(student, top_k=40)
        results[name] = {
            "fidelity": fid,
            "vs_ground_truth": {
                k: truth_sum[k]
                for k in ("rmse_1h", "rmse_6h", "rmse_24h", "rmse_48h", "rmse_72h", "energy_bias_kwh_per_household")
            },
            "coefficients": coef,
        }
        students[name] = student
        print(
            f"  {name}: R2(1h/24h/72h)={fid['1h']['r2']:.4f}/{fid['24h']['r2']:.4f}/{fid['72h']['r2']:.4f}, "
            f"RMSE_vs_Teacher(24h/72h)={fid['24h']['rmse_vs_teacher']:.4f}/{fid['72h']['rmse_vs_teacher']:.4f}, "
            f"RMSE_vs_Truth(24h/72h)={truth_sum['rmse_24h']:.4f}/{truth_sum['rmse_72h']:.4f}",
            flush=True,
        )

    save_json(output / "distill_evaluation.json", results)
    make_distill_plots(
        output, results, teacher_pred, None, teachers, students["poly_deg2"], data, args.device
    )
    print(f"Done in {time.monotonic() - t0:.1f}s -> {output}", flush=True)


if __name__ == "__main__":
    main()
