"""Epoch-based GPU trainer for Leibniz 1.0 (`python -m src.leibniz.train_gpu`)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.leibniz.benchmark import evaluate_leibniz_checkpoint
from src.leibniz.corpus import build_leibniz_training_corpus
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.utils.telemetry import (
    save_checkpoint,
    set_deterministic_seeds,
    strip_compiled_prefix,
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _pad_batch(seqs: list[list[int]], max_len: int, device: torch.device) -> torch.Tensor:
    clipped = [s[:max_len] for s in seqs]
    width = max(2, max(len(s) for s in clipped))
    out = torch.zeros((len(clipped), width), dtype=torch.long)
    for i, s in enumerate(clipped):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device, non_blocking=(device.type == "cuda"))


def _render_summary_md(summary: dict[str, Any]) -> str:
    base = summary["baseline_eval"]
    final = summary["final_eval"]
    lines = [
        "# Leibniz 1.0 GPU Training Summary",
        f"- **Timestamp (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Device**: `{summary['device']}` | **Peak VRAM**: `{summary['peak_vram_mb']:.1f} MB` | **Elapsed**: `{summary['elapsed_sec']:.2f}s`",
        f"- **Epochs**: `{summary['epochs_completed']}/{summary['epochs_requested']}` (`steps_per_epoch={summary['steps_per_epoch']}`)",
        f"- **Corpus**: `{summary['corpus_stats']}`",
        f"- **Baseline**: **{base['total_score']:.2f} / 100** (`gate={'PASS' if base['passed_hard_gates'] else 'FAIL'}`)",
        f"- **Best Champion**: **{final['total_score']:.2f} / 100** (`gate={'PASS' if final['passed_hard_gates'] else 'FAIL'}`)",
        "",
        "| Pillar | Baseline | Best Champion | Max |",
        "| :--- | ---: | ---: | ---: |",
    ]
    labels = {
        "calc_solving": "Calculus Solving (Calc 1–3)",
        "ce_hunting": "Inequality CE Hunting",
        "value_calibration": "Value Calibration",
        "expression_diversity": "Expression Diversity & Syntax",
        "soundness_gate": "Soundness & Anti-Collapse Gate",
    }
    for key, label in labels.items():
        bp = base["pillars"][key]
        fp = final["pillars"][key]
        lines.append(f"| {label} | {bp['score']:.2f} | **{fp['score']:.2f}** | {fp['max']:.1f} |")
    return "\n".join(lines) + "\n"


def run_leibniz_gpu_training(
    *,
    model_config_path: str | Path = "configs/leibniz_20m.yaml",
    bench_path: str | Path = "benchmarks/leibniz_bench_v1.json",
    checkpoint_dir: str | Path = "checkpoints/leibniz",
    resume_path: str | Path | None = None,
    epochs: int = 20,
    steps_per_epoch: int = 250,
    batch_size: int = 128,
    lr: float = 3e-4,
    max_wall_minutes: float = 180.0,
    compile_model: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Leibniz 1.0 (~20M CROPTransformer) across epochs with Leibniz-Bench v1 gating."""
    set_deterministic_seeds(seed)
    t_start = time.monotonic()
    wall_limit_sec = max(10.0, float(max_wall_minutes) * 60.0)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    cfg = CROPModelConfig.from_yaml(model_config_path)
    model = CROPTransformer(cfg).to(device)
    if resume_path is not None and Path(resume_path).is_file():
        raw = torch.load(resume_path, map_location=device, weights_only=False)
        state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        model.load_state_dict(strip_compiled_prefix(state))
        print(f"[leibniz] resumed from {resume_path}", flush=True)

    corpus = build_leibniz_training_corpus(
        seed=seed,
        bench_path=bench_path,
        n_calc1=120 if dry_run else 600,
        n_calc2=80 if dry_run else 400,
        n_calc3=60 if dry_run else 300,
        n_ineq_pairs=80 if dry_run else 400,
    )
    corpus_stats = corpus["stats"]

    baseline_eval = evaluate_leibniz_checkpoint(
        None,
        model=None,
        bench_path=bench_path,
        model_config_path=model_config_path,
        seed=seed,
    )
    best_score = -1.0
    best_eval = baseline_eval
    best_ckpt = ckpt_dir / "best_champion.pt"
    latest_ckpt = ckpt_dir / "latest.pt"
    metrics_path = ckpt_dir / "metrics.jsonl"

    print(
        f"[leibniz] device={device} params={model.count_parameters()} baseline={baseline_eval['total_score']:.2f}/100 corpus={corpus_stats}",
        flush=True,
    )

    if compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total_steps = max(1, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    rng = random.Random(seed)
    lm_pool: list[list[int]] = corpus["lm_samples"]
    tac_pool: list[tuple[list[int], int, float]] = corpus["tactic_samples"]
    val_pool: list[tuple[list[int], float]] = corpus["value_samples"]
    max_seq = cfg.max_seq_len

    history: list[dict[str, Any]] = []
    if metrics_path.exists():
        metrics_path.unlink()

    actual_epochs = 1 if dry_run else epochs
    actual_steps = 2 if dry_run else steps_per_epoch

    for epoch in range(1, actual_epochs + 1):
        if time.monotonic() - t_start >= wall_limit_sec:
            print(f"[leibniz] wall-time limit reached before epoch {epoch}", flush=True)
            break
        model.train()
        loss_sum = 0.0
        for _ in range(actual_steps):
            bs = min(batch_size, max(2, len(lm_pool)))
            lm_b = _pad_batch([rng.choice(lm_pool) for _ in range(bs)], max_seq, device)
            tac_pick = [rng.choice(tac_pool) for _ in range(bs)]
            tac_ids = _pad_batch([x[0] for x in tac_pick], max_seq, device)
            tac_tgt = torch.tensor([x[1] for x in tac_pick], dtype=torch.long, device=device)
            val_pick = [rng.choice(val_pool) for _ in range(bs)]
            val_ids = _pad_batch([x[0] for x in val_pick], max_seq, device)
            val_tgt = torch.tensor([x[1] for x in val_pick], dtype=torch.float32, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                # 1. LM loss over Calc 1-3 prefix sequences
                lm_out = model(lm_b[:, :-1])
                lm_loss = F.cross_entropy(
                    lm_out.lm_logits.float().reshape(-1, lm_out.lm_logits.shape[-1]),
                    lm_b[:, 1:].reshape(-1),
                    ignore_index=0,
                )
                # 2. Tactic policy loss + entropy regularization
                tac_out = model(tac_ids)
                tac_logits = tac_out.tactic_logits.float()
                tac_loss = F.cross_entropy(tac_logits, tac_tgt)
                probs = F.softmax(tac_logits, dim=-1)
                entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
                # 3. Balanced contrastive value MSE
                val_out = model(val_ids)
                val_loss = F.mse_loss(val_out.value.float().squeeze(-1), val_tgt)

                loss = lm_loss + 1.5 * tac_loss + 1.0 * val_loss - 0.01 * entropy

            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            loss_sum += float(loss.item())

        mean_loss = loss_sum / max(1, actual_steps)
        save_checkpoint(
            latest_ckpt,
            model,
            opt,
            sched,
            step=epoch * actual_steps,
            epoch=epoch,
            extra={"epoch": epoch},
            update_latest=False,
        )

        eval_res = evaluate_leibniz_checkpoint(
            None,
            model=model,
            bench_path=bench_path,
            model_config_path=model_config_path,
            seed=seed,
        )
        promoted = False
        if eval_res["passed_hard_gates"] and float(eval_res["total_score"]) > best_score:
            best_score = float(eval_res["total_score"])
            best_eval = eval_res
            promoted = True
            save_checkpoint(
                best_ckpt,
                model,
                opt,
                sched,
                step=epoch * actual_steps,
                epoch=epoch,
                extra={"epoch": epoch, "bench_score": best_score},
                update_latest=False,
            )

        rec = {
            "epoch": epoch,
            "step": epoch * actual_steps,
            "mean_loss": round(mean_loss, 4),
            "bench_score": eval_res["total_score"],
            "passed_hard_gates": eval_res["passed_hard_gates"],
            "collapse_flags": eval_res["collapse_flags"],
            "promoted": promoted,
            "lr": round(float(sched.get_last_lr()[0]), 7),
        }
        history.append(rec)
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"[leibniz] epoch={epoch}/{actual_epochs} loss={mean_loss:.4f} bench={eval_res['total_score']:.2f}/100 "
            f"gate={'PASS' if eval_res['passed_hard_gates'] else 'FAIL'} promoted={promoted}",
            flush=True,
        )

    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": str(device),
        "peak_vram_mb": peak_vram,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "epochs_requested": actual_epochs,
        "epochs_completed": len(history),
        "steps_per_epoch": actual_steps,
        "corpus_stats": corpus_stats,
        "baseline_eval": baseline_eval,
        "final_eval": best_eval,
        "history": history,
        "checkpoint_dir": str(ckpt_dir),
    }
    _write_text_atomic(ckpt_dir / "leibniz_run_summary.json", json.dumps(summary, indent=2))
    _write_text_atomic(ckpt_dir / "leibniz_run_summary.md", _render_summary_md(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Leibniz 1.0 (~20M Calculus CROPTransformer).")
    parser.add_argument("--config", type=str, default="configs/leibniz_20m.yaml")
    parser.add_argument("--bench-path", type=str, default="benchmarks/leibniz_bench_v1.json")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/leibniz")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-wall-minutes", type=float, default=180.0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_leibniz_gpu_training(
        model_config_path=args.config,
        bench_path=args.bench_path,
        checkpoint_dir=args.checkpoint_dir,
        resume_path=args.resume,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        max_wall_minutes=args.max_wall_minutes,
        compile_model=args.compile,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
