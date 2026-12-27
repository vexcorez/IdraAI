"""Leibniz-Bench v1: fixed 100-point 5-pillar evaluator with anti-collapse gates."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.dsl.ast_nodes import DSLParseError
from src.leibniz.dsl import (
    LEIBNIZ_TACTICS,
    CalcProblemSpec,
    calc_expr_to_sympy,
    encode_calc_problem,
    generate_grammar_masked_calc_expr,
    load_leibniz_vocab,
)
from src.leibniz.verifier import CalcProofEnv, refute_real_inequality
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.utils.telemetry import strip_compiled_prefix


def _solve_with_policy(
    spec: CalcProblemSpec,
    model: CROPTransformer | None,
    device: torch.device,
    max_steps: int = 6,
) -> tuple[bool, int]:
    env = CalcProofEnv(spec, max_steps=max_steps)
    ids = encode_calc_problem(spec, mode="MODE_PROVE", include_tactics=False)
    for step_idx in range(max_steps):
        if env.closed:
            return True, step_idx
        if model is not None:
            with torch.no_grad():
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(inp).tactic_logits[0].float()
                order = torch.argsort(logits, descending=True).tolist()
            ranked = [LEIBNIZ_TACTICS[int(i)] for i in order if int(i) < len(LEIBNIZ_TACTICS)]
        else:
            ranked = list(LEIBNIZ_TACTICS)

        # Prefer TAC_CLOSE_EXACT once a rule has been applied, else pick top applicable tactic
        if env.applied_rule and "TAC_CLOSE_EXACT" in ranked[:4]:
            res = env.step("TAC_CLOSE_EXACT")
            if res.closed:
                return True, len(env.history)

        progressed = False
        for tac in ranked:
            if tac in env.history:
                continue
            if tac == "TAC_CLOSE_EXACT" and not env.applied_rule and spec.task in {"TASK_DIFF", "TASK_INT"}:
                continue
            res = env.step(tac)
            if res.ok:
                progressed = True
                if res.closed:
                    return True, len(env.history)
                break
        if not progressed:
            break
    return env.closed, len(env.history)


def evaluate_leibniz_checkpoint(
    weights_path: str | Path | None = None,
    *,
    model: CROPTransformer | None = None,
    bench_path: str | Path = "benchmarks/leibniz_bench_v1.json",
    model_config_path: str | Path = "configs/leibniz_20m.yaml",
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a Leibniz checkpoint (or kernel-only baseline) on Leibniz-Bench v1."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    bench = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    vocab = load_leibniz_vocab()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    active_model = model
    if active_model is None and weights_path is not None and Path(weights_path).is_file():
        cfg = CROPModelConfig.from_yaml(model_config_path)
        active_model = CROPTransformer(cfg).to(device)
        raw = torch.load(weights_path, map_location=device, weights_only=False)
        state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        active_model.load_state_dict(strip_compiled_prefix(state))
        active_model.eval()
    elif active_model is not None:
        device = next(active_model.parameters()).device
        active_model.eval()

    # Pillar 1: Calculus Solving (30 pts)
    calc_items = bench["calc_problems"]
    solved = 0
    steps_sum = 0
    entropies: list[float] = []
    for item in calc_items:
        spec = CalcProblemSpec(
            problem_id=item["id"],
            level=item["level"],
            task=item["task"],
            domain=item["domain"],
            var_tok=item["var_tok"],
            lhs_tokens=tuple(item["lhs_tokens"]),
            bounds=tuple(item["bounds"]) if item.get("bounds") else None,
            limit_point=item.get("limit_point"),
            prompt_text=item.get("prompt_text", ""),
        )
        ok, n_steps = _solve_with_policy(spec, active_model, device)
        if ok:
            solved += 1
            steps_sum += max(1, n_steps)
        if active_model is not None:
            with torch.no_grad():
                inp = torch.tensor([encode_calc_problem(spec, mode="MODE_PROVE")], dtype=torch.long, device=device)
                probs = F.softmax(active_model(inp).tactic_logits[0].float(), dim=-1)
                ent = float(-(probs * torch.log(probs.clamp_min(1e-8))).sum().item())
                entropies.append(ent)
    solve_score = round(30.0 * (solved / max(1, len(calc_items))), 2)

    # Pillar 2: Real Inequality CE Hunting (25 pts)
    ref_items = bench["refutable_inequalities"]
    refuted = 0
    for item in ref_items:
        r = refute_real_inequality(
            item["lhs_tokens"],
            item["rhs_tokens"],
            relation=item["relation"],
            domain=item["domain"],
            seed=seed,
        )
        if r.refuted:
            refuted += 1
    ce_score = round(25.0 * (refuted / max(1, len(ref_items))), 2)

    # Pillar 3: Value Calibration (20 pts)
    val_items = bench["value_pairs"]
    correct_val = 0
    pos_preds = 0
    neg_preds = 0
    if active_model is not None:
        with torch.no_grad():
            for item in val_items:
                spec = CalcProblemSpec(
                    problem_id=item["id"],
                    task="TASK_INEQ",
                    domain=item["domain"],
                    relation=item["relation"],
                    lhs_tokens=tuple(item["lhs_tokens"]),
                    rhs_tokens=tuple(item["rhs_tokens"]),
                )
                inp = torch.tensor([encode_calc_problem(spec, mode="MODE_PROVE")], dtype=torch.long, device=device)
                pred = float(active_model(inp).value[0].item())
                label = float(item["label"])
                if pred >= 0.0:
                    pos_preds += 1
                else:
                    neg_preds += 1
                if (pred >= 0.0 and label > 0.0) or (pred < 0.0 and label < 0.0):
                    correct_val += 1
        acc = correct_val / max(1, len(val_items))
        same_sign = max(pos_preds, neg_preds) / max(1, len(val_items))
        val_score = round(20.0 * acc, 2)
    else:
        acc = 0.5
        same_sign = 0.5
        val_score = 10.0

    # Pillar 4: Expression Diversity & Grammar Validity (15 pts)
    valid_expr = 0
    unique_exprs: set[str] = set()
    n_samples = 20
    if active_model is not None:
        for i in range(n_samples):
            toks = generate_grammar_masked_calc_expr(
                active_model,
                task="TASK_DIFF" if i % 2 == 0 else "TASK_INT",
                seed=seed + i,
                vocab=vocab,
            )
            try:
                expr = calc_expr_to_sympy(toks, vocab=vocab)
                valid_expr += 1
                unique_exprs.add(str(expr))
            except (DSLParseError, ValueError, TypeError, ZeroDivisionError):
                unique_exprs.discard("")
        div_score = round(
            7.5 * (valid_expr / n_samples) + 7.5 * (len(unique_exprs) / n_samples),
            2,
        )
    else:
        valid_expr = n_samples
        unique_exprs = {f"baseline_{i}" for i in range(n_samples)}
        div_score = 10.0

    # Pillar 5: Soundness & Anti-Collapse Gate (10 pts)
    mean_ent = sum(entropies) / len(entropies) if entropies else math.log(len(LEIBNIZ_TACTICS))
    collapse_flags: list[str] = []
    if active_model is not None:
        if same_sign >= 0.95:
            collapse_flags.append(f"VALUE_COLLAPSE({same_sign:.2f})")
        if mean_ent < 0.2:
            collapse_flags.append(f"POLICY_COLLAPSE({mean_ent:.2f})")
    passed_gates = len(collapse_flags) == 0
    gate_score = 10.0 if passed_gates else 0.0

    total = round(solve_score + ce_score + val_score + div_score + gate_score, 2)
    return {
        "benchmark": bench.get("name", "Leibniz-Bench v1"),
        "weights_path": str(weights_path) if weights_path else ("in-memory" if active_model is not None else "kernel-only"),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_score": total,
        "passed_hard_gates": passed_gates,
        "collapse_flags": collapse_flags,
        "pillars": {
            "calc_solving": {
                "score": solve_score,
                "max": 30.0,
                "solved": solved,
                "total": len(calc_items),
                "avg_steps": round(steps_sum / solved, 2) if solved else 0.0,
            },
            "ce_hunting": {
                "score": ce_score,
                "max": 25.0,
                "refuted": refuted,
                "total": len(ref_items),
            },
            "value_calibration": {
                "score": val_score,
                "max": 20.0,
                "accuracy": round(acc, 4),
                "same_sign_frac": round(same_sign, 4),
            },
            "expression_diversity": {
                "score": div_score,
                "max": 15.0,
                "valid": valid_expr,
                "unique": len(unique_exprs),
                "total": n_samples,
            },
            "soundness_gate": {
                "score": gate_score,
                "max": 10.0,
                "policy_entropy": round(mean_ent, 3),
            },
        },
    }
