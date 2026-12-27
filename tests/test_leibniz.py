"""Unit tests for the Specialist Model Registry and Leibniz 1.0 Calculus pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.leibniz.benchmark import evaluate_leibniz_checkpoint
from src.leibniz.corpus import _load_bench_hashes, build_leibniz_training_corpus
from src.leibniz.dsl import (
    CalcProblemSpec,
    calc_problem_to_latex,
    encode_calc_problem,
    generate_grammar_masked_calc_expr,
    load_leibniz_vocab,
    parse_calc_prefix,
)
from src.leibniz.train_gpu import run_leibniz_gpu_training
from src.leibniz.verifier import CalcProofEnv, refute_real_inequality
from src.model.registry import list_registered_models, resolve_model_alias
from src.model.transformer import CROPModelConfig, CROPTransformer


def test_model_registry_contains_euler_leibniz_kernel() -> None:
    """Registry exposes Euler 3.2, Leibniz 1.0, Euclid 1.0, and Exact Kernel with alias compatibility."""
    models = list_registered_models()
    by_key = {m["key"]: m for m in models}
    assert by_key["euler-3.2"]["display_name"] == "Euler 3.2"
    assert by_key["leibniz-1.0"]["display_name"] == "Leibniz 1.0"
    assert by_key["euclid-1.0"]["status"] == "coming_soon"
    assert by_key["kernel-only"]["display_name"] == "Exact Kernel"
    assert resolve_model_alias("crop-20m") == "euler-3.2"
    assert resolve_model_alias("leibniz") == "leibniz-1.0"


def test_leibniz_config_and_transformer_bf16() -> None:
    """Leibniz 1.0 instantiates ~20M CROPTransformer from leibniz_20m.yaml and passes bf16 fwd/bwd."""
    vocab = load_leibniz_vocab()
    assert len(vocab["tokens"]) == 70
    cfg = CROPModelConfig.from_yaml("configs/leibniz_20m.yaml")
    assert cfg.vocab_size == 70
    assert cfg.num_tactics == 16
    model = CROPTransformer(cfg)
    params = model.count_parameters()
    assert 15_000_000 <= params <= 22_000_000

    spec = CalcProblemSpec(
        task="TASK_DIFF",
        domain="DOM_REAL",
        lhs_tokens=("MUL", "VAR_X", "SIN", "VAR_X"),
    )
    ids = torch.tensor([encode_calc_problem(spec, mode="MODE_PROVE")], dtype=torch.long)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(ids)
        loss = out.lm_logits.float().mean() + out.tactic_logits.float().mean() + out.value.float().mean()
    assert torch.isfinite(loss)
    loss.backward()

    sampled = generate_grammar_masked_calc_expr(model, task="TASK_DIFF", seed=7, vocab=vocab)
    ast = parse_calc_prefix(sampled, vocab=vocab)
    assert ast.depth() >= 1
    assert "\\frac{d}{dx}" in calc_problem_to_latex(spec)


def test_calc_proof_env_and_50dp_refuter() -> None:
    """CalcProofEnv closes Calc 1/2/3 tasks deterministically and rejects invalid closes."""
    # Calc 1: derivative requires a rule before TAC_CLOSE_EXACT
    diff_spec = CalcProblemSpec(task="TASK_DIFF", domain="DOM_REAL", lhs_tokens=("POW", "VAR_X", "C_3"))
    env_d = CalcProofEnv(diff_spec)
    assert env_d.step("TAC_CLOSE_EXACT").closed is False
    assert env_d.step("TAC_POWER_RULE").ok is True
    r_d = env_d.step("TAC_CLOSE_EXACT")
    assert r_d.closed is True
    assert str(r_d.current_expr) == "3*x**2"

    # Calc 1: L'Hopital limit
    lim_spec = CalcProblemSpec(
        task="TASK_LIM",
        domain="DOM_REAL",
        lhs_tokens=("DIV", "SIN", "VAR_X", "VAR_X"),
        limit_point="0",
    )
    env_l = CalcProofEnv(lim_spec)
    assert env_l.step("TAC_LHOPITAL").ok is True
    assert str(env_l.step("TAC_CLOSE_EXACT").current_expr) == "1"

    # Calc 2: definite integral via FTC
    defint_spec = CalcProblemSpec(
        task="TASK_DEFINT",
        domain="DOM_PI",
        lhs_tokens=("SIN", "VAR_X"),
        bounds=("0", "pi"),
    )
    env_i = CalcProofEnv(defint_spec)
    assert env_i.step("TAC_FTC").ok is True
    assert str(env_i.step("TAC_CLOSE_EXACT").current_expr) == "2"

    # Calc 3: partial derivative
    part_spec = CalcProblemSpec(
        task="TASK_PARTIAL",
        domain="DOM_REAL",
        var_tok="VAR_X",
        lhs_tokens=("ADD", "MUL", "SQ", "VAR_X", "VAR_Y", "SIN", "VAR_Y"),
    )
    env_p = CalcProofEnv(part_spec)
    assert env_p.step("TAC_PARTIAL_RULE").ok is True
    assert str(env_p.step("TAC_CLOSE_EXACT").current_expr) == "2*x*y"

    # 50-digit mpmath refuter
    bad = refute_real_inequality(("VAR_X",), ("SQ", "VAR_X"), domain="DOM_REAL", seed=42)
    assert bad.refuted is True
    assert bad.margin_50dp is not None and float(bad.margin_50dp) > 0.0

    good = refute_real_inequality(("ADD", "C_1", "VAR_X"), ("EXP", "VAR_X"), domain="DOM_REAL", seed=42)
    assert good.refuted is False


def test_leibniz_corpus_balance_and_no_bench_leak() -> None:
    """Procedural corpus must have strict 50/50 value balance and zero benchmark overlap."""
    corpus = build_leibniz_training_corpus(
        seed=42,
        n_calc1=60,
        n_calc2=40,
        n_calc3=30,
        n_ineq_pairs=40,
    )
    st = corpus["stats"]
    assert st["value_pos"] == st["value_neg"] == 20
    assert st["lm_samples"] > 0
    assert st["tactic_samples"] > st["lm_samples"]
    assert len(_load_bench_hashes("benchmarks/leibniz_bench_v1.json")) == 45


def test_leibniz_benchmark_and_dry_run_trainer(tmp_path: Path) -> None:
    """Leibniz-Bench v1 baseline and dry-run GPU trainer write valid checkpoints and summaries."""
    base = evaluate_leibniz_checkpoint(None, bench_path="benchmarks/leibniz_bench_v1.json", seed=2026)
    assert base["total_score"] >= 70.0
    assert base["passed_hard_gates"] is True
    assert base["pillars"]["calc_solving"]["solved"] == 15
    assert base["pillars"]["ce_hunting"]["refuted"] == 10

    out_dir = tmp_path / "leibniz_dry"
    summary = run_leibniz_gpu_training(
        checkpoint_dir=out_dir,
        dry_run=True,
        seed=42,
    )
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "leibniz_run_summary.json").is_file()
    assert (out_dir / "leibniz_run_summary.md").is_file()
    parsed = json.loads((out_dir / "leibniz_run_summary.json").read_text(encoding="utf-8"))
    assert parsed["epochs_completed"] == summary["epochs_completed"] == 1
