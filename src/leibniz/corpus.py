"""Procedural Calc 1-3 + Real Analysis corpus builder with strict 50/50 value balancing."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.leibniz.dsl import (
    LEIBNIZ_TACTIC_TO_IDX,
    CalcProblemSpec,
    calc_problem_hash,
    encode_calc_problem,
    load_leibniz_vocab,
)
from src.leibniz.verifier import refute_real_inequality


def _load_bench_hashes(bench_path: str | Path) -> set[str]:
    p = Path(bench_path)
    if not p.is_file():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    blocked: set[str] = set()
    for item in data.get("calc_problems", []):
        spec = CalcProblemSpec(
            task=item["task"],
            domain=item["domain"],
            var_tok=item["var_tok"],
            lhs_tokens=tuple(item["lhs_tokens"]),
            bounds=tuple(item["bounds"]) if item.get("bounds") else None,
            limit_point=item.get("limit_point"),
        )
        blocked.add(calc_problem_hash(spec))
    for item in data.get("refutable_inequalities", []) + data.get("value_pairs", []):
        spec = CalcProblemSpec(
            task="TASK_INEQ",
            domain=item["domain"],
            relation=item["relation"],
            lhs_tokens=tuple(item["lhs_tokens"]),
            rhs_tokens=tuple(item["rhs_tokens"]),
        )
        blocked.add(calc_problem_hash(spec))
    return blocked


def _rand_atom(rng: random.Random, var_tok: str = "VAR_X", allow_const: bool = True) -> list[str]:
    if allow_const and rng.random() < 0.35:
        return [rng.choice(["C_1", "C_2", "C_3", "C_4", "C_5", "C_HALF"])]
    return [var_tok]


def _make_calc1_problem(rng: random.Random) -> CalcProblemSpec:
    c = rng.choice(["C_1", "C_2", "C_3", "C_4", "C_5"])
    kind = rng.choice(["poly_diff", "prod_diff", "quot_diff", "chain_diff", "trig_diff", "lim_lhop"])
    if kind == "poly_diff":
        exp = rng.choice(["C_2", "C_3", "C_4", "C_5"])
        flat = ["ADD", "MUL", c, "POW", "VAR_X", exp, "MUL", "C_2", "VAR_X"]
        return CalcProblemSpec(
            task="TASK_DIFF",
            domain="DOM_REAL",
            level="calc1",
            lhs_tokens=tuple(flat),
            tactics=("TAC_SUM_RULE", "TAC_POWER_RULE", "TAC_CLOSE_EXACT"),
        )
    if kind == "prod_diff":
        fn = rng.choice(["SIN", "COS", "EXP"])
        return CalcProblemSpec(
            task="TASK_DIFF",
            domain="DOM_REAL",
            level="calc1",
            lhs_tokens=("MUL", "POW", "VAR_X", c, fn, "VAR_X"),
            tactics=("TAC_PRODUCT_RULE", "TAC_TRIG_RULE" if fn in {"SIN", "COS"} else "TAC_EXP_LN_RULE", "TAC_CLOSE_EXACT"),
        )
    if kind == "quot_diff":
        fn = rng.choice(["SIN", "COS", "EXP"])
        return CalcProblemSpec(
            task="TASK_DIFF",
            domain="DOM_REAL",
            level="calc1",
            lhs_tokens=("DIV", fn, "VAR_X", "ADD", "SQ", "VAR_X", c),
            tactics=("TAC_QUOTIENT_RULE", "TAC_TRIG_RULE" if fn in {"SIN", "COS"} else "TAC_EXP_LN_RULE", "TAC_CLOSE_EXACT"),
        )
    if kind == "chain_diff":
        fn = rng.choice(["SIN", "COS", "EXP", "ARCTAN"])
        inner = ("MUL", c, "SQ", "VAR_X") if rng.random() < 0.5 else ("ADD", "MUL", c, "VAR_X", "C_1")
        return CalcProblemSpec(
            task="TASK_DIFF",
            domain="DOM_REAL",
            level="calc1",
            lhs_tokens=(fn, *inner),
            tactics=("TAC_CHAIN_RULE", "TAC_TRIG_RULE" if fn in {"SIN", "COS", "ARCTAN"} else "TAC_EXP_LN_RULE", "TAC_CLOSE_EXACT"),
        )
    if kind == "trig_diff":
        fn = rng.choice(["SIN", "COS", "TAN"])
        return CalcProblemSpec(
            task="TASK_DIFF",
            domain="DOM_REAL",
            level="calc1",
            lhs_tokens=(fn, "MUL", c, "VAR_X"),
            tactics=("TAC_TRIG_RULE", "TAC_CHAIN_RULE", "TAC_CLOSE_EXACT"),
        )
    # L'Hopital limit at 0
    if rng.random() < 0.5:
        lhs_t = ("DIV", "SIN", "MUL", c, "VAR_X", "VAR_X")
    else:
        lhs_t = ("DIV", "SUB", "EXP", "MUL", c, "VAR_X", "C_1", "VAR_X")
    return CalcProblemSpec(
        task="TASK_LIM",
        domain="DOM_REAL",
        level="calc1",
        lhs_tokens=lhs_t,
        limit_point="0",
        tactics=("TAC_LHOPITAL", "TAC_CLOSE_EXACT"),
    )


def _make_calc2_problem(rng: random.Random) -> CalcProblemSpec:
    c = rng.choice(["C_1", "C_2", "C_3", "C_4"])
    kind = rng.choice(["usub", "ibp", "defint", "taylor"])
    if kind == "usub":
        fn = rng.choice(["SIN", "COS", "EXP"])
        return CalcProblemSpec(
            task="TASK_INT",
            domain="DOM_REAL",
            level="calc2",
            lhs_tokens=("MUL", "VAR_X", fn, "MUL", c, "SQ", "VAR_X"),
            tactics=("TAC_USUB", "TAC_TRIG_RULE" if fn in {"SIN", "COS"} else "TAC_EXP_LN_RULE", "TAC_CLOSE_EXACT"),
        )
    if kind == "ibp":
        fn = rng.choice(["SIN", "COS", "EXP"])
        return CalcProblemSpec(
            task="TASK_INT",
            domain="DOM_REAL",
            level="calc2",
            lhs_tokens=("MUL", "MUL", c, "VAR_X", fn, "VAR_X"),
            tactics=("TAC_IBP", "TAC_CLOSE_EXACT"),
        )
    if kind == "defint":
        exp = rng.choice(["C_1", "C_2", "C_3"])
        hi = rng.choice(["1", "2", "3"])
        return CalcProblemSpec(
            task="TASK_DEFINT",
            domain="DOM_NONNEG",
            level="calc2",
            lhs_tokens=("MUL", c, "POW", "VAR_X", exp),
            bounds=("0", hi),
            tactics=("TAC_POWER_RULE", "TAC_FTC", "TAC_CLOSE_EXACT"),
        )
    fn = rng.choice(["SIN", "COS", "EXP", "ARCTAN"])
    return CalcProblemSpec(
        task="TASK_SERIES",
        domain="DOM_REAL",
        level="calc2",
        lhs_tokens=(fn, "MUL", c, "VAR_X"),
        tactics=("TAC_TAYLOR_EXP", "TAC_CLOSE_EXACT"),
    )


def _make_calc3_problem(rng: random.Random) -> CalcProblemSpec:
    c = rng.choice(["C_1", "C_2", "C_3", "C_4"])
    v_target = rng.choice(["VAR_X", "VAR_Y"])
    other = "VAR_Y" if v_target == "VAR_X" else "VAR_X"
    kind = rng.choice(["poly_partial", "exp_partial", "trig_partial"])
    if kind == "poly_partial":
        lhs_t = ("ADD", "MUL", "POW", "VAR_X", c, "SQ", "VAR_Y", "MUL", "C_2", other)
    elif kind == "exp_partial":
        lhs_t = ("MUL", "EXP", "MUL", c, "VAR_X", "SQ", "VAR_Y")
    else:
        lhs_t = ("MUL", "SIN", "MUL", c, "VAR_X", "COS", "VAR_Y")
    return CalcProblemSpec(
        task="TASK_PARTIAL",
        domain="DOM_REAL",
        level="calc3",
        var_tok=v_target,
        lhs_tokens=lhs_t,
        tactics=("TAC_PARTIAL_RULE", "TAC_CLOSE_EXACT"),
    )


def _make_true_ineq_templates() -> list[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    """Guaranteed true real/calculus inequalities for balanced contrastive value calibration."""
    return [
        ("DOM_REAL", ("ADD", "C_1", "MUL", "C_2", "VAR_X"), ("EXP", "MUL", "C_2", "VAR_X")),
        ("DOM_REAL", ("ADD", "C_1", "MUL", "C_3", "VAR_X"), ("EXP", "MUL", "C_3", "VAR_X")),
        ("DOM_REAL", ("ADD", "C_1", "MUL", "C_HALF", "VAR_X"), ("EXP", "MUL", "C_HALF", "VAR_X")),
        ("DOM_POS", ("LN", "MUL", "C_2", "VAR_X"), ("SUB", "MUL", "C_2", "VAR_X", "C_1")),
        ("DOM_POS", ("LN", "MUL", "C_3", "VAR_X"), ("SUB", "MUL", "C_3", "VAR_X", "C_1")),
        ("DOM_NONNEG", ("SIN", "MUL", "C_2", "VAR_X"), ("MUL", "C_2", "VAR_X")),
        ("DOM_NONNEG", ("SIN", "MUL", "C_3", "VAR_X"), ("MUL", "C_3", "VAR_X")),
        ("DOM_REAL", ("SQ", "SIN", "VAR_X"), ("C_1",)),
        ("DOM_REAL", ("SQ", "COS", "VAR_X"), ("C_1",)),
        ("DOM_REAL", ("ABS", "SIN", "MUL", "C_2", "VAR_X"), ("C_1",)),
        ("DOM_REAL", ("ABS", "SIN", "MUL", "C_3", "VAR_X"), ("C_1",)),
        ("DOM_REAL", ("ABS", "COS", "MUL", "C_2", "VAR_X"), ("C_1",)),
        ("DOM_REAL", ("C_0",), ("ADD", "SQ", "VAR_X", "C_1")),
        ("DOM_REAL", ("C_0",), ("ADD", "SQ", "VAR_X", "C_2")),
        ("DOM_REAL", ("C_0",), ("ADD", "SQ", "VAR_X", "C_3")),
        ("DOM_REAL", ("C_0",), ("ADD", "SQ", "VAR_X", "C_4")),
        ("DOM_POS", ("C_2",), ("ADD", "MUL", "C_2", "VAR_X", "INV", "MUL", "C_2", "VAR_X")),
        ("DOM_POS", ("C_2",), ("ADD", "MUL", "C_3", "VAR_X", "INV", "MUL", "C_3", "VAR_X")),
        ("DOM_REAL", ("C_NEG1",), ("COS", "MUL", "C_2", "VAR_X")),
        ("DOM_REAL", ("C_NEG1",), ("COS", "MUL", "C_3", "VAR_X")),
        ("DOM_REAL", ("C_0",), ("SQ", "SUB", "VAR_X", "C_1")),
        ("DOM_REAL", ("C_0",), ("SQ", "SUB", "VAR_X", "C_2")),
        ("DOM_REAL", ("C_0",), ("SQ", "SUB", "VAR_X", "C_3")),
        ("DOM_REAL", ("MUL", "C_2", "VAR_X"), ("ADD", "SQ", "VAR_X", "C_1")),
        ("DOM_REAL", ("MUL", "C_4", "VAR_X"), ("ADD", "SQ", "VAR_X", "C_4")),
        ("DOM_NONNEG", ("C_0",), ("MUL", "VAR_X", "EXP", "VAR_X")),
        ("DOM_REAL", ("C_0",), ("EXP", "MUL", "C_2", "VAR_X")),
        ("DOM_REAL", ("C_0",), ("EXP", "NEG", "VAR_X")),
    ]


def _make_false_ineq_templates() -> list[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    """Refutable real/calculus inequalities verified by 50-digit mpmath."""
    return [
        ("DOM_REAL", ("EXP", "MUL", "C_2", "VAR_X"), ("ADD", "C_1", "MUL", "C_2", "VAR_X")),
        ("DOM_REAL", ("EXP", "MUL", "C_3", "VAR_X"), ("ADD", "C_1", "MUL", "C_3", "VAR_X")),
        ("DOM_POS", ("MUL", "C_2", "VAR_X"), ("LN", "MUL", "C_2", "VAR_X")),
        ("DOM_REAL", ("POW", "VAR_X", "C_3"), ("SQ", "VAR_X")),
        ("DOM_REAL", ("POW", "VAR_X", "C_4"), ("C_5",)),
        ("DOM_REAL", ("SQ", "VAR_X"), ("MUL", "C_2", "VAR_X")),
        ("DOM_REAL", ("SQ", "VAR_X"), ("MUL", "C_3", "VAR_X")),
        ("DOM_REAL", ("SQ", "VAR_X"), ("MUL", "C_4", "VAR_X")),
        ("DOM_POS", ("LN", "VAR_X"), ("C_0",)),
        ("DOM_POS", ("INV", "VAR_X"), ("C_HALF",)),
        ("DOM_REAL", ("SIN", "VAR_X"), ("C_0",)),
        ("DOM_REAL", ("COS", "MUL", "C_2", "VAR_X"), ("C_HALF",)),
        ("DOM_REAL", ("ABS", "VAR_X"), ("C_2",)),
        ("DOM_REAL", ("ABS", "VAR_X"), ("C_4",)),
        ("DOM_POS", ("VAR_X",), ("SQRT", "VAR_X")),
        ("DOM_POS", ("SQ", "VAR_X"), ("VAR_X",)),
        ("DOM_REAL", ("ADD", "SQ", "VAR_X", "C_1"), ("C_3",)),
        ("DOM_REAL", ("EXP", "VAR_X"), ("C_5",)),
        ("DOM_PI", ("C_1",), ("SIN", "VAR_X")),
        ("DOM_REAL", ("MUL", "C_2", "VAR_X"), ("VAR_X",)),
        ("DOM_POS", ("ADD", "VAR_X", "INV", "VAR_X"), ("C_4",)),
        ("DOM_REAL", ("SQ", "SUB", "VAR_X", "C_1"), ("C_2",)),
        ("DOM_REAL", ("SQ", "SUB", "VAR_X", "C_2"), ("C_3",)),
        ("DOM_NONNEG", ("SIN", "VAR_X"), ("C_HALF",)),
    ]


def build_leibniz_training_corpus(
    *,
    seed: int = 42,
    bench_path: str | Path = "benchmarks/leibniz_bench_v1.json",
    n_calc1: int = 600,
    n_calc2: int = 400,
    n_calc3: int = 300,
    n_ineq_pairs: int = 400,
) -> dict[str, Any]:
    """Build leak-free Calc 1-3 LM/tactic corpus with strict 50/50 contrastive value pairs."""
    rng = random.Random(seed)
    vocab = load_leibniz_vocab()
    blocked = _load_bench_hashes(bench_path)

    lm_samples: list[list[int]] = []
    tactic_samples: list[tuple[list[int], int, float]] = []
    seen_hashes: set[str] = set()

    def _add_spec(spec: CalcProblemSpec) -> None:
        h = calc_problem_hash(spec)
        if h in blocked:
            return
        lm_samples.append(encode_calc_problem(spec, mode="MODE_SOLVE", include_tactics=True, vocab=vocab))
        # Build multi-step state->tactic supervision across every tactic step
        cur_ids = encode_calc_problem(spec, mode="MODE_PROVE", include_tactics=False, vocab=vocab)
        for tac in spec.tactics:
            if tac not in LEIBNIZ_TACTIC_TO_IDX:
                continue
            tactic_samples.append((list(cur_ids), LEIBNIZ_TACTIC_TO_IDX[tac], 1.0))
            tac_id = int(vocab["tokens"][tac]["id"])
            if len(cur_ids) < 126:
                cur_ids = cur_ids[:-1] + [tac_id, cur_ids[-1]]
        seen_hashes.add(h)

    for _ in range(n_calc1):
        _add_spec(_make_calc1_problem(rng))
    for _ in range(n_calc2):
        _add_spec(_make_calc2_problem(rng))
    for _ in range(n_calc3):
        _add_spec(_make_calc3_problem(rng))

    # Strict 50/50 balanced true (+1.0) vs 50-digit-refuted false (-1.0) pairs in uniform MODE_PROVE
    true_bank = _make_true_ineq_templates()
    false_bank = _make_false_ineq_templates()
    half = max(1, n_ineq_pairs // 2)

    verified_true: list[CalcProblemSpec] = []
    for dom, lhs_t, rhs_t in true_bank:
        spec = CalcProblemSpec(task="TASK_INEQ", domain=dom, relation="LEQ", lhs_tokens=lhs_t, rhs_tokens=rhs_t)
        if calc_problem_hash(spec) in blocked:
            continue
        if not refute_real_inequality(lhs_t, rhs_t, relation="LEQ", domain=dom, seed=seed).refuted:
            verified_true.append(spec)

    verified_false: list[CalcProblemSpec] = []
    for dom, lhs_t, rhs_t in false_bank:
        spec = CalcProblemSpec(task="TASK_INEQ", domain=dom, relation="LEQ", lhs_tokens=lhs_t, rhs_tokens=rhs_t)
        if calc_problem_hash(spec) in blocked:
            continue
        if refute_real_inequality(lhs_t, rhs_t, relation="LEQ", domain=dom, seed=seed).refuted:
            verified_false.append(spec)

    value_samples: list[tuple[list[int], float]] = []
    for _ in range(half):
        t_spec = rng.choice(verified_true)
        f_spec = rng.choice(verified_false)
        value_samples.append((encode_calc_problem(t_spec, mode="MODE_PROVE", vocab=vocab), 1.0))
        value_samples.append((encode_calc_problem(f_spec, mode="MODE_PROVE", vocab=vocab), -1.0))

    rng.shuffle(value_samples)
    rng.shuffle(tactic_samples)
    rng.shuffle(lm_samples)

    return {
        "lm_samples": lm_samples,
        "tactic_samples": tactic_samples,
        "value_samples": value_samples,
        "stats": {
            "lm_samples": len(lm_samples),
            "tactic_samples": len(tactic_samples),
            "value_samples": len(value_samples),
            "value_pos": sum(1 for _, v in value_samples if v > 0),
            "value_neg": sum(1 for _, v in value_samples if v < 0),
            "unique_specs": len(seen_hashes),
            "blocked_bench_hashes": len(blocked),
        },
    }
