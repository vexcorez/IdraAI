"""Leibniz 1.0 — CROP Calculus & Real Analysis neuro-symbolic specialist."""

from src.leibniz.dsl import (
    LEIBNIZ_TACTICS,
    CalcExpr,
    CalcProblemSpec,
    calc_expr_to_sympy,
    calc_problem_hash,
    calc_problem_to_latex,
    encode_calc_problem,
    generate_grammar_masked_calc_expr,
    load_leibniz_vocab,
    parse_calc_prefix,
)
from src.leibniz.verifier import (
    CalcProofEnv,
    CalcRefuteResult,
    CalcStepResult,
    refute_real_inequality,
    verify_symbolic_equality,
)

__all__ = [
    "LEIBNIZ_TACTICS",
    "CalcExpr",
    "CalcProblemSpec",
    "CalcProofEnv",
    "CalcRefuteResult",
    "CalcStepResult",
    "calc_expr_to_sympy",
    "calc_problem_hash",
    "calc_problem_to_latex",
    "encode_calc_problem",
    "generate_grammar_masked_calc_expr",
    "load_leibniz_vocab",
    "parse_calc_prefix",
    "refute_real_inequality",
    "verify_symbolic_equality",
]
