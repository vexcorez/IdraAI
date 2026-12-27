"""Calculus DSL AST, prefix tokenizer, SymPy/LaTeX converter, and grammar-masked sampler."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import sympy
import torch
import torch.nn.functional as F

from src.dsl.ast_nodes import DSLParseError

_DEFAULT_LEIBNIZ_VOCAB = Path(__file__).resolve().parents[2] / "configs" / "leibniz_vocab.json"

LEIBNIZ_TACTICS: tuple[str, ...] = (
    "TAC_POWER_RULE",
    "TAC_CONST_RULE",
    "TAC_SUM_RULE",
    "TAC_PRODUCT_RULE",
    "TAC_QUOTIENT_RULE",
    "TAC_CHAIN_RULE",
    "TAC_TRIG_RULE",
    "TAC_EXP_LN_RULE",
    "TAC_USUB",
    "TAC_IBP",
    "TAC_FTC",
    "TAC_LHOPITAL",
    "TAC_TAYLOR_EXP",
    "TAC_PARTIAL_RULE",
    "TAC_AM_GM",
    "TAC_CLOSE_EXACT",
)

LEIBNIZ_TACTIC_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(LEIBNIZ_TACTICS)}


@dataclass(frozen=True)
class CalcExpr:
    """Immutable prefix AST node for Calculus & Real Analysis expressions."""

    token: str
    children: tuple[CalcExpr, ...] = ()

    def to_prefix_tokens(self) -> list[str]:
        out = [self.token]
        for child in self.children:
            out.extend(child.to_prefix_tokens())
        return out

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)


@dataclass(frozen=True)
class CalcProblemSpec:
    """Structured Leibniz problem specification across Calc 1, Calc 2, Calc 3, and inequalities."""

    task: str
    domain: str
    lhs_tokens: tuple[str, ...]
    rhs_tokens: tuple[str, ...] = ()
    relation: str = "EQ"
    var_tok: str = "VAR_X"
    level: str = "calc1"
    prompt_text: str = ""
    tactics: tuple[str, ...] = field(default_factory=tuple)
    bounds: tuple[str, str] | None = None
    limit_point: str | None = None
    problem_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "task": self.task,
            "domain": self.domain,
            "relation": self.relation,
            "var_tok": self.var_tok,
            "level": self.level,
            "lhs_tokens": list(self.lhs_tokens),
            "rhs_tokens": list(self.rhs_tokens),
            "bounds": list(self.bounds) if self.bounds else None,
            "limit_point": self.limit_point,
            "prompt_text": self.prompt_text,
            "tactics": list(self.tactics),
        }


@lru_cache(maxsize=4)
def load_leibniz_vocab(vocab_path: Path | str | None = None) -> dict[str, Any]:
    """Load and cache the 70-token Leibniz Calculus DSL vocabulary."""
    path = Path(vocab_path) if vocab_path is not None else _DEFAULT_LEIBNIZ_VOCAB
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return data


def get_id_to_token(vocab: dict[str, Any] | None = None) -> dict[int, str]:
    v = vocab or load_leibniz_vocab()
    return {int(meta["id"]): tok for tok, meta in v["tokens"].items()}


def parse_calc_prefix(tokens: Sequence[str], vocab: dict[str, Any] | None = None) -> CalcExpr:
    """Parse a prefix token list into a validated CalcExpr AST."""
    if not tokens:
        raise DSLParseError("Empty calculus token sequence.")
    v = vocab or load_leibniz_vocab()
    meta_map = v["tokens"]
    idx = 0

    def _parse() -> CalcExpr:
        nonlocal idx
        if idx >= len(tokens):
            raise DSLParseError("Unexpected end of calculus prefix sequence.")
        tok = tokens[idx]
        idx += 1
        if tok not in meta_map:
            raise DSLParseError(f"Unknown Leibniz token: {tok!r}")
        meta = meta_map[tok]
        if meta["category"] not in {"var", "const", "unary_op", "binary_op"}:
            raise DSLParseError(f"Invalid expression token {tok!r} (category={meta['category']}).")
        arity = int(meta["arity"])
        children = tuple(_parse() for _ in range(arity))
        return CalcExpr(token=tok, children=children)

    expr = _parse()
    if idx != len(tokens):
        raise DSLParseError(f"Extra trailing calculus tokens: {list(tokens[idx:])}")
    return expr


def _sym_for_var(var_tok: str, domain: str) -> sympy.Symbol:
    name = {"VAR_X": "x", "VAR_Y": "y", "VAR_Z": "z", "VAR_T": "t"}.get(var_tok, "x")
    if domain in {"DOM_POS", "DOM_UNIT", "DOM_PI"}:
        return sympy.Symbol(name, real=True, positive=True)
    if domain == "DOM_NONNEG":
        return sympy.Symbol(name, real=True, nonnegative=True)
    return sympy.Symbol(name, real=True)


def calc_expr_to_sympy(
    expr: CalcExpr | Sequence[str],
    domain: str = "DOM_REAL",
    *,
    vocab: dict[str, Any] | None = None,
) -> sympy.Expr:
    """Convert a CalcExpr AST (or prefix tokens) into a real-domain SymPy expression."""
    node = expr if isinstance(expr, CalcExpr) else parse_calc_prefix(expr, vocab=vocab)

    def _conv(n: CalcExpr) -> sympy.Expr:
        t = n.token
        if t.startswith("VAR_"):
            return _sym_for_var(t, domain)
        const_map: dict[str, sympy.Expr] = {
            "C_0": sympy.Integer(0),
            "C_1": sympy.Integer(1),
            "C_2": sympy.Integer(2),
            "C_3": sympy.Integer(3),
            "C_4": sympy.Integer(4),
            "C_5": sympy.Integer(5),
            "C_HALF": sympy.Rational(1, 2),
            "C_NEG1": sympy.Integer(-1),
            "C_PI": sympy.pi,
            "C_E": sympy.E,
            "C_INF": sympy.oo,
        }
        if t in const_map:
            return const_map[t]
        if t == "NEG":
            return -_conv(n.children[0])
        if t == "INV":
            return sympy.Integer(1) / _conv(n.children[0])
        if t == "SQ":
            return _conv(n.children[0]) ** 2
        if t == "SQRT":
            return sympy.sqrt(_conv(n.children[0]))
        if t == "SIN":
            return sympy.sin(_conv(n.children[0]))
        if t == "COS":
            return sympy.cos(_conv(n.children[0]))
        if t == "TAN":
            return sympy.tan(_conv(n.children[0]))
        if t == "EXP":
            return sympy.exp(_conv(n.children[0]))
        if t == "LN":
            return sympy.log(_conv(n.children[0]))
        if t == "ABS":
            return sympy.Abs(_conv(n.children[0]))
        if t == "ARCTAN":
            return sympy.atan(_conv(n.children[0]))
        if t == "ADD":
            return _conv(n.children[0]) + _conv(n.children[1])
        if t == "SUB":
            return _conv(n.children[0]) - _conv(n.children[1])
        if t == "MUL":
            return _conv(n.children[0]) * _conv(n.children[1])
        if t == "DIV":
            return _conv(n.children[0]) / _conv(n.children[1])
        if t == "POW":
            return _conv(n.children[0]) ** _conv(n.children[1])
        raise DSLParseError(f"Unsupported CalcExpr token: {t!r}")

    return _conv(node)


def calc_problem_to_latex(spec: CalcProblemSpec) -> str:
    """Render a CalcProblemSpec to crisp LaTeX."""
    vname = {"VAR_X": "x", "VAR_Y": "y", "VAR_Z": "z", "VAR_T": "t"}.get(spec.var_tok, "x")
    lhs = calc_expr_to_sympy(spec.lhs_tokens, spec.domain)
    lhs_tex = sympy.latex(lhs)
    if spec.task == "TASK_DIFF":
        return rf"\frac{{d}}{{d{vname}}}\left({lhs_tex}\right)"
    if spec.task == "TASK_PARTIAL":
        return rf"\frac{{\partial}}{{\partial {vname}}}\left({lhs_tex}\right)"
    if spec.task == "TASK_INT":
        return rf"\int \left({lhs_tex}\right)\,d{vname}"
    if spec.task == "TASK_DEFINT" and spec.bounds:
        a, b = spec.bounds
        return rf"\int_{{{a}}}^{{{b}}} \left({lhs_tex}\right)\,d{vname}"
    if spec.task == "TASK_LIM":
        pt = spec.limit_point or "0"
        return rf"\lim_{{{vname} \to {pt}}} \left({lhs_tex}\right)"
    if spec.task == "TASK_SERIES":
        return rf"\text{{Taylor}}_3\left({lhs_tex}\right)"
    if spec.rhs_tokens:
        rhs = calc_expr_to_sympy(spec.rhs_tokens, spec.domain)
        rel = {"LEQ": r"\le", "LT": "<", "EQ": "="}.get(spec.relation, r"\le")
        return rf"{lhs_tex} {rel} {sympy.latex(rhs)}"
    return lhs_tex


def calc_problem_hash(spec: CalcProblemSpec) -> str:
    """Stable SHA-256 hash for deduplication and train/bench leak blocking."""
    canonical = "|".join(
        [
            spec.task,
            spec.domain,
            spec.var_tok,
            spec.relation,
            " ".join(spec.lhs_tokens),
            " ".join(spec.rhs_tokens),
            ",".join(spec.bounds) if spec.bounds else "",
            spec.limit_point or "",
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def encode_calc_problem(
    spec: CalcProblemSpec,
    *,
    mode: str = "MODE_SOLVE",
    include_tactics: bool = False,
    max_seq_len: int = 128,
    vocab: dict[str, Any] | None = None,
) -> list[int]:
    """Encode a CalcProblemSpec into integer token IDs for CROPTransformer."""
    v = vocab or load_leibniz_vocab()
    tok_map = v["tokens"]
    seq = ["BOS", mode, spec.task, spec.domain, spec.var_tok, "SEP"]
    if spec.rhs_tokens:
        seq.append(spec.relation)
    seq.extend(spec.lhs_tokens)
    if spec.rhs_tokens:
        seq.append("SEP")
        seq.extend(spec.rhs_tokens)
    if include_tactics and spec.tactics:
        seq.append("SEP")
        seq.extend(spec.tactics)
    seq.append("EOS")
    ids = [int(tok_map[t]["id"]) for t in seq[:max_seq_len]]
    return ids


@torch.no_grad()
def generate_grammar_masked_calc_expr(
    model: torch.nn.Module,
    *,
    task: str = "TASK_DIFF",
    domain: str = "DOM_REAL",
    var_tok: str = "VAR_X",
    max_expr_tokens: int = 18,
    temperature: float = 0.9,
    seed: int | None = None,
    vocab: dict[str, Any] | None = None,
) -> list[str]:
    """Autoregressively sample a guaranteed-syntactically-valid prefix calculus expression."""
    v = vocab or load_leibniz_vocab()
    tok_meta = v["tokens"]
    id_to_tok = get_id_to_token(v)
    device = next(model.parameters()).device

    gen = torch.Generator(device=device) if seed is not None else None
    if gen is not None and seed is not None:
        gen.manual_seed(seed)

    atom_ids = [
        int(meta["id"])
        for tok, meta in tok_meta.items()
        if meta["category"] in {"var", "const"} and tok != "C_INF"
    ]
    unary_ids = [int(meta["id"]) for meta in tok_meta.values() if meta["category"] == "unary_op"]
    binary_ids = [int(meta["id"]) for meta in tok_meta.values() if meta["category"] == "binary_op"]
    var_id = int(tok_meta[var_tok]["id"])
    eos_id = int(tok_meta["EOS"]["id"])

    prefix = ["BOS", "MODE_CONJECTURE", task, domain, var_tok, "SEP"]
    seq_ids = [int(tok_meta[t]["id"]) for t in prefix]
    generated: list[str] = []
    open_slots = 1

    was_training = model.training
    model.eval()
    try:
        for _ in range(max_expr_tokens):
            if open_slots == 0:
                break
            inp = torch.tensor([seq_ids], dtype=torch.long, device=device)
            out = model(inp)
            logits = out.lm_logits[0, -1].float() / max(temperature, 0.1)

            remaining = max_expr_tokens - len(generated)
            allowed: list[int] = list(atom_ids)
            if remaining >= open_slots + 1:
                allowed.extend(unary_ids)
            if remaining >= open_slots + 2:
                allowed.extend(binary_ids)
            if len(generated) < 2 and remaining >= open_slots + 2:
                # Encourage non-constant expressions at start
                allowed = [i for i in allowed if i in unary_ids or i in binary_ids or i == var_id] or allowed

            mask = torch.full_like(logits, float("-inf"))
            mask[allowed] = 0.0
            probs = F.softmax(logits + mask, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            tok = id_to_tok[next_id]
            generated.append(tok)
            seq_ids.append(next_id)
            open_slots = open_slots - 1 + int(tok_meta[tok]["arity"])

        while open_slots > 0:
            generated.append(var_tok)
            seq_ids.append(var_id)
            open_slots -= 1

        seq_ids.append(eos_id)
        return generated
    finally:
        if was_training:
            model.train()
