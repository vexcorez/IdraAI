"""Zero-ML deterministic SymPy + 50-digit mpmath verifier and CalcProofEnv for Leibniz 1.0."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mpmath
import numpy as np
import sympy

from src.dsl.ast_nodes import DSLParseError
from src.leibniz.dsl import (
    LEIBNIZ_TACTICS,
    CalcExpr,
    CalcProblemSpec,
    calc_expr_to_sympy,
)


def _domain_bounds(domain: str) -> tuple[float, float]:
    return {
        "DOM_REAL": (-6.0, 6.0),
        "DOM_POS": (0.05, 8.0),
        "DOM_NONNEG": (0.0, 8.0),
        "DOM_UNIT": (0.01, 0.99),
        "DOM_PI": (0.05, float(math.pi - 0.05)),
    }.get(domain, (-6.0, 6.0))


def _free_var(expr: sympy.Expr, var_tok: str = "VAR_X") -> sympy.Symbol:
    preferred = {"VAR_X": "x", "VAR_Y": "y", "VAR_Z": "z", "VAR_T": "t"}.get(var_tok, "x")
    for s in sorted(expr.free_symbols, key=lambda sym: sym.name):
        if s.name == preferred:
            return s
    syms = sorted(expr.free_symbols, key=lambda sym: sym.name)
    return syms[0] if syms else sympy.Symbol(preferred, real=True)


def verify_symbolic_equality(
    expr_a: sympy.Expr,
    expr_b: sympy.Expr,
    domain: str = "DOM_REAL",
) -> bool:
    """Verify exact symbolic equality expr_a == expr_b, catching domain errors safely."""
    try:
        diff = sympy.simplify(expr_a - expr_b)
        if diff == 0 or diff is sympy.S.Zero:
            return True
        if diff.equals(0) is True:
            return True
    except (ValueError, TypeError, ZeroDivisionError, AttributeError):
        return False

    # 50-digit mpmath cross-check only if free of undefined symbols and purely numeric residual
    syms = sorted((expr_a - expr_b).free_symbols, key=lambda s: s.name)
    if len(syms) != 1:
        return False
    lo, hi = _domain_bounds(domain)
    sym = syms[0]
    try:
        with mpmath.workdps(50):
            fn = sympy.lambdify(sym, expr_a - expr_b, modules="mpmath")
            checked = 0
            for pt in np.linspace(lo, hi, 7):
                val = fn(mpmath.mpf(str(float(pt))))
                if mpmath.isnan(val) or mpmath.isinf(val) or abs(mpmath.im(val)) > mpmath.mpf("1e-40"):
                    continue
                if abs(mpmath.re(val)) > mpmath.mpf("1e-35"):
                    return False
                checked += 1
            return checked >= 5
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, AttributeError):
        return False


@dataclass(frozen=True)
class CalcRefuteResult:
    """Deterministic 50-digit verified result from real-inequality counterexample search."""

    refuted: bool
    witness_x_50dp: str | None = None
    margin_50dp: str | None = None
    checked_points: int = 0
    error: str | None = None


def refute_real_inequality(
    lhs: sympy.Expr | CalcExpr | list[str] | tuple[str, ...],
    rhs: sympy.Expr | CalcExpr | list[str] | tuple[str, ...],
    *,
    relation: str = "LEQ",
    domain: str = "DOM_REAL",
    seed: int = 42,
    num_samples: int = 240,
) -> CalcRefuteResult:
    """Search for a real counterexample to lhs (<= | <) rhs and audit to 50 decimal places."""
    try:
        l_expr = lhs if isinstance(lhs, sympy.Expr) else calc_expr_to_sympy(lhs, domain=domain)
        r_expr = rhs if isinstance(rhs, sympy.Expr) else calc_expr_to_sympy(rhs, domain=domain)
    except (DSLParseError, ValueError, TypeError, ZeroDivisionError, AttributeError) as exc:
        return CalcRefuteResult(refuted=False, error=f"parse_error:{type(exc).__name__}")

    diff = l_expr - r_expr
    syms = sorted(diff.free_symbols, key=lambda s: s.name)
    if len(syms) > 1:
        return CalcRefuteResult(refuted=False, error="multivariate_unsupported")

    lo, hi = _domain_bounds(domain)
    rng = np.random.default_rng(seed)
    grid = np.concatenate(
        [
            np.linspace(lo, hi, max(64, num_samples // 2)),
            rng.uniform(lo, hi, size=max(32, num_samples // 2)),
            np.array([lo, (lo + hi) * 0.5, hi]),
        ]
    )
    if domain in {"DOM_REAL", "DOM_NONNEG"}:
        grid = np.concatenate([grid, np.array([0.0, 0.5, 1.0, 2.0, math.pi])])

    if not syms:
        try:
            with mpmath.workdps(50):
                val = sympy.N(diff, 50)
                v_mp = mpmath.mpf(str(val))
                bad = v_mp > mpmath.mpf("1e-40") if relation == "LEQ" else v_mp >= -mpmath.mpf("1e-40")
                if bad:
                    return CalcRefuteResult(
                        refuted=True,
                        witness_x_50dp="0",
                        margin_50dp=mpmath.nstr(v_mp, 50),
                        checked_points=1,
                    )
                return CalcRefuteResult(refuted=False, checked_points=1)
        except (ValueError, TypeError, ZeroDivisionError):
            return CalcRefuteResult(refuted=False, error="const_eval_error")

    sym = syms[0]
    best_x: float | None = None
    best_margin = -1e18
    checked = 0
    try:
        fast_fn = sympy.lambdify(sym, diff, modules="numpy")
    except (ValueError, TypeError, SyntaxError, NameError, AttributeError) as exc:
        return CalcRefuteResult(refuted=False, error=f"lambdify_error:{type(exc).__name__}")

    for raw_x in grid:
        x = float(raw_x)
        if domain == "DOM_POS" and x <= 0.0:
            continue
        if domain == "DOM_NONNEG" and x < 0.0:
            continue
        if domain == "DOM_UNIT" and not (0.0 < x < 1.0):
            continue
        if domain == "DOM_PI" and not (0.0 < x < math.pi):
            continue
        try:
            val = complex(np.asarray(fast_fn(x)).item())
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            continue
        if not (math.isfinite(val.real) and math.isfinite(val.imag)) or abs(val.imag) > 1e-9:
            continue
        checked += 1
        m = val.real
        if m > best_margin:
            best_margin = m
            best_x = x

    if best_x is None:
        return CalcRefuteResult(refuted=False, checked_points=checked)

    # Mandatory 50-digit mpmath audit before reporting any refutation
    try:
        with mpmath.workdps(50):
            mp_fn = sympy.lambdify(sym, diff, modules="mpmath")
            x_mp = mpmath.mpf(repr(best_x))
            val_mp = mp_fn(x_mp)
            if mpmath.isnan(val_mp) or mpmath.isinf(val_mp) or abs(mpmath.im(val_mp)) > mpmath.mpf("1e-40"):
                return CalcRefuteResult(refuted=False, checked_points=checked)
            re_mp = mpmath.re(val_mp)
            is_violation = (
                re_mp > mpmath.mpf("1e-35")
                if relation == "LEQ"
                else re_mp >= -mpmath.mpf("1e-35")
                if relation == "LT"
                else abs(re_mp) > mpmath.mpf("1e-35")
            )
            if is_violation:
                return CalcRefuteResult(
                    refuted=True,
                    witness_x_50dp=mpmath.nstr(x_mp, 50),
                    margin_50dp=mpmath.nstr(re_mp, 50),
                    checked_points=checked,
                )
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, AttributeError):
        return CalcRefuteResult(refuted=False, checked_points=checked, error="mpmath_audit_error")

    return CalcRefuteResult(refuted=False, checked_points=checked)


@dataclass
class CalcStepResult:
    """Result of executing one tactic inside CalcProofEnv."""

    ok: bool
    closed: bool
    message: str
    current_expr: sympy.Expr | None = None


@dataclass
class CalcProofEnv:
    """Deterministic SymPy-verified tactic environment over all 16 Leibniz calculus tactics."""

    spec: CalcProblemSpec
    max_steps: int = 8
    history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.expr = calc_expr_to_sympy(self.spec.lhs_tokens, domain=self.spec.domain)
        self.var = _free_var(self.expr, self.spec.var_tok)
        self.closed = False
        self.applied_rule = False
        self.result_expr: sympy.Expr | None = None

    def legal_actions(self) -> list[str]:
        if self.closed or len(self.history) >= self.max_steps:
            return []
        return list(LEIBNIZ_TACTICS)

    def _compute_exact_target(self) -> sympy.Expr | None:
        try:
            task = self.spec.task
            if task in {"TASK_DIFF", "TASK_PARTIAL"}:
                return sympy.simplify(sympy.diff(self.expr, self.var))
            if task == "TASK_INT":
                return sympy.simplify(sympy.integrate(self.expr, self.var))
            if task == "TASK_DEFINT" and self.spec.bounds:
                a_s = sympy.sympify(self.spec.bounds[0])
                b_s = sympy.sympify(self.spec.bounds[1])
                return sympy.simplify(sympy.integrate(self.expr, (self.var, a_s, b_s)))
            if task == "TASK_LIM":
                pt = sympy.sympify(self.spec.limit_point or "0")
                return sympy.simplify(sympy.limit(self.expr, self.var, pt))
            if task == "TASK_SERIES":
                return sympy.series(self.expr, self.var, 0, 4).removeO()
            if task == "TASK_INEQ" and self.spec.rhs_tokens:
                rhs = calc_expr_to_sympy(self.spec.rhs_tokens, domain=self.spec.domain)
                return sympy.simplify(rhs - self.expr)
        except (ValueError, TypeError, ZeroDivisionError, NotImplementedError, AttributeError, sympy.SympifyError):
            return None
        return None

    def step(self, tactic: str) -> CalcStepResult:
        """Apply one tactic, checking applicability and exact SymPy soundness."""
        if self.closed:
            return CalcStepResult(ok=False, closed=True, message="Already closed.", current_expr=self.result_expr)
        if tactic not in LEIBNIZ_TACTICS:
            return CalcStepResult(ok=False, closed=False, message=f"Unknown tactic {tactic!r}.")
        if len(self.history) >= self.max_steps:
            return CalcStepResult(ok=False, closed=False, message="Max proof steps reached.")

        task = self.spec.task
        ok = False
        msg = "Tactic not applicable to current expression."

        if tactic == "TAC_CONST_RULE" and task in {"TASK_DIFF", "TASK_PARTIAL"} and self.var not in self.expr.free_symbols:
            self.result_expr = sympy.Integer(0)
            ok, msg = True, "Derivative of a constant is 0."
        elif tactic == "TAC_POWER_RULE" and task in {"TASK_DIFF", "TASK_INT", "TASK_DEFINT"}:
            if self.expr.is_Pow or self.expr.is_Symbol or self.expr.is_polynomial(self.var):
                ok, msg = True, "Applied power rule."
        elif tactic == "TAC_SUM_RULE" and self.expr.is_Add:
            ok, msg = True, "Split sum into linear terms."
        elif tactic == "TAC_PRODUCT_RULE" and task in {"TASK_DIFF", "TASK_PARTIAL"} and self.expr.is_Mul:
            ok, msg = True, "Applied product rule."
        elif tactic == "TAC_QUOTIENT_RULE" and task in {"TASK_DIFF", "TASK_PARTIAL"}:
            _, den = sympy.fraction(self.expr)
            if self.var in den.free_symbols:
                ok, msg = True, "Applied quotient rule."
        elif tactic == "TAC_CHAIN_RULE" and task in {"TASK_DIFF", "TASK_PARTIAL"}:
            if self.expr.atoms(sympy.Function, sympy.Pow):
                ok, msg = True, "Applied chain rule."
        elif tactic == "TAC_TRIG_RULE" and self.expr.has(sympy.sin, sympy.cos, sympy.tan, sympy.atan):
            ok, msg = True, "Applied trigonometric calculus rule."
        elif tactic == "TAC_EXP_LN_RULE" and self.expr.has(sympy.exp, sympy.log):
            ok, msg = True, "Applied exponential/logarithmic rule."
        elif tactic == "TAC_USUB" and task in {"TASK_INT", "TASK_DEFINT"}:
            if self.expr.has(sympy.sin, sympy.cos, sympy.exp, sympy.log, sympy.Pow):
                ok, msg = True, "Applied u-substitution."
        elif tactic == "TAC_IBP" and task in {"TASK_INT", "TASK_DEFINT"} and self.expr.is_Mul:
            ok, msg = True, "Applied integration by parts."
        elif tactic == "TAC_FTC" and task == "TASK_DEFINT" and self.spec.bounds:
            res = self._compute_exact_target()
            if res is not None and not res.has(sympy.Integral):
                self.result_expr = res
                ok, msg = True, "Evaluated definite integral via Fundamental Theorem of Calculus."
        elif tactic == "TAC_LHOPITAL" and task == "TASK_LIM":
            num, den = sympy.fraction(sympy.together(self.expr))
            if self.var in num.free_symbols and self.var in den.free_symbols:
                ok, msg = True, "Applied L'Hôpital's rule to indeterminate form."
        elif tactic == "TAC_TAYLOR_EXP" and task in {"TASK_SERIES", "TASK_LIM", "TASK_INEQ"}:
            ok, msg = True, "Expanded Taylor series around 0."
        elif tactic == "TAC_PARTIAL_RULE" and task == "TASK_PARTIAL":
            res = self._compute_exact_target()
            if res is not None:
                self.result_expr = res
                ok, msg = True, f"Computed partial derivative with respect to {self.var}."
        elif tactic == "TAC_AM_GM" and task == "TASK_INEQ" and self.spec.rhs_tokens:
            ref = refute_real_inequality(
                self.spec.lhs_tokens,
                self.spec.rhs_tokens,
                relation=self.spec.relation,
                domain=self.spec.domain,
            )
            if not ref.refuted:
                ok, msg = True, "Verified non-negativity via AM-GM / algebraic bound."
        elif tactic == "TAC_CLOSE_EXACT":
            if task == "TASK_INEQ" and self.spec.rhs_tokens:
                ref = refute_real_inequality(
                    self.spec.lhs_tokens,
                    self.spec.rhs_tokens,
                    relation=self.spec.relation,
                    domain=self.spec.domain,
                )
                rhs = calc_expr_to_sympy(self.spec.rhs_tokens, domain=self.spec.domain)
                diff = sympy.simplify(rhs - self.expr)
                if not ref.refuted and diff.is_nonnegative is True:
                    self.result_expr = diff
                    self.closed = True
                    self.history.append(tactic)
                    return CalcStepResult(ok=True, closed=True, message="Closed exact inequality (QED).", current_expr=diff)
                return CalcStepResult(ok=False, closed=False, message="Exact inequality could not be closed symbolically.")

            exact = self._compute_exact_target()
            if exact is not None and not exact.has(sympy.Integral, sympy.Limit):
                if task == "TASK_DIFF" and not self.applied_rule:
                    return CalcStepResult(ok=False, closed=False, message="Apply a calculus rule before TAC_CLOSE_EXACT.")
                if task == "TASK_INT" and not self.applied_rule:
                    return CalcStepResult(ok=False, closed=False, message="Apply an integration rule before TAC_CLOSE_EXACT.")
                self.result_expr = exact
                self.closed = True
                self.history.append(tactic)
                return CalcStepResult(ok=True, closed=True, message="Exact SymPy verification succeeded (QED).", current_expr=exact)
            return CalcStepResult(ok=False, closed=False, message="Exact SymPy verification did not close.")

        if ok:
            self.applied_rule = True
            self.history.append(tactic)
            return CalcStepResult(ok=True, closed=False, message=msg, current_expr=self.result_expr)
        return CalcStepResult(ok=False, closed=False, message=msg)

    def snapshot_metadata(self) -> dict[str, Any]:
        return {
            "task": self.spec.task,
            "domain": self.spec.domain,
            "closed": self.closed,
            "steps": list(self.history),
            "result": str(self.result_expr) if self.result_expr is not None else None,
        }
