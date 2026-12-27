"""Specialist model registry mapping renowned mathematician personas to CROP engines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_ALIASES: dict[str, str] = {
    "crop-20m": "euler-3.2",
    "euler": "euler-3.2",
    "leibniz": "leibniz-1.0",
    "euclid": "euclid-1.0",
}


@dataclass(frozen=True)
class SpecialistModelSpec:
    """Metadata descriptor for one domain-specialist model in the CROP family."""

    key: str
    display_name: str
    tag: str
    domain: str
    description: str
    config_path: str | None = None
    default_weights: str | None = None
    fallback_weights: tuple[str, ...] = ()
    bench_score: float | None = None
    planned: bool = False


REGISTERED_MODELS: tuple[SpecialistModelSpec, ...] = (
    SpecialistModelSpec(
        key="euler-3.2",
        display_name="Euler 3.2",
        tag="Graph Theory",
        domain="graph_theory",
        description="Spectral & extremal graph theory proposer, MCTS prover, and CE-RL counterexample hunter.",
        config_path="configs/model_20m.yaml",
        default_weights="checkpoints/latest.pt",
        fallback_weights=("checkpoints/best_champion.pt", "checkpoints/unified/latest.pt"),
        bench_score=82.33,
    ),
    SpecialistModelSpec(
        key="leibniz-1.0",
        display_name="Leibniz 1.0",
        tag="Calculus",
        domain="calculus",
        description="Calc 1–3 symbolic derivation, integration, limits, series, and real-inequality specialist.",
        config_path="configs/leibniz_20m.yaml",
        default_weights="checkpoints/leibniz_latest.pt",
        fallback_weights=("checkpoints/leibniz/best_champion.pt", "checkpoints/leibniz/latest.pt"),
        bench_score=None,
    ),
    SpecialistModelSpec(
        key="euclid-1.0",
        display_name="Euclid 1.0",
        tag="Geometry",
        domain="geometry",
        description="Synthetic & coordinate geometry proof engine (planned).",
        planned=True,
    ),
    SpecialistModelSpec(
        key="kernel-only",
        display_name="Exact Kernel",
        tag="Direct",
        domain="all",
        description="Pure deterministic SymPy / mpmath verification without neural guidance.",
    ),
)


def resolve_model_alias(model_key: str | None) -> str:
    """Resolve legacy or shorthand model keys to canonical registry keys."""
    if not model_key:
        return "euler-3.2"
    cleaned = str(model_key).strip().lower()
    return MODEL_ALIASES.get(cleaned, cleaned)


def find_model_weights(spec: SpecialistModelSpec, repo_root: Path) -> str | None:
    """Return the first existing checkpoint path relative to repo_root, if any."""
    candidates: list[str] = []
    if spec.default_weights:
        candidates.append(spec.default_weights)
    candidates.extend(spec.fallback_weights)
    for rel in candidates:
        if (repo_root / rel).is_file():
            return rel
    return None


def list_registered_models(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Return UI-ready registry metadata with live checkpoint availability."""
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    items: list[dict[str, Any]] = []
    for spec in REGISTERED_MODELS:
        weights = find_model_weights(spec, root)
        if spec.planned:
            status = "coming_soon"
        elif spec.key == "kernel-only" or weights is not None:
            status = "ready"
        elif spec.key == "leibniz-1.0":
            status = "trainable"
        else:
            status = "kernel"
        items.append(
            {
                "key": spec.key,
                "name": spec.display_name,
                "display_name": spec.display_name,
                "tag": spec.tag,
                "domain": spec.domain,
                "description": spec.description,
                "config_path": spec.config_path,
                "weights_path": weights,
                "bench_score": spec.bench_score,
                "status": status,
            }
        )
    return items
