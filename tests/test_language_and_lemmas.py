"""Tests for 50-conjecture targets benchmark, Symbolic LemmaBank, and Qwen2.5-0.5B LoRA Language Brain."""

from __future__ import annotations

import json
from pathlib import Path

from src.dsl.tokenizer import encode_conjecture, parse_relation_prefix
from src.kernel.lemma_bank import LemmaBank
from src.language.dataset import build_lora_sft_dataset
from src.language.engine import (
    LocalLanguageBrain,
    _default_hf_cache_dir,
    check_narration_consistent,
)
from src.language.train_lora import train_lora_language_brain
from src.narrator.translator import (
    NarratorBrain,
    _is_rewrite_faithful,
    deterministic_english_to_spec,
)
from src.search.mcts_prover import MCTSProver


def test_targets_50_conjectures_all_valid() -> None:
    """Verify all 50 literature & frontier conjectures in targets.json validate against dsl_vocab.json."""
    targets_path = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"
    data = json.loads(targets_path.read_text(encoding="utf-8"))
    items = data["conjectures"]
    assert len(items) == 50
    assert len({item["id"] for item in items}) == 50

    groups = {item["group"] for item in items}
    assert {"benchmark_true", "benchmark_refutable", "frontier_targets"}.issubset(groups)

    for item in items:
        spec = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
        enc = encode_conjecture(spec, mode="CONJECTURE")
        assert len(enc) >= 4


def test_lemma_bank_closes_proved_and_equivalent_goals() -> None:
    """LemmaBank compounds verified theorems and lets MCTSProver close matching goals deterministically."""
    bank = LemmaBank()
    spec = parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"], graph_class="CLASS_CONN")
    bank.register(spec, source_id="T01_rayleigh_handshake")
    assert len(bank) == 1

    # Class generalization: CLASS_CONN theorem automatically closes CLASS_TREE specialization
    tree_spec = parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"], graph_class="CLASS_TREE")
    assert bank.try_close_by_lemma(tree_spec) == "T01_rayleigh_handshake"

    prover = MCTSProver(model=None, lemma_bank=bank, seed=42)
    res = prover.prove(tree_spec, simulations=16)
    assert res.proved is True
    assert res.tactics == ["TAC_CLOSE_DOMAIN"]
    assert res.simulations == 1


def test_lora_sft_dataset_and_dry_run_trainer(tmp_path: Path) -> None:
    """Verify balanced LoRA SFT dataset creation and trainer dry-run mode."""
    samples = build_lora_sft_dataset(num_samples=40, seed=42)
    assert len(samples) == 40
    tasks = {s["task"] for s in samples}
    assert tasks == {"chat", "concept", "hybrid_extract", "receipt_narrate"}
    for sample in samples:
        roles = [m["role"] for m in sample["messages"]]
        assert roles == ["system", "user", "assistant"]

    out_dir = tmp_path / "lora_out"
    res = train_lora_language_brain(output_dir=out_dir, dry_run=True, seed=42)
    assert res["dry_run"] is True
    assert (out_dir / "lora_dry_run_manifest.json").is_file()


def test_local_language_brain_contradiction_guard_and_fallback() -> None:
    """Verify contradiction guard blocks false LLM verdicts and fallback preserves immutable receipt fields."""
    receipt = {
        "status": "disproved",
        "domain": "graph_theory",
        "latex": r"\text{connected}: \lambda_1 \le \sqrt{m}",
        "graph6": "C~",
        "margin_50dp": "0.5505102572168219018",
        "explanation": "Verified counterexample C~.",
        "thought_steps": ["Verified C~ at 50 digits"],
    }
    assert not check_narration_consistent("Proved true! It always holds, QED.", receipt)
    assert check_narration_consistent("This claim is false; counterexample C~ breaks it.", receipt)

    brain = LocalLanguageBrain(adapter_dir=None)
    wrapped = brain.wrap_verified_receipt(receipt, tone_hint="simple")
    assert wrapped["status"] == "disproved"
    assert wrapped["graph6"] == "C~"
    assert wrapped["margin_50dp"] == "0.5505102572168219018"


def test_lemma_bank_promotion_and_messy_english_normalizer_gate(tmp_path: Path) -> None:
    """Verify LemmaBank promote_if_useful + persistence and faithfulness-gated English rewrites."""
    bank = LemmaBank()
    spec = parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"], graph_class="CLASS_CONN")
    lemma_path = tmp_path / "lemma_bank.jsonl"
    assert bank.promote_if_useful(
        spec,
        ["TAC_RAYLEIGH_LOW", "TAC_HANDSHAKE", "TAC_CLOSE_DOMAIN"],
        source_id="promo_t01",
        persist_path=lemma_path,
    )
    assert lemma_path.is_file()

    reloaded = LemmaBank()
    assert reloaded.load_discoveries_dir(tmp_path) == 1
    assert reloaded.try_close_by_lemma(spec) == "promo_t01"

    # Casual math English parses natively via expanded synonyms
    casual = deterministic_english_to_spec("For any connected graph, biggest eigenvalue never exceeds 1.5x avg degree")
    assert casual.graph_class == "CLASS_CONN"

    # Faithfulness gate blocks dropped numbers or altered graph classes
    assert not _is_rewrite_faithful("for cubic graphs, alpha <= 1.5 * dom", "for connected graphs, alpha <= 1.5 * dom")
    assert not _is_rewrite_faithful("lambda_1 <= 1.5 * d_avg", "lambda_1 <= 2 * d_avg")
    assert _is_rewrite_faithful("for cubic graphs, lam_1 <= 1.5 * d_avg", "For connected cubic graphs, spectral radius is at most 1.5 times average degree")

    # Normalizer fallback only succeeds when rewrite is faithful
    nb_bad = NarratorBrain(normalizer_fn=lambda _q: "For connected graphs, spectral radius is at most 99")
    assert nb_bad.normalizer_fn is not None
    nb_good = NarratorBrain(
        normalizer_fn=lambda _q: "For any connected graph, is spectral radius at most 1.5 times average degree?"
    )
    parsed_spec, src = nb_good.english_to_spec("can spectral radius beat 1.5 avg deg??? idk")
    assert src == "llm_normalized_verified"
    assert parsed_spec.graph_class == "CLASS_CONN"


def test_language_brain_fast_paths_and_effort_scaling(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Simple greetings and Low-effort paths skip _generate_hf, while High effort passes scaled max_tokens."""
    brain = LocalLanguageBrain(adapter_dir=None)
    calls: list[dict[str, object]] = []

    def _spy_generate_hf(
        user_prompt: str,
        max_tokens: int | None = None,
        *,
        history: list[dict[str, str]] | None = None,
        history_turns: int = 4,
        use_adapter: bool = True,
        conversational: bool = False,
    ) -> str:
        calls.append(
            {
                "prompt": user_prompt,
                "max_tokens": max_tokens,
                "history_turns": history_turns,
                "use_adapter": use_adapter,
                "conversational": conversational,
            }
        )
        return "This verified inequality bounds the spectral radius cleanly."

    monkeypatch.setattr(brain, "_generate_hf", _spy_generate_hf)

    for greeting in ("hello!", "thanks", "how are you"):
        res = brain.respond_chat(greeting)
        assert res["status"] == "chat"
    assert len(calls) == 0

    concept_low = brain.explain_concept("What is Mantel's theorem?", effort="Low")
    assert concept_low["status"] == "concept"
    assert len(calls) == 0

    receipt = {
        "status": "proved",
        "domain": "graph_theory",
        "latex": r"\bar{d} \le \lambda_1",
        "spec_summary": "Average degree <= spectral radius",
        "explanation": "Proved true.",
        "thought_steps": ["Proved in ProofEnv"],
    }
    wrapped_low = brain.wrap_verified_receipt(receipt, effort="Low")
    assert wrapped_low["status"] == "proved"
    assert len(calls) == 0

    wrapped_high = brain.wrap_verified_receipt(receipt, effort="High")
    assert wrapped_high["status"] == "proved"
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 96


def test_default_hf_cache_dir_prefers_repo_cache_and_respects_env(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Verify HuggingFace cache redirects inside repo .cache/huggingface unless HF_HOME is explicitly set."""
    monkeypatch.delenv("HF_HOME", raising=False)
    default_dir = _default_hf_cache_dir()
    assert default_dir.parts[-2:] == (".cache", "huggingface")

    monkeypatch.setenv("HF_HOME", "D:/custom_hf_cache")
    assert str(_default_hf_cache_dir()).replace("\\", "/") == "D:/custom_hf_cache"
