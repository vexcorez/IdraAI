<div align="center">

<img src="docs/assets/crop-logo.png" alt="Idra Logo" width="108" />

# Idra

**Zero-Hallucination Neuro-Symbolic Mathematical AI**

*Named after the Arabic word **Idrak (إدراك)** — perception, comprehension, and deep understanding.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1f2328?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-1f2328?style=flat-square&logo=pytorch&logoColor=white)](src/model/transformer.py)
[![Verifier](https://img.shields.io/badge/Verifier-SymPy%20%2B%2050dp%20mpmath-1f2328?style=flat-square)](src/kernel/evaluator.py)
[![Euler 3.2](https://img.shields.io/badge/Euler%203.2-82.33%2F100-1f2328?style=flat-square)](notebooks/04_crop_v3_gpu_max.ipynb)
[![Leibniz 1.0](https://img.shields.io/badge/Leibniz%201.0-92.25%2F100-1f2328?style=flat-square)](notebooks/05_leibniz_v1_gpu_train.ipynb)

[Specialist Models](#specialist-models) · [Architecture](#architecture) · [Live Captures](#live-captures) · [Quickstart](#quickstart) · [Benchmarks](#training--benchmarks)

</div>

---

**Idra** is an open-source **neuro-symbolic mathematical AI platform** for automated theorem proving, counterexample hunting, spectral graph theory, and Calculus 1–3. Instead of letting a language model guess proofs, Idra pairs compact ~20M specialist neural models with deterministic symbolic and **50-digit `mpmath`** verification kernels — **neural models propose, math kernels verify.**

*(Formerly developed under the working name **CROP** — Conjecture, Refute, Optimize, Prove.)*

---

## Specialist Models

Each mathematical domain runs on its own ~20M specialist named after a mathematician who shaped that field, all sharing the same `CROPTransformer` backbone and deterministic verification gate:

| Model | Domain | Params | Verified Benchmark | Status | Colab Notebook |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Euler 3.2** | Spectral & Extremal Graph Theory | `19.82M` | **`82.33 / 100`** (`CROP-Bench v1`) | Ready | [`04_crop_v3_gpu_max.ipynb`](notebooks/04_crop_v3_gpu_max.ipynb) |
| **Leibniz 1.0** | Calculus 1–3 & Real Analysis | `19.81M` | **`92.25 / 100`** (`Leibniz-Bench v1`) | Ready | [`05_leibniz_v1_gpu_train.ipynb`](notebooks/05_leibniz_v1_gpu_train.ipynb) |
| **Euclid 1.0** | Synthetic & Coordinate Geometry | — | — | Planned | — |
| **Exact Kernel** | Direct Zero-ML Verification | — | `100%` deterministic | Ready | — |

Switch specialists live in the Web UI model picker (**`Euler 3.2`**, **`Leibniz 1.0`**, **`Exact Kernel`**) — each model knows its own identity, benchmark score, and active toolset.

---

## Architecture

<div align="center">
  <img src="docs/assets/idra-architecture-flowchart.jpg" alt="Idra Generator-Verifier Discovery Architecture" width="100%" />
</div>

1. **Front Gate (`ControllerRouter`):** Separates natural conversation & tutoring from verifiable math, enforces per-model identity/confidentiality guards, and dispatches to the active specialist.
2. **Grammar-Masked Proposal:** Prefix-arity masking guarantees syntactically valid graph inequalities (`89`-token DSL) and calculus expressions (`70`-token DSL) at decode time.
3. **Symbolic Proof Search:** `ProofEnv` (graph theory, 22 tactics + `LemmaBank`) and `CalcProofEnv` (Calc 1–3, 16 tactics) verify every deduction step symbolically.
4. **50-Digit Counterexample Hunting:** Cross-Entropy RL + Hybrid MCMC (**Euler**) and dense domain perturbation (**Leibniz**) audit every claimed violation to 50 decimal places in `mpmath`.
5. **Isolated Audit:** Logged discoveries in [`data/discoveries/`](data/discoveries/) can be re-verified in a clean zero-ML subprocess ([`src/audit/_isolated_worker.py`](src/audit/_isolated_worker.py)) that blocks `import torch`.

| Component | Path | Params | Role |
| :--- | :--- | ---: | :--- |
| **Model Registry** | [`src/model/registry.py`](src/model/registry.py) | — | Specialist metadata, aliases, and live checkpoint discovery |
| **Euler 3.2** | [`src/model/`](src/model/transformer.py) | `19.82M` | RoPE + SwiGLU Transformer (LM, tactic policy, edge policy, value head) |
| **Leibniz 1.0** | [`src/leibniz/`](src/leibniz/) | `19.81M` | Calc 1–3 DSL, `CalcProofEnv`, 50dp refuter, corpus, and `Leibniz-Bench v1` |
| **Narrator** | [`src/narrator/`](src/narrator/model.py) | `7.50M` | English ↔ DSL translation behind a faithfulness gate |
| **Controller** | [`src/controller/`](src/controller/router.py) | `1.10M` | Intent routing (`CHAT`, `CONCEPT`, `GRAPH_MATH`, `GENERAL_MATH`, `HYBRID`) |
| **Language Layer** | [`src/language/`](src/language/engine.py) | `8.80M` LoRA | Natural chat & math tutoring behind identity/contradiction guards |
| **Math Kernel** | [`src/kernel/`](src/kernel/) | Deterministic | Spectral invariants, SAT/MILP Tier-2 exact solvers, SymPy & `/plot` |

---

## Live Captures

<div align="center">
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/demo-hyperenergetic.png" alt="Live Disproof of Gutman Hyperenergetic Conjecture in Idra" width="100%" /><br />
      <sub><strong>Gutman's $E(G) \le 2n - 2$ disproved live at $n = 8$</strong><br />Euler evolved an 8-vertex, 20-edge hyperenergetic graph verified to 50 digits.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/demo-cubic-witness.jpg" alt="NP-Hard Cubic Domination Search and Witness in Idra" width="100%" /><br />
      <sub><strong>NP-hard cubic $\alpha(G) \le 2\gamma(G)$ search</strong><br />Screened cubic graphs up to $n = 12$ and pinned $K_{3,3}$ as the sharpest witness ($\text{margin} = -1$).</sub>
    </td>
  </tr>
</table>
</div>

---

## Quickstart

Requires **Python 3.11+** (CPU runs out of the box; GPU optional for training).

```bash
git clone https://github.com/vexcorez/IdraAI.git
cd IdraAI
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
# Optional: local LoRA language layer
# pip install -e ".[language]"
```

Launch the Web UI (both `idra` and `crop` CLI aliases work):

```bash
idra ui        # or: crop ui
```

Run directly from the terminal:

```bash
idra ask "For any connected graph, is the average degree at most the largest eigenvalue?"
idra ask "integral of sin(x) from 0 to pi"
idra ask "plot sin(x) * exp(-x/5) from 0 to 12"
idra discover --minutes 60
idra bench --weights checkpoints/latest.pt
idra audit --export-latex
```

Rebuild the React frontend (`app/web/` → `app/static/`):

```bash
cd app/web && npm install && npm run build
```

---

## Training & Benchmarks

- **Euler 3.2** ([`04_crop_v3_gpu_max.ipynb`](notebooks/04_crop_v3_gpu_max.ipynb)) — `1,500` supervised + contrastive + HER steps + gated self-play → **`82.33 / 100`** on `CROP-Bench v1` (`gate=PASS`, `30/30` valid & clean & unique conjectures, `13/15` proofs, `9/10` CEs).
- **Leibniz 1.0** ([`05_leibniz_v1_gpu_train.ipynb`](notebooks/05_leibniz_v1_gpu_train.ipynb)) — `20` epochs × `250` steps on procedural Calc 1–3 + strict 50/50 balanced real inequalities → **`92.25 / 100`** on `Leibniz-Bench v1` (`gate=PASS`, `15/15` solved, `10/10` CEs, `20/20` valid expressions).

```bash
# Euler 3.2 GPU pipeline
python -m src.train.gpu_train --weights checkpoints/latest.pt --max-wall-minutes 180

# Leibniz 1.0 GPU pipeline
python -m src.leibniz.train_gpu --epochs 20 --steps-per-epoch 250 --batch-size 128

# Lint & test
ruff check src tests app
pytest -v
```

---

## Repo Layout

```text
idra/
├── app/                 # Local HTTP/SSE server + React/Vite UI (built into app/static/)
├── benchmarks/          # Fixed CROP-Bench v1 & Leibniz-Bench v1 evaluation suites
├── configs/             # 20M configs, DSL vocabs (Euler 89-tok, Leibniz 70-tok), identity.yaml
├── data/                # Verified discovery JSONL logs & curated open-conjecture targets
├── docs/assets/         # Logo, architecture flowchart, and live UI captures
├── notebooks/           # Colab GPU wrappers (Euler 3.2 & Leibniz 1.0)
├── src/
│   ├── audit/           # Zero-ML isolated verifier & LaTeX exporter
│   ├── chat/            # Concept encyclopedia, ChatBrain, per-model identity & tool guards
│   ├── controller/      # Intent router & hybrid firewall
│   ├── dsl/             # Euler 89-token graph-theory grammar, SymPy/LaTeX emitters
│   ├── kernel/          # Spectral invariants, LemmaBank, ProofEnv, SymPy solver & plotting
│   ├── language/        # LoRA language layer + contradiction/secrecy guards
│   ├── leibniz/         # Leibniz 1.0 DSL, verifier, corpus, benchmark, and GPU trainer
│   ├── model/           # Shared 20M CROPTransformer + Specialist Model Registry
│   ├── narrator/        # English <-> DSL middleman + faithfulness gate
│   ├── search/          # MCTS prover, CE-RL refuter, Hybrid MCMC, self-play orchestrator
│   └── train/           # Pretraining, evolve loop, and GPU training runners
└── tests/               # Pytest unit & integration suite
```

---

## Citation

```bibtex
@software{harrah2026idra,
  author       = {Abu Harrah, Ali},
  title        = {Idra: Zero-Hallucination Neuro-Symbolic Mathematical AI for Graph Theory and Calculus},
  year         = {2026},
  url          = {https://github.com/vexcorez/IdraAI}
}
```
