[English](./README.md) | [中文](./README_CN.md)

<p align="center">
  <h1 align="center">🔥 Pyre Code</h1>
  <p align="center">
    Implement the internals of modern AI systems from scratch — Transformers, vLLM, TRL, and beyond.
  </p>
  <p align="center">
    <em>Read the paper, then write the code. No GPU required.</em>
  </p>
  <p align="center">
    <a href="https://star-history.com/#whwangovo/pyre-code&Date">
      <img src="https://img.shields.io/github/stars/whwangovo/pyre-code?style=social" alt="GitHub stars" />
    </a>
  </p>
</p>

---

## 🧠 What is Pyre Code?

100 problems. You write the implementation, a local grading service runs the tests, you see what broke. That's it.

The problems cover what's actually inside Transformers, vLLM, TRL, diffusion models, and GNNs — attention variants, training tricks, inference kernels, alignment algorithms, graph neural networks. No GPU needed.

### Who is this for?

- **Preparing for ML interviews** — practice implementing core components under test, not just reading about them
- **Learning by building** — if you learn best by writing code rather than watching lectures, this is your gym
- **Deepening your understanding** — you've used `nn.MultiheadAttention`, now write it yourself

### Features

- **Browser editor** — Monaco with Python syntax highlighting, no IDE setup
- **Instant feedback** — submit and see pass/fail per test case in seconds
- **Reference solutions** — compare after your own attempt
- **Progress tracking** — solved count and attempt history, persisted across sessions
- **AI Help** — optional AI-powered hints via any OpenAI-compatible API (configure in `.env` or per-user in the UI)
- **Fully local** — nothing leaves your machine (unless you opt into AI Help)
- **Personal study lists** — organize problems by confidence, mistakes, or any custom category

### Personal Study Lists

Select **My Lists** in the top navigation. The first visit creates three starter lists: 不会的题 (Not yet understood), 已会的题 (Mastered), and 细节易错 (Detail mistakes). Create, rename and delete lists, or remove problems from any list. Use **Add to list** from the problem catalog or workspace to place a problem in one or several lists. The problem catalog sidebar also lets you filter by list.

Study lists are **independent of grading status**: passing tests never automatically marks a problem as mastered.

Lists are stored in the existing SQLite database, keyed to the same anonymous browser-session cookie as submissions. They persist across page reloads and in the Docker data volume, but there is no account login or cross-browser synchronization yet. Clearing browser cookies or switching browsers can make existing lists inaccessible without restoring your session.

### Tech Stack

| Layer        | Technology                                                                           |
| ------------ | ------------------------------------------------------------------------------------ |
| Frontend     | Next.js + Monaco Editor + Tailwind CSS                                               |
| Backend      | FastAPI grading service                                                              |
| Judge Engine | [torch_judge](https://github.com/duoan/TorchCode) — executes and validates submissions |
| Storage      | SQLite (progress tracking)                                                           |

---

## 📢 News

- **[2026/12/01]** `grpo_token_loss` — token-level GRPO with a response mask and a masked-mean aggregation; the GRPO advantages now use the `torch.std` default (sample std), matching verl and TRL. 🔥
- **[2026/06/16]** Hot100 gap pass — 100 problems including causal LM loss, manual backprop, Transformer encoder, and encoder-decoder decoder layers. 🔥
- **[2026/04/20]** New GNN learning path — 8 problems covering GCN, GAT, GIN, MPNN, GraphSAGE, link prediction, and graph autoencoders. 🔥
- **[2026/04/20]** New UI redesign with OKLch color system, dark mode, and Geist typography — classic design still available via toggle. 🔥
- **[2026/04/13]** Submission history — review all your past attempts per problem.
- **[2026/04/10]** AI Help — optional AI-powered hints via any OpenAI-compatible API. 🔥
- **[2026/04/10]** Print output capture — `print()` statements now show in test results.
- **[2026/04/09]** 68 problems covering Transformers, vLLM, TRL, diffusion models, and more. 🔥
- **[2026/04/09]** Initial release of Pyre Code 🎉

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+

### Installation

**Option A — one-liner (recommended)**

macOS / Linux:

```bash
git clone https://github.com/whwangovo/pyre-code.git
cd pyre-code
./setup.sh
npm run dev
```

Windows (PowerShell):

```powershell
git clone https://github.com/whwangovo/pyre-code.git
cd pyre-code
.\setup.ps1
npm run dev
```

Windows (CMD):

```cmd
git clone https://github.com/whwangovo/pyre-code.git
cd pyre-code
setup.bat
npm run dev
```

The setup script automatically creates a `.venv` Python environment (prefers `uv`, falls back to `python -m venv`), installs all dependencies, then prints the start command.

When `.venv` exists, `npm run dev` prefers that project-local Python automatically. If `.venv` is missing, it falls back to the current shell's `python`.

**Option B — conda**

```bash
git clone https://github.com/whwangovo/pyre-code.git
cd pyre-code
conda create -n pyre python=3.11 -y && conda activate pyre
pip install -e ".[dev]"
npm install
npm run dev   # run with conda env activated
```

**Option C — manual (venv)**

```bash
git clone https://github.com/whwangovo/pyre-code.git
cd pyre-code

# create a Python env — pick one:
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -e ".[dev]"
# or: python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
# Windows: python -m venv .venv && .venv\Scripts\activate && pip install -e ".[dev]"

npm install
npm run dev
```

Either way, once running:

- **Grading service** → `http://localhost:8000`
- **Web app** → `http://localhost:3000`

**Option D — Docker**

```bash
git clone https://github.com/whwangovo/pyre-code.git
cd pyre-code
docker compose up --build
```

Open `http://localhost:3000`. Progress is persisted in a Docker volume. Run `docker compose down -v` to reset.

### AI Help (optional)

To enable server-side AI hints, copy `web/.env.example` to `web/.env` and fill in:

```bash
AI_HELP_BASE_URL=https://api.openai.com/v1
AI_HELP_API_KEY=sk-...
AI_HELP_MODEL=gpt-4o-mini
```

Any OpenAI-compatible endpoint works (OpenAI, Anthropic via proxy, Ollama, etc.). Users can also configure their own API key in the UI if no server-side config is set.

---

## 📋 Problem Set

100 problems organized by category:

| Category | Problems |
|---|---|
| **Fundamentals** | ReLU, Softmax, GELU, SwiGLU, Dropout, Embedding, Linear, Kaiming Init, Linear/Logistic/Softmax Regression, MSE, Manual Backprop |
| **Normalization** | LayerNorm, BatchNorm, RMSNorm, Pre-Norm vs Post-Norm |
| **Attention** | Scaled Dot-Product, Multi-Head, Causal, Cross, GQA, MQA, Sliding Window, Linear, Flash, Ring, Differential, MLA |
| **Position Encoding** | Sinusoidal PE, Learnable PE, RoPE, ALiBi, NTK-aware RoPE |
| **Architecture** | Transformer FFN, GPT-2 Block, Transformer Encoder/Decoder Layers, SwiGLU MLP, ViT Patch, ViT Block, Conv2D, Max Pool, Depthwise Conv, MoE, MoE Load Balance |
| **Training** | SGD, SGD + Momentum, Adam, AdamW, Cosine LR, Gradient Clipping, Gradient Accumulation, Mixed Precision, Activation Checkpointing |
| **Distributed** | Tensor Parallel, FSDP, Ring Attention |
| **Inference** | KV Cache, Temperature/Greedy/Top-k/Top-p Sampling, Beam Search, Speculative Decoding, Continuous Batching, BPE, INT8 Quantization, Paged Attention |
| **Loss & Alignment** | Cross Entropy, Causal LM Loss, SFT, KL Divergence/Penalty, Label Smoothing, Focal Loss, Contrastive Loss, DPO, GRPO, PPO, REINFORCE, Reward Model |
| **Diffusion & DiT** | Noise Schedule, DDIM Step, Flow Matching, adaLN-Zero |
| **Adaptation** | LoRA, QLoRA |
| **Reasoning** | MCTS, Multi-Token Prediction |
| **SSM** | Mamba SSM |
| **Graph Neural Networks** | GCN, Graph Readout, GAT, GIN, MPNN, GraphSAGE, Link Prediction, Graph Autoencoder |

### Learning Paths

Pick one based on what you're working toward:

| Path | Problems | Description |
|---|---|---|
| **Transformer Internals** | 20 | Activations → Normalization → Attention → GPT-2 / Encoder / Decoder Layers |
| **Attention & Position Encoding** | 15 | Every attention variant + RoPE, ALiBi, NTK-RoPE |
| **Train a GPT from Scratch** | 21 | Embeddings → architecture → LM loss → optimizer → training tricks |
| **Inference & Distributed Training** | 12 | KV cache, quantization, sampling, continuous batching, tensor parallel, FSDP |
| **Alignment & Agent Reasoning** | 13 | SFT → reward model → DPO → GRPO → PPO with GAE → MCTS |
| **Vision Transformer Pipeline** | 7 | Conv → patch embedding → ViT block |
| **Diffusion Models & DiT** | 5 | Noise schedule → DDIM → flow matching → adaLN-Zero |
| **LLM Frontier Architectures** | 8 | MQA/GQA, Differential Attention, MLA, MoE, Multi-Token Prediction |
| **Graph Neural Networks** | 8 | GCN → GAT → GIN → MPNN → GraphSAGE → Link Prediction → GAE |

```
Not sure where to start?

Fundamentals ──→ Transformer Internals ──→ Train a GPT from Scratch
                       │                          │
                       ▼                          ▼
              Attention & Position       Inference & Distributed
                       │                          │
                       ▼                          ▼
              LLM Frontier Archs         Alignment & Reasoning
                       │
               ┌───────┼───────┐
               ▼       ▼       ▼
     Vision Trans.  Diffusion  Graph Neural Networks
```

---

## ⚙️ Configuration

| Variable                | Default                   | Description                           |
| ----------------------- | ------------------------- | ------------------------------------- |
| `GRADING_SERVICE_URL` | `http://localhost:8000` | Grading service URL                   |
| `DB_PATH`             | `./data/pyre.db`   | SQLite database for progress tracking |

Set in `web/.env.local` to override.

---

## 📁 Project Structure

```
pyre/
├── web/                  # Next.js frontend
│   ├── src/app/          # Pages and API routes
│   ├── src/components/   # UI components
│   └── src/lib/          # Utilities, problem data
├── grading_service/      # FastAPI backend
├── torch_judge/          # Judge engine (problem definitions + test runner)
└── package.json          # Dev scripts (runs frontend + backend concurrently)
```

---

## 🤝 Contributing

Contributions are welcome! Here are some ways you can help:

- **Submit a new problem** — open a PR with the problem definition and test cases in `torch_judge/`
- **Report a bug** — [open an issue](https://github.com/whwangovo/pyre-code/issues) with steps to reproduce
- **Fix a bug** — fork, fix, and submit a PR
- **Improve docs** — typos, clarifications, translations

Please open an issue first for larger changes so we can discuss the approach.

---

## ⭐ Star History

![GitHub stars](https://img.shields.io/github/stars/whwangovo/pyre-code?style=social)

[![Star History Chart](https://api.star-history.com/svg?repos=whwangovo/pyre-code&type=Date)](https://star-history.com/#whwangovo/pyre-code&Date)

---

## 🙏 Acknowledgements

Problem set and judge engine based on [TorchCode](https://github.com/duoan/TorchCode) by [duoan](https://github.com/duoan), licensed under MIT.

---

## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
