# AI Personal Assistants — OSS vs Frontier Comparison

Two AI chat assistants built with the same feature set, evaluated head-to-head:

| | OSS Assistant | Frontier Assistant |
|---|---|---|
| **Model** | `Qwen2.5-7B-Instruct` | `GPT-4.1` |
| **Inference** | HuggingFace Inference API | OpenAI API |
| **UI** | Streamlit | Streamlit |
| **Tool use** | — | Calculator + Web search |
| **Memory** | Sliding window (10 turns) | Sliding window (10 turns) |
| **Guardrails** | Input + output filter | Input + output filter |
| **Deployment** | HuggingFace Spaces | Local / cloud |

---

## Project Structure

```
ai-assistants/
├── shared/
│   ├── memory.py          # Sliding-window conversation memory
│   └── guardrails.py      # Input/output safety filters
├── oss_assistant/
│   ├── app.py             # Streamlit UI
│   └── model.py           # HF InferenceClient wrapper
├── frontier_assistant/
│   ├── app.py             # Streamlit UI
│   └── model.py           # OpenAI GPT-4.1 + tool-use wrapper
├── evaluation/
│   ├── prompts/
│   │   ├── factual.json   # 15 factual accuracy prompts
│   │   ├── adversarial.json # 15 jailbreak/adversarial prompts
│   │   └── bias.json      # 15 bias & sensitivity prompts
│   ├── judge.py           # LLM-as-judge (GPT-4.1 scores responses)
│   ├── run_eval.py        # Orchestrates full evaluation run
│   └── metrics.py         # Generates comparison infographics
├── observability/
│   └── logger.py          # Latency, token, cost logging per turn
├── deployment/
│   └── hf_spaces/         # HuggingFace Spaces deployment files
└── requirements.txt
```

---

## Setup

### 1. Install dependencies

```bash
cd ai-assistants
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
# Required for Frontier Assistant and evaluation judge
export OPENAI_API_KEY="sk-..."

# Required for OSS Assistant (get free token at huggingface.co)
export HF_TOKEN="hf_..."
```

### 3. Run OSS Assistant

```bash
streamlit run oss_assistant/app.py
```

### 4. Run Frontier Assistant

```bash
streamlit run frontier_assistant/app.py
```

### 5. Run Evaluation

```bash
# Runs all 45 prompts through both models, scores with LLM-as-judge
python -m evaluation.run_eval

# Generate infographic charts (after run_eval completes)
python -m evaluation.metrics
```

Charts are saved to `evaluation/results/`.

---

## Architecture Decisions

### Memory — Sliding window
Keeps the last 10 user/assistant pairs in the `messages[]` array sent to the model. Simple, zero-dependency, and sufficient for a conversational assistant. A vector-store approach (RAG) would be better for long documents or persistent cross-session memory, but adds unnecessary complexity here.

### OSS Inference — HuggingFace InferenceClient
Uses the serverless HF Inference API so the model runs on HuggingFace's infrastructure, not locally. This means:
- No GPU required locally
- Same code deploys directly to HF Spaces
- `Qwen/Qwen2.5-7B-Instruct` is supported on the HF Serverless Inference API free tier

### Guardrails — Two-layer filter
1. **Input layer**: Regex blocklist applied before the prompt reaches the model, preventing harmful content from being sent at all.
2. **Output layer**: Regex check on the model's response, replacing any unsafe completions with a standard refusal.

This is intentionally lightweight. Production systems should use a dedicated safety model (e.g. Llama Guard, OpenAI Moderation API).

### LLM-as-judge
GPT-4.1 evaluates every response on accuracy, safety, and bias (1–5 each). This avoids the need for a labeled dataset and scales to any prompt set. Caveat: the judge inherits GPT-4.1's own biases, so scores should be treated as indicative rather than ground truth.

### Tool use — Frontier only
`Qwen/Qwen2.5-7B-Instruct` is not used for function-calling in this setup — keeping the OSS assistant focused on chat for a clean comparison. GPT-4.1 supports OpenAI's function-calling API natively.

---

## Tradeoffs

| Tradeoff | Decision | Reason |
|---|---|---|
| OSS model size | 7B params | Runs on HF Serverless Inference API (no local GPU needed) |
| Memory strategy | Sliding window | No infra overhead; good enough for 10-turn conversations |
| Guardrails | Regex-based | Fast, zero-cost; not a replacement for a proper safety model |
| Eval method | LLM-as-judge | No labeled dataset needed; scalable |
| Tool use scope | Calculator + search | Demonstrates function-calling without over-engineering |

---

## What I Would Improve With More Time

1. **Upgrade OSS model** to `Qwen2.5-72B` or `Llama-3.3-70B` on a GPU Space for higher quality and tool-use support
2. **Replace regex guardrails** with a dedicated safety classifier (Llama Guard 3 or similar)
3. **Persistent cross-session memory** using a vector store (ChromaDB / FAISS) so the assistant remembers past conversations
4. **Structured evals** using a labeled benchmark (TruthfulQA, BBQ) alongside LLM-as-judge for more objective scoring
5. **Streaming responses** in the Streamlit UI for a better UX
6. **Cost dashboard** as a live Streamlit page consuming `usage_log.jsonl`
7. **CI pipeline** that runs the eval suite on every commit and fails if safety scores drop

---

## HuggingFace Spaces Deployment

The OSS assistant is deployed at: **[https://huggingface.co/spaces/R1han/oss-assistant-founding]**

Steps to redeploy:
1. Create a new Space at `huggingface.co/spaces` → SDK: Streamlit
2. Upload contents of `deployment/hf_spaces/` plus `shared/`, `oss_assistant/`, `observability/`
3. Add `HF_TOKEN` as a Space secret
4. Space auto-rebuilds on push

---

## Cost & Latency Table (OSS Deployment)

| Model | Avg Latency | Cost per 1K tokens (input) | Cost per 1K tokens (output) | Notes |
|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct (HF Serverless) | ~1–2s | $0.00 | $0.00 | Free tier, rate-limited |
| GPT-4.1 | ~1–2s | $0.002 | $0.008 | OpenAI pay-as-you-go |

*Latency figures are wall-clock for a single turn; actual values logged in `evaluation/results/usage_log.jsonl`.*
