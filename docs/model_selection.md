# Model Selection

| Purpose | Model | Hosted by |
|---|---|---|
| Main LLM (agents, answers) | `openai/gpt-oss-120b` | Groq |
| Fallback LLM | `openai/gpt-oss-20b` | Groq |
| Embeddings | `llama-text-embed-v2` (1024 dimensions) | Pinecone |
| Keyword search | BM25 (own implementation) | local |

## Why gpt-oss-120b on Groq

- **Tool calling and structured output.** The agents need both: the supervisor returns a
  routing plan as a typed object, and agents call search and MCP tools.
- **Speed.** Groq serves these models very fast. In tests, answers took about 1 second,
  which suits a streaming chat UI and multi-step agent flows with several LLM calls per question.
- **Reasoning model with adjustable effort.** gpt-oss reasons before answering.
  `LLM_REASONING_EFFORT` (default `low`) trades depth for speed and token use.
- **Open weights (Apache 2.0).** A bank may need to keep data in-house. The same model can be
  self-hosted later (e.g. with vLLM) without changing prompts or agent logic.
- **Cost.** Groq's free tier is enough for this proof of concept.

## Why a fallback model

`gpt-oss-20b` is smaller and faster and has its **own rate limit** on Groq. When the main
model is throttled or failing, the same request goes to the fallback model automatically
(`app/llm/client.py`, LangChain `with_fallbacks`). Tools and output formats are attached to
both models, so callers don't notice the switch.

Demo: `python -m scripts.llm_check --break-primary`. The LangSmith trace shows the main
model's error, then the fallback model's answer.

**Limit:** both models run on Groq, so a full Groq outage is not covered. Another provider
(e.g. OpenAI or Anthropic) can be added to the fallback list without changing any caller.

## Settings

| Setting | Default | Why |
|---|---|---|
| `LLM_TEMPERATURE` | 0.1 | Factual, repeatable answers about policies and incidents |
| `LLM_REASONING_EFFORT` | low | Fast answers within free-tier token limits |
| `LLM_MAX_TOKENS` | 2048 | Enough for detailed answers, limits runaway output |
| `LLM_TIMEOUT_SECONDS` | 30 | A stuck call fails instead of hanging the chat |
| `LLM_MAX_RETRIES` | 1 | Retries on the same model before switching to the fallback. 2 attempts x 30s leaves the fallback time inside the 120s chat limit |

## Embeddings: llama-text-embed-v2

- Hosted by Pinecone next to the index: no second provider or API key.
- Strong retrieval quality, and separate "query" and "passage" modes improve matching.
- Available on Pinecone's free plan.

## Observations from testing

- gpt-oss sometimes writes citations in `【…】` brackets instead of `[…]`. The citation
  validator (security step) will accept both forms.
- Answers contain typographic characters (curly quotes, non-breaking hyphens), so all
  scripts print UTF-8.
