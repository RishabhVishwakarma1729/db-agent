# DB Agent — Natural Language to SQL, Built from Scratch

> Ask your database anything in plain English. The AI agent writes the SQL, runs it, and explains the results.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Django](https://img.shields.io/badge/Django-6.0-green?logo=django)
![LLM](https://img.shields.io/badge/LLM-Groq%20%7C%20local%20Ollama-orange)
![Bootstrap](https://img.shields.io/badge/UI-Bootstrap%205.3-purple?logo=bootstrap)
![SQLite](https://img.shields.io/badge/DB-SQLite-lightgrey?logo=sqlite)
![Docker](https://img.shields.io/badge/Deploy-Docker-blue?logo=docker)

**🔗 Live demo:** [db-agent-si8m.onrender.com](https://db-agent-si8m.onrender.com/)
*(hosted on Render's free tier — it spins down after ~15 min idle, so the first request after a while can take 30-60s to wake back up)*

---

## The Problem

Answering a data question usually means finding someone who knows SQL, explaining what you want, and waiting for a query back — or learning SQL yourself and reverse-engineering table names and joins from scratch. Non-technical stakeholders end up either blocked on an analyst's time or avoiding the data entirely. DB Agent removes that bottleneck: anyone can ask a plain-English question and get a grounded, data-backed answer immediately, without knowing the schema or writing a single line of SQL — while a safety layer guarantees the underlying database can only ever be read, never modified.

---

## What it does

DB Agent takes a plain-English question, autonomously reasons about the database schema, writes and executes SQL queries, recovers from errors, and returns a concise answer — all without any user writing SQL.

```
User:  "Which product category has the highest revenue in 2024?"
Agent: Calls get_schema → writes SELECT → runs it → answers in plain English
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Browser (Bootstrap UI)                    │
│  Sidebar: DB Schema    │    Chat: Questions & Answers        │
│  Example Questions     │    SQL accordion | Data table       │
└────────────────────────┼────────────────────────────────────┘
                         │ HTTP JSON
┌────────────────────────▼────────────────────────────────────┐
│                   Django Web Server                          │
│  GET  /              → Bootstrap chat page                   │
│  GET  /api/schema/   → DB schema for sidebar                 │
│  POST /api/query/    → run agent, return answer + SQL        │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│              ReAct Agent Loop  (src/agent.py)               │
│                                                              │
│  ┌─────────────┐     ┌──────────────┐     ┌─────────────┐  │
│  │  get_schema │     │get_sample_rows│     │   run_sql   │  │
│  │  (tools.py) │     │  (tools.py)  │     │  (tools.py) │  │
│  └──────┬──────┘     └──────┬───────┘     └──────┬──────┘  │
│         └──────────────┬────┘                    │          │
│                        ▼                         ▼          │
│              ┌──────────────────┐    ┌──────────────────┐   │
│              │  SQLValidator    │    │    Database       │   │
│              │  (validator.py)  │───▶│  (database.py)   │   │
│              │ blocks non-SELECT│    │   sqlite3 + ORM  │   │
│              └──────────────────┘    └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                         │
               ┌─────────▼──────────┐
               │  Any OpenAI-style  │
               │  model server:     │
               │  Groq (cloud) or   │
               │  Ollama (local)    │
               └────────────────────┘
```

---

## Key Engineering Decisions

| Decision | Why |
|---|---|
| **ReAct loop from scratch** | No LangChain/LlamaIndex — shows deep understanding of how agents work under the hood |
| **Model is a setting, not code** | One OpenAI-compatible client talks to Groq's cloud or a local Ollama server, chosen by environment variables. Cloud providers retire models (Groq removed the original `llama-3.3-70b-versatile`), so switching must never need a code change |
| **SQL safety validator** | Two-layer defence: regex patterns + sqlparse token walk — blocks DROP/DELETE/UPDATE even if the LLM hallucinates |
| **Django over FastAPI** | Single server for both UI and API — simpler deployment, fewer moving parts |
| **Lazy singleton agent pool** | One LLM client shared across all requests — avoids cold-start latency per request |
| **Eval harness** | 10 gold Q&A pairs with execution accuracy scoring — measurable quality metric |

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Any OpenAI-compatible server: Groq (`openai/gpt-oss-120b` by default) or a local model through Ollama |
| Agent | Custom ReAct loop with OpenAI-style function calling |
| Backend | Django 6 |
| Frontend | Bootstrap 5.3 (dark theme) + vanilla JS |
| Database | SQLite — seeded e-commerce dataset |
| Deployment | Docker + Docker Compose |
| Eval | Custom gold-query benchmark (10 Q&A pairs) |

---

## Dataset

The SQLite database contains a realistic e-commerce dataset:

| Table | Rows | Description |
|---|---|---|
| `customers` | 150 | name, email, city, country, segment |
| `products` | 50 | name, category, price |
| `orders` | 684 | customer_id, status, total_amount, order_date |
| `order_items` | 1,727 | order_id, product_id, quantity, unit_price |
| `reviews` | 381 | product_id, customer_id, rating, review_text |

---

## Getting Started

### Prerequisites
- Python 3.11+
- **One** of these language models:
  - a free [Groq API key](https://console.groq.com) (no credit card required), or
  - a local model server such as [Ollama](https://ollama.com) (nothing leaves your machine)

### Local setup

```bash
# 1. Clone the repo
git clone https://github.com/RishabhVishwakarma1729/db-agent.git
cd db-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env: set GROQ_API_KEY, or set LLM_PROVIDER=local (see the next section)

# 4. Seed the database
python db/seed.py

# 5. Start the server
python manage.py runserver

# Open http://localhost:8000
```

### Choosing the LLM: cloud or local

The agent talks to any server that speaks the OpenAI chat API. Pick it with environment variables in `.env`:

| Variable | Meaning | Default |
|---|---|---|
| `LLM_PROVIDER` | `groq` (cloud) or `local` | `groq` if `GROQ_API_KEY` is set, otherwise `local` |
| `LLM_MODEL` | model name | `openai/gpt-oss-120b` (groq), `qwen2.5:7b` (local) |
| `LLM_BASE_URL` | server address | Groq's URL, or `http://localhost:11434/v1` for Ollama |
| `LLM_API_KEY` | key for the server | `GROQ_API_KEY` for groq; none needed for local |
| `LLM_TIMEOUT` | seconds to wait for one reply | 60 (groq), 600 (local) |

**Run fully local with Ollama** (no API key, no internet once the model is downloaded):

```bash
ollama pull qwen2.5:7b      # one-time download, about 4.7 GB
ollama serve                # leave running (the Ollama app does this for you)

# in .env
LLM_PROVIDER=local
LLM_MODEL=qwen2.5:7b
```

Hardware reality check: a 7B model wants roughly 8 GB of free RAM. A machine with a few GB free can run `qwen2.5:3b`, but small models write noticeably worse SQL and are slow on a CPU. Measured on the benchmark below: `qwen2.5:7b` scored 6/10 and `qwen2.5:3b` 4/10 on the core measure, against 7/10 for the cloud model. The model must support **tool calling** (the Qwen 2.5, Llama 3.1 and gpt-oss families do).

The hosted demo cannot use a local model: free cloud hosts have no GPU and too little memory, so it runs on Groq.

### Docker

```bash
cp .env.example .env   # add your GROQ_API_KEY (or LLM_* settings)
docker-compose up --build
# Open http://localhost:8000
```

To reach Ollama running on your own computer from inside Docker, set `LLM_BASE_URL=http://host.docker.internal:11434/v1`.

---

## Project Structure

```
db-agent/
├── src/
│   ├── agent.py        # ReAct loop — the core AI engine
│   ├── llm.py          # Picks the model server (Groq cloud or local Ollama) from env vars
│   ├── tools.py        # Tool definitions + execution dispatcher
│   ├── database.py     # SQLite connection + schema introspection
│   └── validator.py    # SQL safety layer (SELECT-only enforcement)
├── chat/
│   ├── views.py        # Django API endpoints
│   ├── agent_pool.py   # Lazy singleton — one agent per process
│   ├── urls.py         # URL routing
│   └── templates/chat/
│       └── index.html  # Bootstrap 5.3 chat UI
├── config/
│   ├── settings.py     # Django configuration
│   └── urls.py         # Root URL router
├── db/
│   └── seed.py         # Seeds the SQLite DB with e-commerce data
├── eval/
│   ├── gold_queries.json  # 10 benchmark Q&A pairs
│   ├── evaluate.py        # Execution accuracy scorer (strict / values / core)
│   ├── results.json       # Latest Groq run
│   ├── results_local_*.json  # Local-model runs (Qwen 2.5 7B and 3B)
│   └── kaggle/            # Runs the same scorer against local models on a free Kaggle GPU
│       ├── hf_server.py       # OpenAI-compatible server around a Hugging Face model (tool calling)
│       ├── build_bundle.py    # Packs code + database + wheels into an offline Kaggle bundle
│       └── kernel.py          # The Kaggle script: start server, run scorer, save results
├── tests/
│   ├── test_llm.py        # Config, full agent loop against a stand-in local model server, SQL safety, grounding guard
│   └── test_hf_server.py  # Tool-call parsing and the server's OpenAI protocol
├── manage.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Evaluation

Run the benchmark against 10 gold questions:

```bash
python eval/evaluate.py
```

Measures:
- **Answer rate** — did the agent produce an answer vs. hit max iterations?
- **Execution accuracy**, reported three ways because the gold queries return extra columns the questions never ask for:
  - *strict* — same values and identical column names;
  - *values* — same values, ignoring column names and order, every gold column included;
  - *core* — what was asked is right: same number of rows, every non-id column found in the gold row, extras ignored.
- **Average iterations** — how many LLM calls per question?

The scorer waits out a free tier's per-minute token cap instead of failing the question. The unit tests (`python -m unittest discover -s tests`) need no internet and no model.

### Latest result — `openai/gpt-oss-120b` on Groq, 10 questions

| Measure | Result |
|---|---|
| Answered | 10/10 |
| Strict match | 2/10 |
| Values match | 3/10 |
| Core match | 7/10 |
| Average LLM calls per question | 3.2 |

Core match was added after the first full run, once it was clear that strict matching marked correct answers wrong, so read it next to the stricter rows. Full per-question output is in `eval/results.json`.

**Known weaknesses.** In two of the three misses (Q7, Q10) the model added a "completed orders only" filter that the question did not ask for, which changes the totals. In the third (Q6, "what percentage of orders are completed?") it answered exactly what was asked (47.81%), while the gold query returns the full breakdown by status.

### Local models, same 10 questions

The same script was run against two open models that run on your own hardware, so the cloud and local numbers are directly comparable:

| Model | Where it ran | Answered | Strict | Values | Core | Avg LLM calls | Run time |
|---|---|---|---|---|---|---|---|
| `openai/gpt-oss-120b` (Groq cloud) | Groq | 10/10 | 2/10 | 3/10 | **7/10** | 3.2 | n/a (rate-limited) |
| `qwen2.5:7b` (local) | 2 × Tesla T4 | 10/10 | 1/10 | 2/10 | **6/10** | 3.8 | 228 s |
| `qwen2.5:3b` (local) | 2 × Tesla T4 | 9/10 | 1/10 | 2/10 | **4/10** | 5.6 | 474 s |

What this shows, honestly:

- A 7B model running locally gets close to the 120B cloud model on this small benchmark (6/10 against 7/10 on the lenient "core" measure). It is not better, and ten questions is a small sample, so one question either way moves the score by 10 points.
- The 3B model is noticeably weaker: it looped on one question (ten failed queries) and never queried on another.
- Neither local run was done with Ollama itself. They ran on Kaggle GPUs with no internet, through [`eval/kaggle/hf_server.py`](eval/kaggle/hf_server.py), a small server that wraps the Hugging Face weights of the same Qwen 2.5 models and speaks the same OpenAI-compatible protocol Ollama does (including ignoring `tool_choice`). The agent code path is identical; Ollama's own quantised builds may score slightly differently.
- Full per-question output: [`eval/results_local_qwen2.5_7b.json`](eval/results_local_qwen2.5_7b.json) and [`eval/results_local_qwen2.5_3b.json`](eval/results_local_qwen2.5_3b.json). To repeat the run, `python eval/kaggle/build_bundle.py --help`.

**Grounding guard.** On "how many orders per month in 2024?" the model once looked at the schema and three sample rows and then answered with numbers it had made up, never running a query. The agent now rejects any final answer from a conversation that has not yet executed a query and sends the model back to run SQL first (tested in `tests/test_llm.py`).

---

## Example Questions

| Question | SQL Complexity |
|---|---|
| Which product category has the highest total revenue? | 2-table JOIN + GROUP BY |
| Who are the top 5 customers by total spending? | JOIN + WHERE + ORDER BY |
| Which products have an average rating below 3? | HAVING clause |
| How many orders were placed each month in 2024? | SQLite date functions |
| What percentage of orders are completed? | Window functions |

---

## Requirements

```
openai>=1.40.0
django>=4.2
python-dotenv==1.0.1
sqlparse==0.5.1
```

---

## Author

**Rishabh Vishwakarma**
- GitHub: [@RishabhVishwakarma1729](https://github.com/RishabhVishwakarma1729)
- Email: rsbvishwa88@gmail.com
