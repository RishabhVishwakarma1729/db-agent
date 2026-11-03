"""
Evaluation script — runs gold questions through the agent and measures:
  • execution accuracy  (agent SQL returns the same VALUES as the gold SQL)
  • answer rate         (agent produced an answer vs hit max iterations)
  • average iterations

Three accuracy numbers are reported, from strictest to most lenient:
  • "strict match"  — same rows AND identical column names. This was the only rule
                      originally; it marks a correct answer wrong whenever the model
                      picks a different alias ("total_revenue" instead of "revenue").
  • "values match"  — same rows of values, ignoring row order, column order and column
                      names, and including every column the gold query returns.
  • "core match"    — the agent's answer is right if every non-id column it returned is
                      found in the matching gold row and the row count is equal. The gold
                      queries return extra columns the question never asked for (an order
                      count, a category), so a model that answers exactly what was asked
                      loses points under the first two rules. "Core match" does not penalise
                      that, nor an extra id column. It was added after the first full run,
                      once those cases showed up, so read it together with the stricter two.

Usage:
  python eval/evaluate.py

Which model is tested comes from the same environment variables as the app
(LLM_PROVIDER / LLM_MODEL / GROQ_API_KEY — see .env.example), so the same script
scores a cloud model and a local one. Set EVAL_PAUSE_SECONDS=5 to slow the run down
if a free tier rate-limits you.
"""
import json                    # load gold_queries.json and write results.json
import os                      # read EVAL_PAUSE_SECONDS
import sys                     # used to extend the import path below
import time                    # optional pause between questions
from collections import Counter    # multiset of rows: order-insensitive but duplicate-aware
from pathlib import Path       # cross-platform path handling

# This script lives in eval/, but imports from src/ at the project root —
# add the project root to sys.path so `from src...` resolves regardless of cwd.
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv   # reads GROQ_API_KEY / LLM_* settings from the .env file
load_dotenv()                    # must run before DatabaseAgent() reads os.environ

from openai import OpenAIError, RateLimitError   # failures talking to the model server

from src.database import Database      # SQLite wrapper — used to compute gold-SQL ground truth
from src.agent import DatabaseAgent    # the ReAct agent under test

GOLD_PATH = Path(__file__).parent / "gold_queries.json"   # 10 question/gold-SQL pairs


def _value(v) -> str:
    """Make one cell comparable: numbers are rounded to 2 decimals (12 == 12.0 == 12.00)."""
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return f"{float(v):.2f}"
    return str(v).strip()


def normalise_strict(rows: list[dict]) -> list[frozenset]:
    """Old rule: each row = set of (column name, value) pairs, so column names must match too."""
    return [frozenset((k, str(v)) for k, v in row.items()) for row in rows]


def normalise_values(rows: list[dict]) -> Counter:
    """
    New rule: each row = its values only, sorted so column order does not matter,
    and the whole result = a multiset of rows so row order does not matter either.
    """
    return Counter(tuple(sorted(_value(v) for v in row.values())) for row in rows)


def core_match(gold_rows: list[dict], agent_rows: list[dict]) -> bool:
    """
    Lenient screen: same number of rows, and for each agent row every value in its
    non-id columns is found in one (distinct) gold row. Extra columns in the gold row
    and extra id columns in the agent row are both ignored. See the module docstring.
    """
    if not gold_rows or not agent_rows or len(gold_rows) != len(agent_rows):
        return False
    unmatched = [Counter(_value(v) for v in row.values()) for row in gold_rows]   # gold rows still available
    for row in agent_rows:
        values = Counter(_value(v) for col, v in row.items()
                         if col.lower() != "id" and not col.lower().endswith("_id"))
        if not values:
            return False
        for i, gold_values in enumerate(unmatched):
            if not (values - gold_values):          # every agent value is accounted for by this gold row
                unmatched.pop(i)
                break
        else:
            return False
    return True


def run_evaluation() -> None:
    db = Database()                # one shared SQLite connection wrapper for all 10 questions
    agent = DatabaseAgent(db=db)   # one shared agent — session_id below keeps questions independent
    pause = float(os.getenv("EVAL_PAUSE_SECONDS", "0") or 0)

    with open(GOLD_PATH, encoding="utf-8") as f:
        gold_set = json.load(f)    # list of {"id", "question", "gold_sql"} dicts

    results = []   # accumulate one summary dict per question, written to results.json at the end
    print(f"\nModel under test: {agent.config.label}  ({agent.config.base_url})")
    print(f"Running evaluation on {len(gold_set)} questions...\n{'='*60}")

    for item in gold_set:
        qid = item["id"]                # question number, used for logging and session_id
        question = item["question"]     # plain-English question given to the agent
        gold_sql = item["gold_sql"]     # hand-written "correct" SQL for this question

        # Ground truth via gold SQL — run the reference query against the live DB
        gold_result = db.execute(gold_sql)
        gold_rows = gold_result.data if gold_result.success else []   # empty if the gold SQL itself errors

        # Agent answer — a unique session_id per question keeps gold questions
        # independent; otherwise the new conversation-memory feature would let
        # unrelated prior questions leak into each other's context.
        # A model/server failure on one question is recorded, not fatal to the whole run.
        error = None
        try:
            for attempt in range(3):
                try:
                    response = agent.query(question, session_id=f"eval-{qid}-{attempt}")
                    break
                except RateLimitError:
                    # Free tiers cap tokens per MINUTE (Groq: 8,000 for this model, roughly one
                    # question's worth). Wait for the window to reset, then ask again.
                    if attempt == 2:
                        raise
                    print(f"     rate limit reached on Q{qid}; waiting 65 s before retrying...")
                    time.sleep(65)
            agent_rows = response.data      # rows from the agent's own last executed SELECT
            answered = response.success and bool(response.answer)   # did the agent produce any answer at all?
            iterations, sql_queries = response.iterations, response.sql_queries
        except OpenAIError as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"
            agent_rows, answered, iterations, sql_queries = [], False, 0, []

        # Execution accuracy, both ways (see the module docstring)
        both_have_rows = bool(gold_rows) and bool(agent_rows)
        values_match = both_have_rows and normalise_values(gold_rows) == normalise_values(agent_rows)
        strict_match = both_have_rows and normalise_strict(gold_rows) == normalise_strict(agent_rows)
        core = core_match(gold_rows, agent_rows)

        results.append(
            {
                "id": qid,
                "question": question,
                "answered": answered,
                "exec_match": values_match,              # same values, every gold column included
                "strict_match": strict_match,            # original metric: same values AND column names
                "core_match": core,                      # lenient: what was asked is right, extras ignored
                "iterations": iterations,                # how many LLM round-trips this question took
                "sql_queries": sql_queries,              # every SELECT the agent attempted
                "error": error,                          # set only if the model server failed
            }
        )

        # Status: ✅ values match, ☑ core answer right (extras differ), 💬 answered but wrong, ❌ no answer
        status = "✅" if values_match else ("☑ " if core else ("💬" if answered else "❌"))
        print(f"{status} Q{qid}: {question[:60]}")
        print(f"     Iterations: {iterations} | SQL attempts: {len(sql_queries)}"
              + (f" | ERROR: {error}" if error else ""))
        if sql_queries:
            print(f"     Last SQL: {sql_queries[-1][:80]}...")   # preview only — full SQL is in results.json
        print()
        if pause:
            time.sleep(pause)

    # ── Summary ────────────────────────────────────────────────────────────────
    total = len(results)
    answered_count = sum(r["answered"] for r in results)     # count of True values
    values_acc = sum(r["exec_match"] for r in results)       # same values as the gold SQL
    strict_acc = sum(r["strict_match"] for r in results)     # same values AND same column names
    core_acc = sum(r["core_match"] for r in results)         # what was asked is right, extras ignored
    avg_iter = sum(r["iterations"] for r in results) / total  # mean LLM calls per question

    print("=" * 60)
    print("EVALUATION SUMMARY")
    print(f"  Model           : {agent.config.label}")
    print(f"  Total questions : {total}")
    print(f"  Answer rate     : {answered_count}/{total} ({100*answered_count/total:.0f}%)")
    print(f"  Strict match    : {strict_acc}/{total} ({100*strict_acc/total:.0f}%)   (same values AND column names)")
    print(f"  Values match    : {values_acc}/{total} ({100*values_acc/total:.0f}%)   (same values, every gold column)")
    print(f"  Core match      : {core_acc}/{total} ({100*core_acc/total:.0f}%)   (what was asked is right; extra columns ignored)")
    print(f"  Avg iterations  : {avg_iter:.1f}")
    print("=" * 60)

    # Save results — lets you diff runs over time or inspect a failing question in detail
    out_path = Path(__file__).parent / "results.json"
    payload = {
        "model": agent.config.model,
        "provider": agent.config.provider,
        "summary": {"total": total, "answered": answered_count, "strict_match": strict_acc,
                    "values_match": values_acc, "core_match": core_acc,
                    "avg_iterations": round(avg_iter, 2)},
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to {out_path}")


if __name__ == "__main__":
    run_evaluation()   # only run when invoked directly (`python eval/evaluate.py`), not on import
