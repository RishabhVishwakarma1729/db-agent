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


def _value(v) -> str:  # make one cell comparable
    """Make one cell comparable: numbers are rounded to 2 decimals (12 == 12.0 == 12.00)."""
    if isinstance(v, bool) or v is None:  # booleans and NULLs are compared as plain text
        return str(v)  # keep them as text, e.g. 'None'
    if isinstance(v, (int, float)):  # numbers: compare by value, not by type
        return f"{float(v):.2f}"  # two decimals, so 12, 12.0 and 12.00 all match
    return str(v).strip()  # text: ignore stray spaces around it


def normalise_strict(rows: list[dict]) -> list[frozenset]:  # the original strict rule (column names must match too)
    """Old rule: each row = set of (column name, value) pairs, so column names must match too."""
    return [frozenset((k, str(v)) for k, v in row.items()) for row in rows]  # each row becomes a set of (column, value) pairs


def normalise_values(rows: list[dict]) -> Counter:  # the fairer rule: only the values matter
    """
    New rule: each row = its values only, sorted so column order does not matter,
    and the whole result = a multiset of rows so row order does not matter either.
    """
    return Counter(tuple(sorted(_value(v) for v in row.values())) for row in rows)  # sort each row's values, then count how many identical rows there are


def core_match(gold_rows: list[dict], agent_rows: list[dict]) -> bool:  # lenient check: was what the question asked for answered correctly?
    """
    Lenient screen: same number of rows, and for each agent row every value in its
    non-id columns is found in one (distinct) gold row. Extra columns in the gold row
    and extra id columns in the agent row are both ignored. See the module docstring.
    """
    if not gold_rows or not agent_rows or len(gold_rows) != len(agent_rows):  # no rows, or a different number of rows, means a different answer
        return False  # so it cannot match
    unmatched = [Counter(_value(v) for v in row.values()) for row in gold_rows]   # gold rows still available
    for row in agent_rows:  # check each of the agent's rows
        values = Counter(_value(v) for col, v in row.items()  # its values, ignoring id columns
                         if col.lower() != "id" and not col.lower().endswith("_id"))
        if not values:  # nothing left once the ids are dropped
            return False  # so there is nothing to compare
        for i, gold_values in enumerate(unmatched):  # look for an unused gold row that contains all of these values
            if not (values - gold_values):          # every agent value is accounted for by this gold row
                unmatched.pop(i)  # use up that gold row so it cannot match twice
                break  # this agent row is accounted for, move to the next one
        else:
            return False  # no gold row fits this agent row
    return True  # every agent row matched a different gold row


def run_evaluation() -> None:  # run every gold question and print and save the scores
    db = Database()                # one shared SQLite connection wrapper for all 10 questions
    agent = DatabaseAgent(db=db)   # one shared agent — session_id below keeps questions independent
    pause = float(os.getenv("EVAL_PAUSE_SECONDS", "0") or 0)  # optional pause between questions (for free-tier rate limits)

    with open(GOLD_PATH, encoding="utf-8") as f:  # load the gold questions
        gold_set = json.load(f)    # list of {"id", "question", "gold_sql"} dicts

    results = []   # accumulate one summary dict per question, written to results.json at the end
    print(f"\nModel under test: {agent.config.label}  ({agent.config.base_url})")  # say which model is being tested
    print(f"Running evaluation on {len(gold_set)} questions...\n{'='*60}")  # announce the start

    for item in gold_set:  # one question at a time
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
        try:  # a model-server failure on one question must not stop the whole run
            for attempt in range(3):  # up to three tries per question
                try:  # ask the agent
                    response = agent.query(question, session_id=f"eval-{qid}-{attempt}")  # a new session id on every try, so a retry starts from a clean chat
                    break  # it worked, stop retrying
                except RateLimitError:
                    # Free tiers cap tokens per MINUTE (Groq: 8,000 for this model, roughly one
                    # question's worth). Wait for the window to reset, then ask again.
                    if attempt == 2:
                        raise  # third failure: give up and record the error
                    print(f"     rate limit reached on Q{qid}; waiting 65 s before retrying...")  # tell the user we are waiting
                    time.sleep(65)  # wait for the per-minute token window to reset
            agent_rows = response.data      # rows from the agent's own last executed SELECT
            answered = response.success and bool(response.answer)   # did the agent produce any answer at all?
            iterations, sql_queries = response.iterations, response.sql_queries  # remember how many steps and which SQL were used
        except OpenAIError as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"  # record what went wrong, shortened
            agent_rows, answered, iterations, sql_queries = [], False, 0, []  # a question that errored counts as unanswered, with no rows

        # Execution accuracy, both ways (see the module docstring)
        both_have_rows = bool(gold_rows) and bool(agent_rows)
        values_match = both_have_rows and normalise_values(gold_rows) == normalise_values(agent_rows)  # same values as the gold result?
        strict_match = both_have_rows and normalise_strict(gold_rows) == normalise_strict(agent_rows)  # same values and the same column names?
        core = core_match(gold_rows, agent_rows)  # was the core answer right?

        results.append(  # keep this question's outcome for the summary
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
        print(f"{status} Q{qid}: {question[:60]}")  # one line per question
        print(f"     Iterations: {iterations} | SQL attempts: {len(sql_queries)}"  # how many model calls it took (and any error)
              + (f" | ERROR: {error}" if error else ""))
        if sql_queries:  # show the last SQL the agent tried
            print(f"     Last SQL: {sql_queries[-1][:80]}...")   # preview only — full SQL is in results.json
        print()  # a blank line between questions
        if pause:  # pause only if one was asked for
            time.sleep(pause)  # give the rate-limit window time to reset

    # ── Summary ────────────────────────────────────────────────────────────────
    total = len(results)
    answered_count = sum(r["answered"] for r in results)     # count of True values
    values_acc = sum(r["exec_match"] for r in results)       # same values as the gold SQL
    strict_acc = sum(r["strict_match"] for r in results)     # same values AND same column names
    core_acc = sum(r["core_match"] for r in results)         # what was asked is right, extras ignored
    avg_iter = sum(r["iterations"] for r in results) / total  # mean LLM calls per question

    print("=" * 60)  # divider line
    print("EVALUATION SUMMARY")  # title
    print(f"  Model           : {agent.config.label}")  # which model was tested
    print(f"  Total questions : {total}")  # how many questions
    print(f"  Answer rate     : {answered_count}/{total} ({100*answered_count/total:.0f}%)")  # how many got an answer at all
    print(f"  Strict match    : {strict_acc}/{total} ({100*strict_acc/total:.0f}%)   (same values AND column names)")  # the strictest score
    print(f"  Values match    : {values_acc}/{total} ({100*values_acc/total:.0f}%)   (same values, every gold column)")  # the middle score
    print(f"  Core match      : {core_acc}/{total} ({100*core_acc/total:.0f}%)   (what was asked is right; extra columns ignored)")  # the most lenient score
    print(f"  Avg iterations  : {avg_iter:.1f}")  # average number of model calls per question
    print("=" * 60)  # closing divider

    # Save results — lets you diff runs over time or inspect a failing question in detail
    out_path = Path(__file__).parent / "results.json"
    payload = {  # everything that is saved to results.json
        "model": agent.config.model,
        "provider": agent.config.provider,
        "summary": {"total": total, "answered": answered_count, "strict_match": strict_acc,
                    "values_match": values_acc, "core_match": core_acc,
                    "avg_iterations": round(avg_iter, 2)},
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:  # write the results file
        json.dump(payload, f, indent=2, ensure_ascii=False)  # pretty-printed so changes show up clearly in Git
    print(f"\nDetailed results saved to {out_path}")  # tell the user where the file is


if __name__ == "__main__":  # run only when executed directly
    run_evaluation()   # only run when invoked directly (`python eval/evaluate.py`), not on import
