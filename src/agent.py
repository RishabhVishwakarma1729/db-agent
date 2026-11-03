"""
agent.py — Core ReAct agent loop built from scratch using the OpenAI-style function-calling API.

ReAct (Reasoning + Acting) is an agentic pattern where the LLM alternates between:
  - Reasoning: deciding which tool to call next
  - Acting: executing the tool and observing the result
The loop continues until the LLM produces a final text answer (no more tool calls).

The loop does not care where the model runs. src/llm.py picks a cloud model (Groq)
or a local one (for example Ollama) from environment variables.
"""

import json                          # parse tool-call arguments from the LLM response
from collections import OrderedDict  # LRU-style eviction for the session store
from dataclasses import dataclass, field, replace  # lightweight value objects (no ORM needed)

from openai import BadRequestError   # raised when the server rejects a request (e.g. a malformed tool call)

from src.database import Database    # our SQLite connection layer
from src.llm import LLMConfig, load_config, make_client   # which model to call, and how
from src.validator import SQLValidator   # blocks destructive SQL before execution
from src.tools import TOOL_DEFINITIONS, execute_tool  # tool schemas + dispatcher

# Safety cap: stop the loop after this many LLM calls to avoid infinite loops
MAX_ITERATIONS = 10

# Grounding guard. Some models (seen with gpt-oss-120b on "how many orders per month?")
# look at the schema and three sample rows, then answer with numbers they made up and
# never run a query. If a conversation has not executed a single run_sql yet and the
# model tries to give a final answer, we send this reminder instead of accepting it.
# At most MAX_NUDGES reminders per question; the reminder is removed from the stored
# history afterwards so it never confuses a follow-up question.
NUDGE_TEXT = ("You have not queried the database yet, so any numbers in your answer would be guesses. "
              "Call run_sql with a SELECT that answers the question, then reply using its real results.")
MAX_NUDGES = 2  # at most two reminders per question, then accept whatever comes

# Conversation memory bounds — keeps per-session history from growing unbounded
# in this single-process, in-memory store (fine for a portfolio demo; a real
# deployment would move this to Redis/a DB with TTLs).
MAX_HISTORY_TURNS = 6       # user turns kept per session before the oldest is dropped
MAX_SESSIONS = 200          # oldest session is evicted once this many are active

# System prompt tells the LLM its role, available tools, and rules for using them
SYSTEM_PROMPT = """\
You are an expert SQL data analyst. Users ask you questions in plain English and \
you answer them by querying a SQLite database.

You have four tools:
  • report_plan       — announce an ordered plan before a multi-part question
  • get_schema        — full database schema with tables, columns, FK relationships
  • get_sample_rows   — preview 3 rows of any table to understand data format
  • run_sql           — execute a SELECT query; returns rows or an error message

Working rules:
1. For multi-part or open-ended questions (e.g. "give me a report on...", \
   "analyze...", "break down..."), call report_plan ONCE at the very start \
   with your ordered list of sub-steps, before any other tool call. Skip this \
   for simple single-fact questions.
2. Call get_schema first when you do not know the table/column names.
3. Call get_sample_rows when you need to see how values are formatted \
   (e.g. date format, capitalisation of enums).
4. Write efficient, correct SQLite-compatible SELECT queries only.
5. If run_sql returns an error, carefully read it, fix the SQL, and retry — \
   do not give up after the first failure.
6. Aggregate large result sets in SQL (GROUP BY, COUNT, SUM) — avoid returning \
   thousands of raw rows.
7. When you have enough data to answer, stop calling tools and reply in plain \
   English. Highlight key numbers. Be concise.
8. If the question cannot be answered from the available data, say so clearly.
9. This conversation may continue across follow-up questions (e.g. "now break \
   that down by month"). Use the prior turns in this conversation to resolve \
   references like "that", "those", or "the same customers" instead of asking \
   the user to repeat themselves.
"""


@dataclass
class AgentResponse:  # what the agent hands back to the web layer
    """Structured result returned to the Django view after the agent finishes."""
    answer: str                                      # final plain-English answer from the LLM
    sql_queries: list[str] = field(default_factory=list)  # every SELECT the agent executed
    data: list[dict] = field(default_factory=list)   # last query's result rows (shown in UI table)
    plan: list[str] = field(default_factory=list)    # ordered sub-steps the agent announced, if any
    iterations: int = 0                              # how many LLM calls were made
    success: bool = True                             # False if the agent hit max iterations
    error: str | None = None                         # machine-readable error code if success=False


class DatabaseAgent:  # the ReAct agent: owns the model client and each chat's memory
    """
    Wraps an LLM (cloud or local) in a ReAct loop that can query an SQLite database.

    On each iteration:
      1. Send the full conversation history to the LLM.
      2. If the LLM returns tool calls → execute them, append results, loop again.
      3. If the LLM returns plain text → that is the final answer, return it.
    """

    def __init__(self, db: Database | None = None, model: str | None = None,  # set up the database, the validator and the model client
                 config: LLMConfig | None = None):
        self.db = db or Database()              # reuse an existing DB connection or create one
        self.validator = SQLValidator()          # validates every query before it runs
        # Which model and server to use comes from environment variables (src/llm.py).
        # `config` lets tests or other callers pass their own; `model` overrides just the name.
        self.config = config or load_config()
        if model:  # the caller asked for one specific model name
            self.config = replace(self.config, model=model)  # keep every other setting, swap only the name
        self.client = make_client(self.config)   # OpenAI-compatible client for Groq or a local server
        self.model = self.config.model  # remember the name that goes into each request

        # Per-session conversation history so follow-up questions ("now break that
        # down by month") can refer back to earlier turns. OrderedDict gives us
        # cheap LRU eviction once MAX_SESSIONS is exceeded — see _get_history().
        self.sessions: OrderedDict[str, list[dict]] = OrderedDict()

    def _get_history(self, session_id: str) -> list[dict]:  # find (or start) the message list for one chat
        """Fetch (or create) the message history for a session, evicting the oldest if full."""
        if session_id in self.sessions:  # this chat already exists
            self.sessions.move_to_end(session_id)   # mark as most-recently-used
            return self.sessions[session_id]  # hand back the same list so new turns are added to it

        if len(self.sessions) >= MAX_SESSIONS:  # too many chats are kept in memory
            self.sessions.popitem(last=False)        # evict the least-recently-used session

        history = [{"role": "system", "content": SYSTEM_PROMPT}]  # every chat starts with just the system prompt
        self.sessions[session_id] = history  # store it under this chat's id
        return history  # ready for the first user message

    def reset_session(self, session_id: str) -> None:  # used by the 'New chat' button
        """Drop a session's history — used by the UI's "New chat" action."""
        self.sessions.pop(session_id, None)  # forget the chat; do nothing if it does not exist

    def query(self, question: str, session_id: str = "default") -> AgentResponse:  # answer one question (this runs the whole ReAct loop)
        """
        Run the full ReAct loop for a user question and return a structured response.

        Args:
            question:   plain-English question from the user (e.g. "top 5 customers by spend")
            session_id: identifies which conversation this question belongs to, so
                        follow-up questions see prior turns. Defaults to a single
                        shared session for callers that don't track one.

        Returns:
            AgentResponse with the answer, SQL queries used, and result data.
        """
        # Reuse this session's prior turns (or start a fresh one with just the
        # system prompt) so the LLM can resolve references to earlier answers.
        messages = self._get_history(session_id)
        messages.append({"role": "user", "content": question})  # add the user's question to this chat's history

        sql_queries: list[str] = []   # collect every SQL query executed during this run
        last_data: list[dict] = []    # keep track of the most recent result rows for the UI
        plan: list[str] = []          # ordered sub-steps the agent announced, if any

        # Whether this session has ever actually executed a tool. If not, the
        # very first response below is forced to be a real tool call (see
        # tool_choice logic in the loop) — otherwise the model can (and
        # sometimes does) skip straight to a plain-text answer that just
        # narrates "I'll call get_schema..." without truly calling it, then
        # guesses at table/column names instead of using the real schema.
        has_tool_context = any(m["role"] == "tool" for m in messages)

        # Has this conversation ever actually run a SQL query? (The grounding guard
        # below only applies until it has, so follow-up questions are not nagged.)
        had_sql_before = any(
            tc["function"]["name"] == "run_sql"
            for m in messages if m["role"] == "assistant"
            for tc in m.get("tool_calls", [])
        )
        ran_sql = False      # did THIS question run a query yet?
        nudges = 0           # how many grounding reminders have been sent for this question
        force_next = False   # require a real tool call on the next round (set after a reminder)

        # ── ReAct loop ────────────────────────────────────────────────────────
        for iteration in range(MAX_ITERATIONS):
            # Only force a tool call on the first turn of a session with no
            # prior grounding — once real schema/data is in context (this turn
            # or an earlier one), let the model decide freely, including
            # answering a follow-up from memory with no new tool call at all.
            # A grounding reminder (see NUDGE_TEXT) also forces the next call.
            force_tool_call = (iteration == 0 and not has_tool_context) or force_next
            force_next = False  # a reminder only forces ONE round, so reset it

            # Send the full conversation history to the LLM
            try:
                response = self.client.chat.completions.create(  # ask the model for its next step
                    model=self.model,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,   # tell the LLM which tools are available
                    tool_choice="required" if force_tool_call else "auto",  # see comment above
                    temperature=0,            # deterministic output — SQL needs to be consistent
                    max_tokens=4096,          # generous token budget for complex multi-step queries
                )
            except BadRequestError as e:
                # Groq occasionally rejects a malformed tool call the model emitted
                # (code "tool_use_failed") before we ever see a message to recover
                # from. Retry once forcing plain text so one bad generation can't
                # crash the whole request. (Local servers don't use this code, so
                # for them the original error is re-raised.)
                if getattr(e, "code", None) != "tool_use_failed" and \
                   "tool_use_failed" not in str(e):
                    raise  # any other kind of bad request is a real error
                response = self.client.chat.completions.create(  # retry once, telling the model to reply in plain text
                    model=self.model,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="none",       # force a plain-text reply this round
                    temperature=0,
                    max_tokens=4096,
                )

            choice = response.choices[0]   # Groq always returns at least one choice
            msg = choice.message           # the assistant's reply (may contain tool_calls)

            # ── No tool calls → LLM has produced its final answer ─────────────
            if not msg.tool_calls:
                # Grounding guard: refuse an answer that never touched the data.
                if not ran_sql and not had_sql_before and nudges < MAX_NUDGES:
                    nudges += 1  # count this reminder (the cap is MAX_NUDGES)
                    messages.append({"role": "user", "content": NUDGE_TEXT})  # remind the model to run SQL before answering
                    force_next = True  # make the next round a real tool call
                    continue  # throw away the draft answer and ask the model again

                messages.append({"role": "assistant", "content": msg.content or ""})  # store the accepted answer in the chat memory
                messages[:] = [m for m in messages if m.get("content") != NUDGE_TEXT]   # keep history clean
                self._trim_history(messages)  # stop the memory growing forever
                return AgentResponse(  # hand the finished answer back
                    answer=msg.content or "No answer generated.",
                    sql_queries=sql_queries,
                    data=last_data,
                    plan=plan,
                    iterations=iteration + 1,
                    success=True,
                )

            # ── Append the assistant's message (with tool_calls) to history ───
            # We must serialize tool_calls to plain dicts — the API expects that format
            assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
            assistant_msg["tool_calls"] = [  # copy each tool call into the plain-dict form the API expects
                {
                    "id": tc.id,           # unique ID used to match the tool result back
                    "type": "function",
                    "function": {
                        "name": tc.function.name,        # e.g. "run_sql"
                        "arguments": tc.function.arguments,  # JSON string of kwargs
                    },
                }
                for tc in msg.tool_calls
            ]
            messages.append(assistant_msg)  # record what the model asked for before running it

            # ── Execute each tool and feed the results back to the LLM ────────
            for tc in msg.tool_calls:
                # Parse the JSON arguments the LLM sent (e.g. {"query": "SELECT ..."})
                try:
                    args = json.loads(tc.function.arguments)  # the model sends its arguments as a JSON string
                except json.JSONDecodeError:
                    args = {}   # fall back to empty dict if the LLM sends malformed JSON

                # Dispatch to the correct tool handler (get_schema / get_sample_rows / run_sql)
                result = execute_tool(tc.function.name, args, self.db, self.validator)

                # Track SQL queries and the latest data rows for the UI
                if tc.function.name == "run_sql":
                    ran_sql = True                               # this question is now grounded in real data
                    if "query" in args:  # only keep a real SQL query
                        sql_queries.append(args["query"])    # save each executed SQL
                    if result.get("data"):  # keep the newest non-empty result for the UI table
                        last_data = result["data"]           # overwrite with latest rows

                # Surface the agent's announced plan so the UI can show it as a
                # distinct "reasoning" artifact, separate from the SQL it runs.
                # steps arrives as a " | "-delimited string (see tools.py) — a
                # flat string is far less likely to trip up the model's
                # function-calling than a nested array parameter.
                if tc.function.name == "report_plan":
                    plan.extend(  # split the ' | '-separated steps into a list
                        step.strip() for step in args.get("steps", "").split("|") if step.strip()
                    )

                # Append the tool result so the LLM can read it on the next iteration
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,               # must match the assistant's call ID
                        "content": json.dumps(result, default=str),  # serialize to JSON string
                    }
                )

        # ── Reached MAX_ITERATIONS without a final answer ────────────────────
        messages[:] = [m for m in messages if m.get("content") != NUDGE_TEXT]   # keep history clean
        self._trim_history(messages)  # still tidy the memory before giving up
        return AgentResponse(  # tell the caller we ran out of steps
            answer="Reached the maximum number of reasoning steps without a final answer. "
                   "Please try rephrasing your question.",
            sql_queries=sql_queries,
            data=last_data,
            plan=plan,
            iterations=MAX_ITERATIONS,
            success=False,
            error="max_iterations_reached",
        )

    @staticmethod
    def _trim_history(messages: list[dict]) -> None:  # cap how much of one chat is stored
        """
        Cap a session's stored history in place, keeping the system prompt plus
        only the most recent MAX_HISTORY_TURNS user turns. Trims at user-message
        boundaries (never mid-turn) so an assistant's tool_calls are never
        separated from their matching tool-result messages, which the Groq/OpenAI
        API requires to stay adjacent.
        """
        user_indices = [i for i, m in enumerate(messages) if m["role"] == "user"]  # positions of every user message in the chat
        if len(user_indices) > MAX_HISTORY_TURNS:  # more turns are stored than allowed
            cutoff = user_indices[-MAX_HISTORY_TURNS]   # start of the oldest turn to keep
            del messages[1:cutoff]                      # keep system prompt, drop older turns
