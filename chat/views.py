"""
views.py — Django view functions that power the DB Agent web app.

Routes:
  GET  /              → serve the Bootstrap chat UI (index.html)
  GET  /api/health/   → liveness check (used by the frontend status dot)
  GET  /api/schema/   → return the full DB schema (loaded into the sidebar)
  POST /api/query/    → accept a natural-language question, run the agent, return JSON
"""

import json          # parse the incoming POST body
import logging       # record the real cause of an LLM failure (the user only sees a short message)
import time          # measure end-to-end latency per query

from django.http import JsonResponse          # return JSON without manually setting Content-Type
from django.shortcuts import render           # render an HTML template with context
from django.views.decorators.csrf import csrf_exempt   # allow AJAX POST without CSRF token
from django.views.decorators.http import require_GET, require_POST  # enforce HTTP method
from openai import (                          # the errors an OpenAI-compatible server can raise
    APIConnectionError, AuthenticationError, NotFoundError, OpenAIError,
    PermissionDeniedError, RateLimitError,
)

from src.llm import describe_config   # which provider/model is configured (never exposes the key)

from .agent_pool import pool   # lazy singleton — creates Database + Agent on first use

logger = logging.getLogger(__name__)  # records the real cause of a failure; the user only sees a short message


def index(request):  # serves the chat page
    """Serve the single-page Bootstrap chat UI."""
    return render(request, "chat/index.html")  # send the Bootstrap chat page to the browser


@require_GET   # reject POST/PUT/DELETE with 405 Method Not Allowed
def api_health(request):  # the page pings this on load to show the green dot
    """
    Liveness endpoint — the frontend pings this on page load to show the green dot.
    Returns the model the agent will really use (from src/llm.py) so the header
    badge can never drift out of sync with the code.
    """
    info = describe_config()  # which model is actually configured
    return JsonResponse({  # status plus model and provider for the header badge
        "status": "ok",
        "model": info["model"],
        "provider": info["provider"],
    })


@require_GET
def api_schema(request):  # feeds the schema sidebar
    """
    Return the full database schema as a plain-text string.
    The sidebar <pre> block renders this so the user can see all tables/columns.
    Only the database is needed here, so this works even if the LLM is not set up.
    """
    return JsonResponse({"schema": pool.get_db().get_schema()})  # only the database is needed here, not the LLM


@csrf_exempt   # AJAX from the same-origin page — CSRF protection not needed here
@require_POST  # only POST is valid — GET would be confusing for a query endpoint
def api_query(request):  # the main endpoint: a question goes in, an answer comes out
    """
    Accept a natural-language question, run it through the ReAct agent, return JSON.

    Request body (JSON):
        { "question": "Who are the top 5 customers by spending?", "session_id": "abc-123" }

    session_id groups a conversation so follow-up questions ("now break that down
    by month") can refer back to earlier turns. The frontend generates one UUID
    per browser tab and reuses it until the user starts a "New chat".

    Response body (JSON):
        {
            "answer":      "The top 5 customers are ...",
            "sql_queries": ["SELECT ..."],
            "data":        [{"name": "Alice", "total": 999.0}, ...],
            "plan":        ["Find revenue by category", "Compare to last year"],
            "iterations":  3,
            "success":     true,
            "latency_ms":  1234.5
        }
    """
    # ── Parse request body ────────────────────────────────────────────────────
    try:
        body = json.loads(request.body)    # request.body is bytes — json.loads handles it
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body."}, status=400)  # 400 means the caller sent something we cannot read

    question   = (body.get("question") or "").strip()      # clean up leading/trailing whitespace
    session_id = (body.get("session_id") or "default").strip()[:100]  # cap length defensively

    # ── Validate the question length ──────────────────────────────────────────
    if len(question) < 3:
        return JsonResponse({"error": "Question must be at least 3 characters."}, status=400)  # too short to be a real question
    if len(question) > 1000:  # protect the model from huge inputs
        return JsonResponse({"error": "Question too long (max 1000 chars)."}, status=400)  # 400 with the reason

    # ── Run the agent ─────────────────────────────────────────────────────────
    try:
        p = pool.get()                     # get the shared agent instance (needs a valid LLM setup)
    except RuntimeError as e:
        # e.g. no GROQ_API_KEY and no local model chosen — say exactly what to fix.
        logger.error("LLM is not configured: %s", e)
        return JsonResponse({"error": str(e)}, status=503)  # 503 = service unavailable, with the fix in plain English
    cfg = p.agent.config                  # provider, model and address, for clear error messages
    t0 = time.perf_counter()              # start the clock
    try:  # run the agent; each kind of model failure is handled below
        result = p.agent.query(question, session_id=session_id)  # ReAct loop — may take several seconds
    except RateLimitError:
        # Free tiers cap tokens per day — surface a clean message instead of
        # a raw 500 page, which is the difference between "demo looks broken"
        # and "demo explains itself" when someone hits the quota.
        logger.warning("LLM rate limit reached (%s)", cfg.label)
        return JsonResponse(  # rate limit reached: tell the user to wait a bit
            {"error": "The model's rate limit was reached. Please try again in a few minutes."},
            status=503,
        )
    except APIConnectionError:
        logger.exception("Cannot reach the LLM server at %s", cfg.base_url)  # log the full error for us; the user gets a short message
        hint = " Start your local model server first (for Ollama: `ollama serve`)." if cfg.provider == "local" else ""  # for a local model, remind them to start the model server
        return JsonResponse(  # 503 with the address we tried to reach
            {"error": f"Cannot reach the LLM server at {cfg.base_url}.{hint}"},
            status=503,
        )
    except (AuthenticationError, PermissionDeniedError):
        logger.exception("LLM server rejected the credentials (%s)", cfg.label)  # log it (the key itself is never printed)
        return JsonResponse(  # tell the user the key was refused
            {"error": "The LLM server rejected the API key. Check GROQ_API_KEY / LLM_API_KEY."},
            status=503,
        )
    except NotFoundError:
        # This is what a retired model looks like (Groq removed llama-3.3-70b-versatile).
        # It used to be reported as a vague "provider unavailable", which hid the real fix.
        logger.exception("Model %s was not found on %s", cfg.model, cfg.base_url)
        return JsonResponse(  # say which model is missing and how to fix it
            {"error": f"The model '{cfg.model}' is not available from the provider — it may have been "
                      f"retired. Set LLM_MODEL to a current model."},
            status=503,
        )
    except OpenAIError:
        logger.exception("Unexpected LLM failure (%s)", cfg.label)  # anything else the model server did wrong
        return JsonResponse(  # generic message; the details are in the log
            {"error": "The LLM provider returned an error. Please try again shortly."},
            status=503,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)   # convert to milliseconds

    # ── Return structured JSON to the frontend ────────────────────────────────
    return JsonResponse({
        "answer":      result.answer,       # plain-English answer from the LLM
        "sql_queries": result.sql_queries,  # list of SELECT queries the agent ran
        "data":        result.data,         # last query's result rows (rendered as table in UI)
        "plan":        result.plan,         # ordered sub-steps the agent announced, if any
        "iterations":  result.iterations,   # number of LLM calls (shows agent reasoning depth)
        "success":     result.success,      # False if agent hit MAX_ITERATIONS
        "latency_ms":  latency_ms,          # total wall-clock time for this request
    })


@csrf_exempt
@require_POST
def api_reset(request):  # the 'New chat' button: forget one conversation
    """
    Drop a conversation's history — called when the user starts a "New chat".

    Request body (JSON): { "session_id": "abc-123" }
    """
    try:  # read the request body
        body = json.loads(request.body)  # parse the JSON the browser sent
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body."}, status=400)  # the body was not valid JSON

    session_id = (body.get("session_id") or "").strip()[:100]  # which chat to forget (length capped like in api_query)
    if session_id:  # ignore an empty id
        p = pool.get()  # make sure the agent exists
        p.agent.reset_session(session_id)  # drop that chat's history

    return JsonResponse({"status": "ok"})  # always report success
