"""
agent_pool.py — Lazy singleton for the Database and DatabaseAgent.

Why a singleton?
  Creating an LLM client and opening a DB connection on every HTTP request would
  be slow and wasteful. Instead, we initialise once on the first request and reuse
  the same objects for the lifetime of the Django process.

Thread safety note:
  Two concurrent first-requests could both enter the if-None block and create two
  agents. For a single-worker dev/portfolio server this is harmless — the second
  assignment just overwrites the first with an identical object. For multi-worker
  production, a threading.Lock() would be needed.
"""

from src.database import Database        # our SQLite connection wrapper
from src.agent import DatabaseAgent      # the ReAct agent loop


class _Pool:  # holds the one shared database and agent
    """
    Internal pool class — only one instance (pool) is exported from this module.
    Holds references to the shared Database and DatabaseAgent objects.
    """

    def __init__(self):  # nothing is created until first use (lazy)
        self.db: Database | None = None          # SQLite wrapper (initialised on first use)
        self.agent: DatabaseAgent | None = None  # ReAct agent (initialised on first use)

    def get_db(self) -> Database:  # database only: no LLM needed
        """
        Return the shared Database without touching the LLM. The schema sidebar uses
        this, so it still loads even when the model is misconfigured or unreachable.
        """
        if self.db is None:  # first use
            self.db = Database()                 # open the SQLite file
        return self.db  # reuse the same connection wrapper

    def get(self) -> "_Pool":  # database plus agent
        """
        Return self after ensuring both db and agent are initialised.
        Calling get() multiple times is safe — subsequent calls are a cheap None check.
        Raises RuntimeError (with a plain-English fix) if no LLM is configured.
        """
        if self.agent is None:  # first use: build the agent (this reads the LLM settings)
            self.agent = DatabaseAgent(db=self.get_db())  # create the LLM client + validator
        return self  # callers use pool.get().agent and .db


# Module-level singleton — imported directly by views.py
pool = _Pool()
