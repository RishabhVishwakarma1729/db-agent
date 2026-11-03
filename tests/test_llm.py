"""
Tests for the LLM layer. They need no internet and no real model:

  • TestConfig       — environment variables pick the right provider/model/address.
  • TestLocalServer  — a tiny stand-in for a local model server (it speaks the same
                       OpenAI-compatible protocol as Ollama) drives the real agent loop
                       end to end: schema → SQL → answer.
  • TestSafety       — a "model" that tries to DROP a table is stopped by the validator.
  • TestUnreachable  — a dead server surfaces as a clear connection error.

Run from the project root:   python -m unittest discover -s tests -v
"""
import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))   # so `from src...` works from any folder

from openai import APIConnectionError

from src.agent import NUDGE_TEXT, DatabaseAgent
from src.database import Database
from src.llm import DEFAULT_MODELS, load_config


class TestConfig(unittest.TestCase):
    def test_key_present_means_groq_with_current_default_model(self):
        cfg = load_config({"GROQ_API_KEY": "gsk_x"})
        self.assertEqual((cfg.provider, cfg.model), ("groq", DEFAULT_MODELS["groq"]))
        self.assertEqual(cfg.base_url, "https://api.groq.com/openai/v1")
        self.assertNotIn("llama-3.3-70b-versatile", cfg.model)   # the retired model must not be the default

    def test_no_key_means_local_ollama(self):
        cfg = load_config({})
        self.assertEqual(cfg.provider, "local")
        self.assertEqual(cfg.base_url, "http://localhost:11434/v1")
        self.assertEqual(cfg.model, DEFAULT_MODELS["local"])
        self.assertEqual(cfg.timeout, 600.0)   # small local models are slow on a CPU

    def test_explicit_settings_win(self):
        cfg = load_config({"GROQ_API_KEY": "k", "LLM_PROVIDER": "local", "LLM_MODEL": "qwen2.5:3b",
                           "LLM_BASE_URL": "http://box:1234/v1/", "LLM_TIMEOUT": "30"})
        self.assertEqual((cfg.provider, cfg.model, cfg.base_url, cfg.timeout),
                         ("local", "qwen2.5:3b", "http://box:1234/v1", 30.0))   # trailing slash removed

    def test_old_groq_model_variable_still_honoured(self):
        self.assertEqual(load_config({"GROQ_API_KEY": "k", "GROQ_MODEL": "some-model"}).model, "some-model")

    def test_bad_setups_explain_themselves(self):
        for env in ({"LLM_PROVIDER": "groq"}, {"LLM_PROVIDER": "bogus"}, {"LLM_TIMEOUT": "soon"}):
            with self.assertRaises(RuntimeError):
                load_config(env)

    def test_label_never_contains_the_key(self):
        self.assertNotIn("gsk_secret", load_config({"GROQ_API_KEY": "gsk_secret"}).label)


def _make_handler(sql: str, seen: list, guess_first: bool = False):
    """A fake model server: asks for the schema, then runs `sql`, then reports what the tool returned.

    With guess_first=True it behaves like a careless model: right after the schema it answers with a
    made-up number instead of running SQL, and only runs the SQL once the agent reminds it to."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # keep test output quiet
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            messages = body["messages"]
            last = messages[-1]
            if last["role"] == "user" and last["content"] == NUDGE_TEXT:    # reminded: now do the real work
                message = _tool_call("run_sql", {"query": sql})
            elif last["role"] == "user":                    # step 1: ask for the schema
                message = _tool_call("get_schema", {})
            elif last["role"] == "tool" and \
                    messages[-2]["tool_calls"][0]["function"]["name"] == "get_schema":   # step 2
                if guess_first:                             # careless model: answer without any SQL
                    message = {"role": "assistant", "content": "There are 99 customers."}
                else:                                       # careful model: run the SQL
                    message = _tool_call("run_sql", {"query": sql})
            else:                                           # step 3: answer from the tool result
                result = json.loads(last["content"])
                answer = f"Done. rows={result.get('data')} error={result.get('error')}"
                message = {"role": "assistant", "content": answer}
            payload = {"id": "chatcmpl-test", "object": "chat.completion", "created": 0,
                       "model": body["model"],
                       "choices": [{"index": 0, "message": message,
                                    "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def _tool_call(name: str, args: dict) -> dict:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": f"call_{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


class _ServerCase(unittest.TestCase):
    """Starts a fake local model server and a throw-away database for each test."""
    SQL = "SELECT COUNT(*) AS n FROM customers"
    GUESS_FIRST = False

    def setUp(self):
        self.seen: list = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.SQL, self.seen, self.GUESS_FIRST))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "t.db")
        con = sqlite3.connect(self.db_path)
        con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        con.executemany("INSERT INTO customers (name) VALUES (?)", [("Ann",), ("Bo",), ("Cy",)])
        con.commit()
        con.close()
        port = self.server.server_address[1]
        self.cfg = load_config({"LLM_PROVIDER": "local", "LLM_BASE_URL": f"http://127.0.0.1:{port}/v1",
                                "LLM_MODEL": "fake-local-model", "LLM_TIMEOUT": "20"})

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def agent(self) -> DatabaseAgent:
        return DatabaseAgent(db=Database(self.db_path), config=self.cfg)


class TestLocalServer(_ServerCase):
    def test_full_loop_over_the_openai_protocol(self):
        r = self.agent().query("How many customers are there?")
        self.assertTrue(r.success)
        self.assertEqual(r.iterations, 3)                       # schema → SQL → answer
        self.assertEqual(r.sql_queries, [self.SQL])
        self.assertEqual(r.data, [{"n": 3}])
        self.assertIn("'n': 3", r.answer)

    def test_requests_use_the_configured_model_address_and_tools(self):
        self.agent().query("How many customers are there?")
        self.assertEqual(len(self.seen), 3)
        first = self.seen[0]
        self.assertEqual(first["path"], "/v1/chat/completions")
        self.assertEqual(first["body"]["model"], "fake-local-model")
        self.assertEqual(first["body"]["temperature"], 0)
        self.assertEqual(first["auth"], "Bearer local-no-key")   # dummy key: local servers ignore it
        tool_names = {t["function"]["name"] for t in first["body"]["tools"]}
        self.assertEqual(tool_names, {"report_plan", "get_schema", "get_sample_rows", "run_sql"})
        self.assertEqual(first["body"]["tool_choice"], "required")   # first turn must really call a tool

    def test_model_override_changes_only_the_name(self):
        DatabaseAgent(db=Database(self.db_path), config=self.cfg, model="another-model").query("How many?")
        self.assertEqual(self.seen[0]["body"]["model"], "another-model")


class TestSafety(_ServerCase):
    SQL = "DROP TABLE customers"

    def test_destructive_sql_from_the_model_is_blocked(self):
        r = self.agent().query("Please delete everything")
        self.assertEqual(r.data, [])                            # nothing ran
        self.assertIn("error=", r.answer)
        self.assertNotIn("error=None", r.answer)                # the validator reported an error
        con = sqlite3.connect(self.db_path)                     # and the table is still there
        self.assertEqual(con.execute("SELECT COUNT(*) FROM customers").fetchone()[0], 3)
        con.close()


class TestGroundingGuard(_ServerCase):
    """A model that answers with an invented number must be sent back to query the data."""
    GUESS_FIRST = True

    def test_an_answer_without_sql_is_rejected_and_redone_with_real_data(self):
        agent = self.agent()
        r = agent.query("How many customers are there?", session_id="s1")
        self.assertEqual(r.sql_queries, [self.SQL])             # it was made to run the query
        self.assertEqual(r.data, [{"n": 3}])
        self.assertNotIn("99", r.answer)                        # the invented number never reaches the user
        self.assertEqual(r.iterations, 4)                       # schema, rejected guess, SQL, answer
        reminder_request = self.seen[2]["body"]                 # the call right after the rejected guess
        self.assertEqual(reminder_request["messages"][-1]["content"], NUDGE_TEXT)
        self.assertEqual(reminder_request["tool_choice"], "required")
        self.assertFalse(any(m.get("content") == NUDGE_TEXT for m in agent.sessions["s1"]))   # history is clean

    def test_follow_ups_are_not_nagged_once_sql_has_run(self):
        agent = self.agent()
        agent.query("How many customers are there?", session_id="s2")
        r2 = agent.query("And what was that again?", session_id="s2")
        self.assertEqual(r2.iterations, 2)                      # schema, then the (guessy) reply is accepted
        self.assertEqual(r2.answer, "There are 99 customers.")  # no reminder: SQL had already run in this chat


class TestUnreachable(unittest.TestCase):
    def test_dead_server_raises_a_connection_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "t.db")
            sqlite3.connect(path).execute("CREATE TABLE customers (id INTEGER)").connection.close()
            cfg = load_config({"LLM_PROVIDER": "local", "LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_TIMEOUT": "3"})
            with self.assertRaises(APIConnectionError):
                DatabaseAgent(db=Database(path), config=cfg).query("hello there")


if __name__ == "__main__":
    unittest.main()
