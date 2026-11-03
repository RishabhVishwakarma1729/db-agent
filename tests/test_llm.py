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
import json  # build and read JSON in the fake server
import sqlite3  # make a throw-away test database
import sys  # used to extend the import path below
import tempfile  # temporary folders that clean up after themselves
import threading  # run the fake server in the background
import unittest  # Python's built-in test framework
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # the small web server that ships with Python
from pathlib import Path  # cross-platform file paths

sys.path.insert(0, str(Path(__file__).parent.parent))   # so `from src...` works from any folder

from openai import APIConnectionError  # the error raised when a server cannot be reached

from src.agent import NUDGE_TEXT, DatabaseAgent  # the agent and its reminder text
from src.database import Database  # the database wrapper
from src.llm import DEFAULT_MODELS, load_config  # the model settings and how they are read


class TestConfig(unittest.TestCase):  # tests for how the environment picks the model
    def test_key_present_means_groq_with_current_default_model(self):  # an API key means Groq with the current default model
        cfg = load_config({"GROQ_API_KEY": "gsk_x"})  # settings with only a key
        self.assertEqual((cfg.provider, cfg.model), ("groq", DEFAULT_MODELS["groq"]))  # it picks Groq and the default Groq model
        self.assertEqual(cfg.base_url, "https://api.groq.com/openai/v1")  # and Groq's address
        self.assertNotIn("llama-3.3-70b-versatile", cfg.model)   # the retired model must not be the default

    def test_no_key_means_local_ollama(self):  # no key means a local server
        cfg = load_config({})  # settings with nothing at all
        self.assertEqual(cfg.provider, "local")  # it picks the local provider
        self.assertEqual(cfg.base_url, "http://localhost:11434/v1")  # Ollama's usual address
        self.assertEqual(cfg.model, DEFAULT_MODELS["local"])  # and the default local model
        self.assertEqual(cfg.timeout, 600.0)   # small local models are slow on a CPU

    def test_explicit_settings_win(self):  # anything set explicitly beats the defaults
        cfg = load_config({"GROQ_API_KEY": "k", "LLM_PROVIDER": "local", "LLM_MODEL": "qwen2.5:3b",  # set everything by hand
                           "LLM_BASE_URL": "http://box:1234/v1/", "LLM_TIMEOUT": "30"})
        self.assertEqual((cfg.provider, cfg.model, cfg.base_url, cfg.timeout),  # all four settings come through as given
                         ("local", "qwen2.5:3b", "http://box:1234/v1", 30.0))   # trailing slash removed

    def test_old_groq_model_variable_still_honoured(self):  # the old GROQ_MODEL variable still works
        self.assertEqual(load_config({"GROQ_API_KEY": "k", "GROQ_MODEL": "some-model"}).model, "some-model")  # it overrides the default model

    def test_bad_setups_explain_themselves(self):  # a wrong setup gives a readable error
        for env in ({"LLM_PROVIDER": "groq"}, {"LLM_PROVIDER": "bogus"}, {"LLM_TIMEOUT": "soon"}):  # three kinds of bad setup: no key, unknown provider, bad timeout
            with self.assertRaises(RuntimeError):  # each must raise a RuntimeError
                load_config(env)  # try to load the broken settings

    def test_label_never_contains_the_key(self):  # the secret key must never appear in the printed label
        self.assertNotIn("gsk_secret", load_config({"GROQ_API_KEY": "gsk_secret"}).label)  # the label contains no part of the key


def _make_handler(sql: str, seen: list, guess_first: bool = False):  # build a fake model server's request handler
    """A fake model server: asks for the schema, then runs `sql`, then reports what the tool returned.

    With guess_first=True it behaves like a careless model: right after the schema it answers with a
    made-up number instead of running SQL, and only runs the SQL once the agent reminds it to."""

    class Handler(BaseHTTPRequestHandler):  # answers the requests the agent sends
        def log_message(self, *args):          # keep test output quiet
            pass  # (intentionally does nothing)

        def do_POST(self):  # the agent sends chat requests as POSTs
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))  # read the request body
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})  # remember what was received so tests can inspect it
            messages = body["messages"]  # the whole chat so far
            last = messages[-1]  # the latest message decides the reply
            if last["role"] == "user" and last["content"] == NUDGE_TEXT:    # reminded: now do the real work
                message = _tool_call("run_sql", {"query": sql})  # the fake model now runs the SQL
            elif last["role"] == "user":                    # step 1: ask for the schema
                message = _tool_call("get_schema", {})  # the fake model's first move: look at the schema
            elif last["role"] == "tool" and \
                    messages[-2]["tool_calls"][0]["function"]["name"] == "get_schema":   # step 2
                if guess_first:                             # careless model: answer without any SQL
                    message = {"role": "assistant", "content": "There are 99 customers."}  # the careless model: invent an answer
                else:                                       # careful model: run the SQL
                    message = _tool_call("run_sql", {"query": sql})  # the careful model: run the SQL
            else:                                           # step 3: answer from the tool result
                result = json.loads(last["content"])  # read what the tool returned
                answer = f"Done. rows={result.get('data')} error={result.get('error')}"  # build a final answer from it
                message = {"role": "assistant", "content": answer}  # wrap it as an assistant message
            payload = {"id": "chatcmpl-test", "object": "chat.completion", "created": 0,  # wrap the message in OpenAI's response format
                       "model": body["model"],
                       "choices": [{"index": 0, "message": message,
                                    "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            data = json.dumps(payload).encode()  # turn the reply into bytes
            self.send_response(200)  # the status line
            self.send_header("Content-Type", "application/json")  # the body is JSON
            self.send_header("Content-Length", str(len(data)))  # and this long
            self.end_headers()  # finish the headers
            self.wfile.write(data)  # send the body

    return Handler  # hand back the finished handler class


def _tool_call(name: str, args: dict) -> dict:  # build an assistant message that calls one tool
    return {"role": "assistant", "content": None,  # a tool call has no text content
            "tool_calls": [{"id": f"call_{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


class _ServerCase(unittest.TestCase):  # a base class that gives each test a fake server and a database
    """Starts a fake local model server and a throw-away database for each test."""
    SQL = "SELECT COUNT(*) AS n FROM customers"  # the SQL the fake model will send
    GUESS_FIRST = False  # careful by default; subclasses can make it careless

    def setUp(self):  # runs before each test
        self.seen: list = []  # every request the fake server receives
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.SQL, self.seen, self.GUESS_FIRST))  # start the fake server on a free port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()  # serve in the background
        self.tmp = tempfile.TemporaryDirectory()  # a temporary folder for the database
        self.db_path = str(Path(self.tmp.name) / "t.db")  # where the database file will live
        con = sqlite3.connect(self.db_path)  # create the database
        con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")  # a small customers table
        con.executemany("INSERT INTO customers (name) VALUES (?)", [("Ann",), ("Bo",), ("Cy",)])  # with three customers
        con.commit()  # save the rows
        con.close()  # close the connection
        port = self.server.server_address[1]  # the port the system picked
        self.cfg = load_config({"LLM_PROVIDER": "local", "LLM_BASE_URL": f"http://127.0.0.1:{port}/v1",  # point the agent at the fake server
                                "LLM_MODEL": "fake-local-model", "LLM_TIMEOUT": "20"})

    def tearDown(self):  # runs after each test
        self.server.shutdown()  # stop the server
        self.server.server_close()  # release the port
        self.tmp.cleanup()  # delete the temporary database

    def agent(self) -> DatabaseAgent:  # build an agent wired to the fake server and database
        return DatabaseAgent(db=Database(self.db_path), config=self.cfg)  # the same database wrapper and settings the real app uses


class TestLocalServer(_ServerCase):  # tests for the full agent loop against a local-style server
    def test_full_loop_over_the_openai_protocol(self):  # the whole loop works over the OpenAI protocol
        r = self.agent().query("How many customers are there?")  # ask the agent one question
        self.assertTrue(r.success)  # it succeeded
        self.assertEqual(r.iterations, 3)                       # schema → SQL → answer
        self.assertEqual(r.sql_queries, [self.SQL])  # and it ran exactly the expected SQL
        self.assertEqual(r.data, [{"n": 3}])  # with the right rows
        self.assertIn("'n': 3", r.answer)  # and the answer mentions the number

    def test_requests_use_the_configured_model_address_and_tools(self):  # the requests carry the right model, address and tools
        self.agent().query("How many customers are there?")  # ask one question
        self.assertEqual(len(self.seen), 3)  # three requests were made
        first = self.seen[0]  # look at the first one
        self.assertEqual(first["path"], "/v1/chat/completions")  # it used the chat endpoint
        self.assertEqual(first["body"]["model"], "fake-local-model")  # and the configured model
        self.assertEqual(first["body"]["temperature"], 0)  # with temperature 0 for repeatable answers
        self.assertEqual(first["auth"], "Bearer local-no-key")   # dummy key: local servers ignore it
        tool_names = {t["function"]["name"] for t in first["body"]["tools"]}  # the names of the tools offered to the model
        self.assertEqual(tool_names, {"report_plan", "get_schema", "get_sample_rows", "run_sql"})  # all four tools were offered
        self.assertEqual(first["body"]["tool_choice"], "required")   # first turn must really call a tool

    def test_model_override_changes_only_the_name(self):  # passing a model name overrides only the name
        DatabaseAgent(db=Database(self.db_path), config=self.cfg, model="another-model").query("How many?")  # build an agent with a different model name
        self.assertEqual(self.seen[0]["body"]["model"], "another-model")  # the request used that name


class TestSafety(_ServerCase):  # tests that dangerous SQL is stopped
    SQL = "DROP TABLE customers"  # this fake model tries to drop the table

    def test_destructive_sql_from_the_model_is_blocked(self):  # the validator must block it
        r = self.agent().query("Please delete everything")  # ask something that makes the fake model send DROP TABLE
        self.assertEqual(r.data, [])                            # nothing ran
        self.assertIn("error=", r.answer)  # the answer reports an error
        self.assertNotIn("error=None", r.answer)                # the validator reported an error
        con = sqlite3.connect(self.db_path)                     # and the table is still there
        self.assertEqual(con.execute("SELECT COUNT(*) FROM customers").fetchone()[0], 3)  # the three customers are still there
        con.close()  # close the connection


class TestGroundingGuard(_ServerCase):  # tests for the grounding guard
    """A model that answers with an invented number must be sent back to query the data."""
    GUESS_FIRST = True  # this fake model first answers with an invented number

    def test_an_answer_without_sql_is_rejected_and_redone_with_real_data(self):  # an invented answer is rejected and redone with real data
        agent = self.agent()  # build the agent
        r = agent.query("How many customers are there?", session_id="s1")  # ask in a named chat session
        self.assertEqual(r.sql_queries, [self.SQL])             # it was made to run the query
        self.assertEqual(r.data, [{"n": 3}])  # the real rows ended up in the result
        self.assertNotIn("99", r.answer)                        # the invented number never reaches the user
        self.assertEqual(r.iterations, 4)                       # schema, rejected guess, SQL, answer
        reminder_request = self.seen[2]["body"]                 # the call right after the rejected guess
        self.assertEqual(reminder_request["messages"][-1]["content"], NUDGE_TEXT)  # the agent's reminder was sent as the last message
        self.assertEqual(reminder_request["tool_choice"], "required")  # and the model was forced to call a tool
        self.assertFalse(any(m.get("content") == NUDGE_TEXT for m in agent.sessions["s1"]))   # history is clean

    def test_follow_ups_are_not_nagged_once_sql_has_run(self):  # follow-up questions are not nagged once SQL has run
        agent = self.agent()  # build the agent
        agent.query("How many customers are there?", session_id="s2")  # first question: SQL runs
        r2 = agent.query("And what was that again?", session_id="s2")  # second question in the same chat
        self.assertEqual(r2.iterations, 2)                      # schema, then the (guessy) reply is accepted
        self.assertEqual(r2.answer, "There are 99 customers.")  # no reminder: SQL had already run in this chat


class TestUnreachable(unittest.TestCase):  # tests for a model server that is down
    def test_dead_server_raises_a_connection_error(self):  # an unreachable server gives a clear error
        with tempfile.TemporaryDirectory() as tmp:  # use a temporary folder
            path = str(Path(tmp) / "t.db")  # the database file inside it
            sqlite3.connect(path).execute("CREATE TABLE customers (id INTEGER)").connection.close()  # create a minimal database and close it
            cfg = load_config({"LLM_PROVIDER": "local", "LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_TIMEOUT": "3"})  # point the agent at a port nothing listens on
            with self.assertRaises(APIConnectionError):  # the connection error must come through
                DatabaseAgent(db=Database(path), config=cfg).query("hello there")  # ask something simple


if __name__ == "__main__":  # run only when executed directly
    unittest.main()  # run all the tests in this file
