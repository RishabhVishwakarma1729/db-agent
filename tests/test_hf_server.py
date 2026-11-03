"""
Tests for the pure parts of eval/kaggle/hf_server.py (no GPU, no model needed):
turning a model's raw text into OpenAI tool calls, and converting messages for Qwen's chat template.

Run from the project root:   python -m unittest discover -s tests -v
"""
import json  # build and read JSON in the tests
import sys  # used to extend the import path below
import threading  # run the fake server in the background
import unittest  # Python's built-in test framework
from http.server import ThreadingHTTPServer  # the small web server that ships with Python
from pathlib import Path  # cross-platform file paths

sys.path.insert(0, str(Path(__file__).parent.parent / "eval" / "kaggle"))  # hf_server.py lives in eval/kaggle, so add that folder to the import path

from hf_server import make_handler, parse_model_output, to_template_messages   # noqa: E402


class TestParsing(unittest.TestCase):  # tests for turning raw model text into tool calls
    def test_plain_answer_has_no_tool_calls(self):  # an ordinary answer must come out untouched
        content, calls = parse_model_output("There are 150 customers.<|im_end|>")  # feed in text that ends with a stop marker
        self.assertEqual((content, calls), ("There are 150 customers.", []))  # the marker is stripped and there are no tool calls

    def test_tool_call_becomes_openai_structure(self):  # a tool call in Qwen's format must become OpenAI's structure
        text = '<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT 1"}}\n</tool_call><|im_end|>'  # the model's raw text: one tool call, then a stop marker
        content, calls = parse_model_output(text)  # parse it
        self.assertEqual(content, "")  # nothing is left over as plain text
        self.assertEqual(len(calls), 1)  # exactly one tool call was found
        self.assertEqual(calls[0]["function"]["name"], "run_sql")  # it is the run_sql tool
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "SELECT 1"})   # JSON string, as OpenAI sends
        self.assertTrue(calls[0]["id"].startswith("call_"))  # ids start with call_, like OpenAI's

    def test_text_before_a_call_and_two_calls(self):  # text before a call is kept, and several calls are all found
        text = ('Let me check.<tool_call>{"name": "get_schema", "arguments": {}}</tool_call>'  # one sentence followed by two tool calls
                '<tool_call>{"name": "get_sample_rows", "arguments": {"table_name": "orders"}}</tool_call>')
        content, calls = parse_model_output(text)  # parse it
        self.assertEqual(content, "Let me check.")  # only the sentence is left as text
        self.assertEqual([c["function"]["name"] for c in calls], ["get_schema", "get_sample_rows"])  # both tools are found, in order

    def test_malformed_call_stays_as_text(self):  # a broken tool call must not be silently swallowed
        content, calls = parse_model_output("<tool_call>{not json}</tool_call>")  # the JSON inside the tags is invalid
        self.assertEqual(calls, [])  # so no tool call is produced
        self.assertIn("not json", content)  # and the text stays visible so the agent can see the failure

    def test_arguments_given_as_a_string_are_kept(self):  # arguments that arrive as a string are kept as they are
        _, calls = parse_model_output('<tool_call>{"name": "x", "arguments": "{\\"a\\": 1}"}</tool_call>')  # the arguments are already a JSON string here
        self.assertEqual(calls[0]["function"]["arguments"], '{"a": 1}')  # they come through unchanged


class TestMessageConversion(unittest.TestCase):  # tests for converting messages to what Qwen's chat template expects
    def test_arguments_string_becomes_dict_and_null_content_becomes_empty(self):  # arguments become a dict and null content becomes empty text
        msgs = [{"role": "assistant", "content": None,  # an assistant message that called a tool (arguments as a JSON string, content null)
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "run_sql", "arguments": '{"query": "SELECT 1"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "{}"}]
        out = to_template_messages(msgs)  # convert the chat
        self.assertEqual(out[0]["tool_calls"][0]["function"]["arguments"], {"query": "SELECT 1"})  # the arguments are now a real dict
        self.assertEqual(out[0]["content"], "")  # null content is now an empty string
        self.assertEqual(msgs[0]["content"], None)           # the caller's list is not modified


class TestServerProtocol(unittest.TestCase):  # tests for the web-server layer
    """The HTTP layer, with a fake generate() instead of a real model."""

    def setUp(self):  # runs before each test
        replies = iter(['<tool_call>{"name": "get_schema", "arguments": {}}</tool_call>', "All done."])  # the fake model first asks for a tool, then gives a final answer
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(lambda m, t, n: (next(replies), 11, 7), "fake:1b"))  # start the real handler on a free port, with a fake generate() that returns those replies
        threading.Thread(target=self.server.serve_forever, daemon=True).start()  # serve in the background so the test can send requests
        self.port = self.server.server_address[1]  # remember which port the system picked

    def tearDown(self):  # runs after each test
        self.server.shutdown()  # stop the server
        self.server.server_close()  # release the port

    def test_it_speaks_the_openai_protocol_the_agent_expects(self):  # the official OpenAI client must be able to talk to our server
        from openai import OpenAI  # imported here because only this test needs it
        client = OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key="x", timeout=10)  # point the client at our fake server (the key is unused)
        self.assertEqual([m.id for m in client.models.list().data], ["fake:1b"])  # the model list contains exactly our model
        first = client.chat.completions.create(model="fake:1b", messages=[{"role": "user", "content": "hi"}])  # first request: the fake model asks for a tool
        self.assertEqual(first.choices[0].finish_reason, "tool_calls")  # the reply says a tool call was requested
        self.assertEqual(first.choices[0].message.tool_calls[0].function.name, "get_schema")  # and it names the get_schema tool
        second = client.chat.completions.create(model="fake:1b", messages=[{"role": "user", "content": "hi"}])  # second request: the fake model gives its final answer
        self.assertEqual((second.choices[0].message.content, second.choices[0].finish_reason), ("All done.", "stop"))  # plain text this time, and the reason to stop is 'stop'
        self.assertEqual(second.usage.total_tokens, 18)  # token counts are reported (11 + 7)


if __name__ == "__main__":  # run only when executed directly
    unittest.main()  # run all the tests in this file
