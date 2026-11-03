"""
hf_server.py — a minimal OpenAI-compatible chat server around a Hugging Face model, with tool calling.

Why this exists: to test the agent's "local model" mode on a GPU machine where Ollama cannot be
installed (a Kaggle kernel has no internet). From the agent's point of view this is just another
OpenAI-style server at http://127.0.0.1:PORT/v1, exactly like Ollama's. It is NOT meant for
production use: one request at a time, no streaming, no batching.

Works with chat models whose template supports tools in Qwen's format, e.g. Qwen2.5-*-Instruct:
the model writes   <tool_call>{"name": ..., "arguments": {...}}</tool_call>   and this server turns
that into the OpenAI `tool_calls` structure. Like Ollama, it ignores `tool_choice`, so the agent's
own grounding guard is what keeps a model from answering without querying the database.

Usage:  python hf_server.py --model-dir /path/to/model --name qwen2.5:7b --port 8000
"""
import argparse  # command-line options
import json  # encode and decode the request and reply bodies
import re  # find the tool-call blocks inside the model's text
import threading  # a lock so only one request generates at a time
import time  # timestamps for the replies
import uuid  # unique ids for replies and tool calls
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # the small web server that ships with Python

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)  # matches <tool_call>{...}</tool_call>, even across line breaks
STOP_MARKERS = ("<|im_end|>", "<|endoftext|>")  # end-of-message markers to strip from the reply


def parse_model_output(text: str) -> tuple[str, list[dict]]:  # turn the model's raw text into (plain text, tool calls)
    """
    Split a model's raw reply into (plain text, OpenAI-style tool_calls).

    Anything inside <tool_call>...</tool_call> that is valid JSON with a "name" becomes a tool call;
    malformed blocks are left in the text so the agent can see the model misbehaved.
    """
    for marker in STOP_MARKERS:  # remove the end-of-message markers
        text = text.replace(marker, "")  # so they never show up in the answer
    calls: list[dict] = []  # the tool calls we find are collected here

    def take(match: re.Match) -> str:  # called once for every <tool_call> block found
        try:  # the block has to be valid JSON with a name
            data = json.loads(match.group(1))  # parse the JSON inside the tags
            name = data["name"]  # the tool's name is required
        except (ValueError, KeyError, TypeError):
            return match.group(0)                     # not a usable call: keep it as text
        args = data.get("arguments", {})  # the tool's arguments (none if missing)
        calls.append({  # store it in the OpenAI tool_calls format
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
        })
        return ""  # remove the block from the visible text

    content = TOOL_CALL_RE.sub(take, text).strip()  # replace each valid block with nothing and keep the rest
    return content, calls  # plain text plus the tool calls


def to_template_messages(messages: list[dict]) -> list[dict]:  # adapt OpenAI-style messages to Qwen's chat template
    """
    Convert OpenAI-format messages to what Qwen's chat template expects: tool-call arguments as a
    dict (OpenAI sends them as a JSON string) and no null content.
    """
    out = []  # converted copies go here
    for m in messages:  # go through the whole chat
        m = dict(m)  # copy it so the caller's list is left alone
        if m.get("tool_calls"):  # assistant messages that called tools
            m["tool_calls"] = [  # OpenAI sends arguments as a JSON string, Qwen's template wants a dict
                {"type": "function",
                 "function": {"name": tc["function"]["name"],
                              "arguments": json.loads(tc["function"]["arguments"])
                              if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}}
                for tc in m["tool_calls"]
            ]
        if m.get("content") is None:  # the template cannot handle null content
            m["content"] = ""  # use an empty string instead
        out.append(m)  # keep the converted message
    return out  # the whole converted chat


def make_handler(generate, model_name: str):  # build the request handler around a generate() function
    """Build the HTTP handler. `generate(messages, tools, max_tokens) -> (text, prompt_tokens, new_tokens)`."""

    class Handler(BaseHTTPRequestHandler):  # answers the kinds of request we support
        def log_message(self, *args):  # silence the default per-request logging
            pass  # (intentionally does nothing)

        def _send(self, code: int, payload: dict):  # write a JSON reply with a status code
            data = json.dumps(payload).encode()  # encode the reply as bytes
            self.send_response(code)  # the status line
            self.send_header("Content-Type", "application/json")  # tell the client the body is JSON
            self.send_header("Content-Length", str(len(data)))  # and how long it is
            self.end_headers()  # finish the headers
            self.wfile.write(data)  # send the body

        def do_GET(self):  # GET requests: the model list and a health check
            if self.path.rstrip("/") in ("/v1/models", "/health"):  # the client asks which models exist
                self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})  # we serve exactly one model
            else:
                self._send(404, {"error": {"message": "not found"}})  # anything else is unknown

        def do_POST(self):  # POST requests: the chat endpoint
            if self.path.rstrip("/") != "/v1/chat/completions":  # only /v1/chat/completions is supported
                return self._send(404, {"error": {"message": "not found"}})  # a 404 for any other address
            try:  # any failure becomes a clean error reply
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))  # read and parse the request JSON
                text, n_prompt, n_new = generate(body["messages"], body.get("tools"), int(body.get("max_tokens") or 512))  # run the model (returns the text and the token counts)
            except Exception as e:                    # report any failure as an OpenAI-style error
                return self._send(500, {"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error"}})  # a 500 in OpenAI's error format
            content, calls = parse_model_output(text)  # split the reply into text and tool calls
            message = {"role": "assistant", "content": content or None}  # the assistant message (null content when it only called tools)
            if calls:  # the model asked for a tool
                message["tool_calls"] = calls  # attach the tool calls
            self._send(200, {  # reply in the OpenAI chat-completions format
                "id": f"chatcmpl-{uuid.uuid4().hex[:10]}", "object": "chat.completion", "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_new, "total_tokens": n_prompt + n_new},
            })

    return Handler  # hand the finished handler class back


def load_generator(model_dir: str, max_new_tokens_cap: int = 768):  # load the model onto the GPU(s) and return a generate() function
    """Load the model onto the GPU(s) and return a generate() function. Heavy imports live here on purpose."""
    import torch  # imported here so the rest of the file works without a GPU stack
    from transformers import AutoModelForCausalLM, AutoTokenizer  # the model and tokenizer classes

    tok = AutoTokenizer.from_pretrained(model_dir)  # the tokenizer (it also holds the chat template)
    try:                                              # newer transformers renamed torch_dtype to dtype
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16, device_map="auto")  # half-precision weights, spread over all GPUs automatically
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16, device_map="auto")  # older versions call the option torch_dtype
    model.eval()  # inference mode: no training behaviour
    lock = threading.Lock()                           # one generation at a time

    def generate(messages, tools, max_tokens):  # run one chat turn through the model
        prompt = tok.apply_chat_template(to_template_messages(messages), tools=tools or None,  # turn the messages and tools into the model's prompt text
                                         add_generation_prompt=True, tokenize=False)
        inputs = tok(prompt, return_tensors="pt").to(model.device)  # tokenise it and move it to the model's device
        with lock, torch.no_grad():  # one request at a time, and no gradients needed
            out = model.generate(**inputs, max_new_tokens=min(max_tokens, max_new_tokens_cap), do_sample=False)  # greedy decoding, so results are repeatable
        new_ids = out[0][inputs["input_ids"].shape[1]:]  # keep only the newly generated tokens
        return tok.decode(new_ids, skip_special_tokens=False), int(inputs["input_ids"].shape[1]), int(new_ids.shape[0])  # the reply text plus token counts for the usage field

    return generate  # hand the function back


def main() -> None:  # start the server
    ap = argparse.ArgumentParser()  # read the command-line options
    ap.add_argument("--model-dir", required=True)  # folder with the model files
    ap.add_argument("--name", required=True, help="model name reported to clients, e.g. qwen2.5:7b")  # the model name reported to clients
    ap.add_argument("--port", type=int, default=8000)  # the port to listen on
    args = ap.parse_args()  # parse what was typed
    generate = load_generator(args.model_dir)  # load the model (this is the slow part)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(generate, args.name))  # listen on this machine only
    print(f"ready: {args.name} on http://127.0.0.1:{args.port}/v1", flush=True)  # tell the log we are ready
    server.serve_forever()  # handle requests until stopped


if __name__ == "__main__":  # run only when executed directly
    main()  # start the server
