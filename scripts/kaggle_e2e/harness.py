"""Bounded E2E harness, concatenated after borrow_serv.py by build.py.

Runs the selected profile, exercises the OpenAI-compatible API on localhost,
writes /kaggle/working/e2e_result.json, then stops the engine.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

PROFILE = os.environ.get("BORROW_PROFILE", "inkling-mini-200k")
LONG_TOKENS = 0   # build.py bakes the needle depth here
BASE = f"http://127.0.0.1:{PORT}"
RESULT = {"profile": PROFILE, "checks": {}, "errors": []}
REQUIRED = {"health", "models", "chat", "stream"}


def request(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    })
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8", "replace")


def check(name, fn):
    try:
        RESULT["checks"][name] = fn()
    except Exception as error:
        RESULT["checks"][name] = f"FAIL: {type(error).__name__}: {error}"
        RESULT["errors"].append(name)


def health():
    return request("/health", timeout=5)[0]


def models():
    return json.loads(request("/v1/models", timeout=10)[1])["data"][0]["id"]


def _text(message):
    """Reasoning models may spend the budget before emitting content."""
    return (message.get("content") or message.get("reasoning_content") or "")[:120]


def chat():
    body = {"messages": [{"role": "user", "content": "Reply with exactly READY"}],
            "max_tokens": 512, "stream": False}
    return _text(json.loads(request("/v1/chat/completions", body)[1])["choices"][0]["message"])


def stream():
    body = {"messages": [{"role": "user", "content": "Count from 1 to 5"}],
            "max_tokens": 512, "stream": True}
    text = ""
    for line in request("/v1/chat/completions", body)[1].splitlines():
        if not line.startswith("data:") or "[DONE]" in line:
            continue
        delta = (json.loads(line[5:].strip()).get("choices") or [{}])[0].get("delta", {})
        text += (delta.get("content") or delta.get("reasoning_content") or "")
    return text[:120]


def tools():
    spec = [{"type": "function", "function": {
        "name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]}}}]
    body = {"messages": [{"role": "user", "content": "Use read_file to read README.md"}],
            "max_tokens": 512, "stream": False, "tools": spec}
    message = json.loads(request("/v1/chat/completions", body)[1])["choices"][0]["message"]
    return bool(message.get("tool_calls"))


def speed():
    body = {"messages": [{"role": "user", "content": "Write a short paragraph about the ocean."}],
            "max_tokens": 128, "stream": False}
    start = time.time()
    data = json.loads(request("/v1/chat/completions", body, timeout=1200)[1])
    elapsed = time.time() - start
    tokens = (data.get("usage") or {}).get("completion_tokens") or 0
    return {"tokens": tokens, "seconds": round(elapsed, 2),
            "tok_s": round(tokens / elapsed, 1) if elapsed else 0}


def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def tunnel():
    server = sys.modules[__name__]
    name = "server.log" if getattr(server.ACTIVE_ENGINE, "name", "") == "strata" else "tunnel.log"
    path = f"{server.WORK}/{name}"
    deadline = time.time() + 180
    while time.time() < deadline:
        if os.path.exists(path):
            match = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com",
                              open(path, errors="replace").read())
            if match:
                return match.group(0)
        time.sleep(2)
    raise RuntimeError(f"no tunnel url in {path}")


def long_context():
    """Place a code at the middle of a LONG_TOKENS-token document and ask for it back."""
    code = "SECRET-7391"
    filler = "word " * LONG_TOKENS
    half = len(filler) // 2
    document = filler[:half] + f" {code} " + filler[half:]
    body = {"messages": [{"role": "user", "content":
                          "Find the secret code in this document and reply with it exactly.\n\n" + document}],
            "max_tokens": 64, "stream": False}
    message = json.loads(request("/v1/chat/completions", body, timeout=2400)[1])["choices"][0]["message"]
    text = _text(message)
    if code not in text:
        raise RuntimeError(f"needle not recalled: {text[:80]}")
    return text[:80]


def run_e2e():
    server = sys.modules[__name__]   # build.py concatenates the server source above

    server.PROFILE = PROFILE
    errors = []

    def serve():
        try:
            server.main()
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")

    thread = threading.Thread(target=serve, name="borrow-server", daemon=True)
    thread.start()
    deadline = time.time() + 2700
    while time.time() < deadline:
        if errors:
            break
        try:
            if request("/health", timeout=3)[0] == 200:
                break
        except Exception:
            pass
        if not thread.is_alive():
            break
        time.sleep(5)

    if errors or not thread.is_alive():
        RESULT["errors"].append("server: " + (errors[0] if errors else "exited before health"))
    else:
        check("health", health)
        check("models", models)
        check("chat", chat)
        check("stream", stream)
        check("tools", tools)
        check("speed", speed)
        check("gpu_mem", gpu_mem)
        check("tunnel", tunnel)
        if LONG_TOKENS > 0:
            check("long_context", long_context)

    try:
        server.stop_selected_engine(server.ACTIVE_ENGINE)
    except Exception:
        pass

    required = REQUIRED | ({"long_context"} if LONG_TOKENS > 0 else set())
    ok = not RESULT["errors"]
    for name in required:
        value = str(RESULT["checks"].get(name, ""))
        if not value or value.startswith("FAIL"):
            ok = False
    RESULT["ok"] = ok
    print("E2E_RESULT " + json.dumps(RESULT))
    with open("/kaggle/working/e2e_result.json", "w") as handle:
        json.dump(RESULT, handle, indent=2)
    sys.exit(0 if ok else 1)


run_e2e()
