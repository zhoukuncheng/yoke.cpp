"""End-to-end tokenization, 24-token greedy parity, and KV disconnect isolation test vs llama.cpp."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOKE_EXE = os.path.join(ROOT, "build", "yoke.exe")
UNIT_EXE = os.path.join(ROOT, "build", "yoke_tests.exe")

LLAMA_SERVER = os.environ.get(
    "LLAMA_SERVER_EXE",
    r"C:\Users\jack\jan\llamacpp\backends\b9967\win-cuda-13-common_cpus-x64\build\bin\llama-server.exe",
)
MODEL_DIR = os.environ.get("YOKE_MODEL_DIR", r"C:\Users\jack\jan\llamacpp\models")
GEMMA_E4B = os.path.join(MODEL_DIR, "gemma-4-E4B-it-IQ4_XS", "model.gguf")
QWEN_12B = os.path.join(MODEL_DIR, "Qwen3_6-12B-IQ-IQ4_XS", "model.gguf")

TOKENIZE_CASES = [
    "你好！请用三句话介绍异构双显卡推理的优势。",
    "说一下中华民国的历史",
    "The capital of France is",
    "Explain GPU memory hierarchy, GDDR6 bandwidth, PCIe bottlenecks, and quantized GEMV for LLM decoding.",
    "    def foo(x=42):\n        return x != 0 and don't fail!\n",
    "int main() { return (a >= b) ? 12345 : 0; }",
    "Mixed 中文 and English 2026! 🚀🎉",
    "Line 1\n\nLine 2\n   indented\t\ttabbed",
]


def wait_health(port, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server on port {port} timed out")


def post_json(port, path, payload, timeout=120):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def check_tokenizer_and_greedy_parity(label, model_path, llama_port):
    print(f"\n=== Parity Check vs llama.cpp: {label} ===")
    lproc = subprocess.Popen(
        [LLAMA_SERVER, "-m", model_path, "-c", "4096", "-ngl", "99", "-fa", "on", "--host", "127.0.0.1", "--port", str(llama_port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_health(llama_port)

        # 1. Tokenization parity across 8 diverse cases (Chinese, code indentation, contractions, emojis!)
        matched = 0
        for idx, text in enumerate(TOKENIZE_CASES):
            l_res = post_json(llama_port, "/tokenize", {"content": text, "add_special": False})
            l_toks = l_res["tokens"]
            y_out = subprocess.check_output([UNIT_EXE, "--gguf", model_path, "encode", text], text=True, encoding="utf-8")
            y_toks = json.loads(y_out.strip())
            ok = (y_toks == l_toks)
            if ok:
                matched += 1
            else:
                print(f"  [DIFF] Case {idx}: {text!r}\n    llama ({len(l_toks)}): {l_toks}\n    yoke  ({len(y_toks)}): {y_toks}")
        print(f"  Tokenizer parity: {matched}/{len(TOKENIZE_CASES)} exact matches")
        assert matched == len(TOKENIZE_CASES), f"Tokenizer mismatch on {label}!"

        # 2. 16K-char tokenization speed check (must be O(n log n) < 100 ms!)
        b_out = subprocess.check_output([UNIT_EXE, "--gguf", model_path, "bench16k"], text=True).strip()
        print(f"  16K-char tokenizer speed: {b_out}")

        # 3. 24-token greedy parity check on exact same token sequence!
        prompt = "The capital of France is"
        l_comp = post_json(llama_port, "/completion", {
            "prompt": prompt, "n_predict": 24, "temperature": 0.0, "seed": 42, "cache_prompt": False
        })
        l_text = l_comp["content"]
    finally:
        lproc.terminate()
        try:
            lproc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            lproc.kill()

    # Run yoke greedy on the exact same prompt (after llama-server freed VRAM)
    y_cmd = [YOKE_EXE, "-m", model_path, "-c", "4096", "-n", "24", "--temp", "0.0", "-p", prompt, "-q"]
    y_out = subprocess.check_output(y_cmd, text=True, encoding="utf-8", errors="replace")
    marker = "--- Output ---\n"
    end_marker = "\n--------------"
    i0 = y_out.index(marker) + len(marker)
    i1 = y_out.index(end_marker, i0)
    y_text = y_out[i0:i1]
    if y_text.startswith(prompt):
        y_text = y_text[len(prompt):]
    print(f"  llama.cpp greedy (24 tok): {l_text!r}")
    print(f"  yoke.cpp  greedy (24 tok): {y_text!r}")
    assert y_text == l_text, f"Greedy output mismatch on {label}!"
    print(f"  [PASS] {label} 24/24 greedy text parity exact match!")


def check_kv_disconnect_isolation(port=18090):
    print(f"\n=== Testing Gemma 4 Mid-Stream Disconnect KV Isolation (port {port}) ===")
    proc = subprocess.Popen(
        [YOKE_EXE, "-m", GEMMA_E4B, "-c", "4096", "--serve", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        wait_health(port)
        sys_msg = {"role": "system", "content": "You are a concise assistant."}

        # Session A establishes KV cache with secret code 9481
        msgs_a = [sys_msg, {"role": "user", "content": "Remember secret ALPHA=9481. Reply OK."}]
        r_a1 = post_json(port, "/v1/chat/completions", {"messages": msgs_a, "temperature": 0.0, "max_tokens": 16})
        a1 = r_a1["choices"][0]["message"]["content"]
        msgs_a.append({"role": "assistant", "content": a1})

        # Session B shares sys_msg, starts streaming, then ABORTS TCP connection mid-stream!
        body_b = json.dumps({
            "messages": [sys_msg, {"role": "user", "content": "Write a 200-word essay about bananas and secret BETA=7777."}],
            "temperature": 0.0, "max_tokens": 128, "stream": True
        }).encode("utf-8")
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        req_b = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_b)}\r\n\r\n"
        ).encode("utf-8") + body_b
        s.sendall(req_b)
        # Read first few SSE bytes then immediately hard-close socket!
        s.recv(256)
        s.close()
        time.sleep(1.0)

        # Resume Session A: MUST NOT hit stale KV from Session B and MUST recall ALPHA=9481 (not BETA=7777)!
        msgs_a.append({"role": "user", "content": "What was the secret ALPHA number? Reply digits only."})
        r_a2 = post_json(port, "/v1/chat/completions", {"messages": msgs_a, "temperature": 0.0, "max_tokens": 16})
        a2 = r_a2["choices"][0]["message"]["content"]
        print(f"  Session A after Session B mid-stream abort: {a2!r}")
        assert "9481" in a2 and "7777" not in a2, f"KV context bleed detected! Got {a2!r}"
        print("  [PASS] Zero KV context bleed after mid-stream client disconnect!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    check_tokenizer_and_greedy_parity("Gemma-4-E4B", GEMMA_E4B, 18091)
    check_tokenizer_and_greedy_parity("Qwen3.6-12B", QWEN_12B, 18092)
    check_kv_disconnect_isolation(18093)
    print("\nALL PARITY & KV ISOLATION TESTS PASSED!")
