"""Reproducible head-to-head benchmark script: yoke.exe vs llama-server.exe (--no-mmap, short & 4K prompts)."""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOKE_EXE = os.path.join(ROOT, "build", "yoke.exe")


def get_rss_mb(pid):
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).WorkingSet64"],
        text=True,
    ).strip()
    return int(out) / 1048576.0


def get_gpu_vram_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out.splitlines()[0])


def wait_health(port, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for port {port}")


def post_json(port, path, payload, timeout=180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def bench_yoke(label, model, ctx, prompt_len, n_pred, extra_args=None):
    cmd = [YOKE_EXE, "-m", model, "-c", str(ctx), "-n", str(n_pred), "--bench", "--bench-prompt", str(prompt_len), "-q"]
    if extra_args:
        cmd.extend(extra_args)
    out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")
    m_pp = re.search(r"prompt:\s*(\d+)\s*tok\s*@\s*([\d.]+)\s*tok/s", out)
    m_tg = re.search(r"decode:\s*(\d+)\s*tok\s*@\s*([\d.]+)\s*tok/s", out)
    m_mem = re.search(r"Process RAM \(RSS\):\s*([\d.]+)\s*MiB\s*\|\s*dGPU VRAM used:\s*([\d.]+)\s*MiB", out)
    res = {
        "label": label, "engine": "yoke",
        "pp_n": int(m_pp.group(1)), "pp_tps": float(m_pp.group(2)),
        "tg_n": int(m_tg.group(1)), "tg_tps": float(m_tg.group(2)),
        "rss_mb": float(m_mem.group(1)), "vram_mb": float(m_mem.group(2)),
    }
    print(f"[YOKE ] {label}: pp({res['pp_n']})={res['pp_tps']:.1f} tok/s | tg({res['tg_n']})={res['tg_tps']:.2f} tok/s | RAM={res['rss_mb']:.0f} MiB | VRAM={res['vram_mb']:.0f} MiB", flush=True)
    return res


def bench_llama(llama_exe, label, model, ctx, prompt_len, n_pred, extra_args=None, port=18095):
    cmd = [llama_exe, "-m", model, "-c", str(ctx), "-ngl", "99", "-fa", "on", "--no-mmap", "--host", "127.0.0.1", "--port", str(port)]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_health(port)
        unit = "Explain GPU memory hierarchy, GDDR6 bandwidth, PCIe bottlenecks, and quantized GEMV for LLM decoding. "
        text = unit * (prompt_len // 12 + 8)
        toks = post_json(port, "/tokenize", {"content": text, "add_special": True})["tokens"][:prompt_len]
        post_json(port, "/completion", {"prompt": toks[:16], "n_predict": 4, "temperature": 0.0, "cache_prompt": False})
        r = post_json(port, "/completion", {
            "prompt": toks, "n_predict": n_pred, "temperature": 0.0, "ignore_eos": True, "cache_prompt": False
        })
        tm = r["timings"]
        res = {
            "label": label, "engine": "llama.cpp (--no-mmap)",
            "pp_n": tm["prompt_n"], "pp_tps": tm["prompt_per_second"],
            "tg_n": tm["predicted_n"], "tg_tps": tm["predicted_per_second"],
            "rss_mb": get_rss_mb(proc.pid), "vram_mb": get_gpu_vram_mb(),
        }
        print(f"[LLAMA] {label}: pp({res['pp_n']})={res['pp_tps']:.1f} tok/s | tg({res['tg_n']})={res['tg_tps']:.2f} tok/s | RAM={res['rss_mb']:.0f} MiB | VRAM={res['vram_mb']:.0f} MiB", flush=True)
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("YOKE_MODEL_DIR", os.path.expanduser(r"~\jan\llamacpp\models")))
    ap.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER_EXE", ""))
    args = ap.parse_args()

    e4b = os.path.join(args.model_dir, "gemma-4-E4B-it-IQ4_XS", "model.gguf")
    g12 = os.path.join(args.model_dir, "gemma-4-12b-it-IQ4_XS", "model.gguf")
    q12 = os.path.join(args.model_dir, "Qwen3_6-12B-IQ-IQ4_XS", "model.gguf")
    has_llama = bool(args.llama_server and os.path.exists(args.llama_server))

    if os.path.exists(e4b):
        if has_llama:
            bench_llama(args.llama_server, "E4B 8K pp266", e4b, 8192, 266, 64)
        bench_yoke("E4B 8K pp266", e4b, 8192, 266, 64)
        if has_llama:
            bench_llama(args.llama_server, "E4B 8K pp4096", e4b, 8192, 4096, 64)
        bench_yoke("E4B 8K pp4096", e4b, 8192, 4096, 64)

    if os.path.exists(g12):
        if has_llama:
            bench_llama(args.llama_server, "12B 8K pp4096 q4kv", g12, 8192, 4096, 64, ["-ctk", "q4_0", "-ctv", "q4_0"])
        bench_yoke("12B 8K pp4096 q4kv", g12, 8192, 4096, 64, ["--kv-q4"])
        if has_llama:
            bench_llama(args.llama_server, "12B 32K pp4096 q4kv", g12, 32768, 4096, 64, ["-ctk", "q4_0", "-ctv", "q4_0"])
        bench_yoke("12B 32K pp4096 q4kv", g12, 32768, 4096, 64, ["--kv-q4"])
        bench_yoke("12B 32K pp4096 Dual-GPU (10% s2 + 15% lm)", g12, 32768, 4096, 64, ["--kv-q4", "--igpu-split", "0.10", "--igpu-stride", "2", "--lm-igpu-split", "0.15"])

    if os.path.exists(q12):
        if has_llama:
            bench_llama(args.llama_server, "Qwen3.6-12B 8K pp4096", q12, 8192, 4096, 64)
        bench_yoke("Qwen3.6-12B 8K pp4096", q12, 8192, 4096, 64)
        if has_llama:
            bench_llama(args.llama_server, "Qwen3.6-12B Tight-VRAM -ngl 18", q12, 8192, 266, 64, ["-ngl", "18"])
        bench_yoke("Qwen3.6-12B Tight-VRAM Dual-GPU (15%+15%)", q12, 8192, 266, 64, ["--kv-q4", "--igpu-split", "0.15", "--lm-igpu-split", "0.15"])


if __name__ == "__main__":
    main()
