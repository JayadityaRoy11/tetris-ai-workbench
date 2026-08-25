"""
Phase 1 - Step 5/6: Test all models respond + time swap latency.
Run this on the laptop with Ollama running (native Windows Python is fine).

Install requests first if needed:  pip install requests
Run:  python test_swap.py
"""

import time
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

MODELS = [
    {"name": "qwen2.5:7b", "prompt": "In one sentence, what is the capital of France?"},
    {"name": "qwen2.5-coder:7b", "prompt": "Write a Python one-liner to reverse a string."},
    {"name": "qwen2.5vl:7b", "prompt": "In one sentence, what can you do as a vision-language model?"},
]


def call_model(model_name, prompt):
    start = time.time()
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=180,
    )
    elapsed = time.time() - start
    resp.raise_for_status()
    data = resp.json()
    content = data.get("message", {}).get("content", "")
    return elapsed, content


def main():
    print("=" * 60)
    print("PHASE 1 - MODEL SWAP TEST (RTX 4060 Laptop, 8GB VRAM)")
    print("=" * 60)

    # First pass: cold start for each model (includes load time)
    print("\n--- PASS 1: First call to each model (cold load) ---")
    results = []
    for m in MODELS:
        print(f"\nCalling {m['name']}...")
        elapsed, content = call_model(m["name"], m["prompt"])
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Response: {content[:120]}")
        results.append((m["name"], elapsed))

    # Second pass: immediately call a DIFFERENT model each time to force swap
    print("\n--- PASS 2: Back-to-back swap test (forces load/unload) ---")
    swap_order = [MODELS[0], MODELS[1], MODELS[2], MODELS[0]]  # general -> coder -> vision -> general
    for i, m in enumerate(swap_order):
        print(f"\nSwap {i+1}: calling {m['name']}...")
        elapsed, content = call_model(m["name"], m["prompt"])
        print(f"  Time: {elapsed:.2f}s")

    print("\n" + "=" * 60)
    print("SUMMARY (cold start times, pass 1):")
    for name, t in results:
        print(f"  {name:25s} {t:.2f}s")
    print("=" * 60)
    print("\nNote: Pass 2 swap times ~= Pass 1 times if Ollama is unloading")
    print("models between calls (expected on 8GB VRAM with 3 x 7B models).")
    print("If swap times are consistently under 10s, you're in good shape")
    print("for a live demo. If over 15-20s, consider dropping to 3B fallback")
    print("models for the models NOT actively being demoed.")


if __name__ == "__main__":
    main()
