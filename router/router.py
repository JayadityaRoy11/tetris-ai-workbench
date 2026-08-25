"""
Phase 2 - Semantic Router: routes a prompt to general / coding / vision model
using nearest-centroid classification over nomic-embed-text embeddings.

Run:  pip install requests numpy
      python router.py
"""

import requests
import numpy as np

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
EMBED_MODEL = "nomic-embed-text"

MODEL_MAP = {
    "general": "qwen2.5:7b",
    "coding": "qwen2.5-coder:7b",
    "vision": "qwen2.5vl:7b",
}

# Step 1: labeled example prompts per category. Add more of your own for better accuracy.
EXAMPLES = {
    "general": [
        "Summarize this document for me",
        "What does this contract clause mean?",
        "Explain the causes of World War 1",
        "Draft an email to my manager about a delayed project",
        "What is the difference between inflation and deflation?",
        "Help me write a product description for a backpack",
        "Give me a summary of this research paper",
        "What are the key points in this report?",
        "Translate this paragraph into Spanish",
        "Write a short story about a robot learning to paint",
        "What's the capital of Japan?",
        "Explain quantum computing in simple terms",
        "Help me plan a 3-day itinerary for Tokyo",
        "What are the pros and cons of remote work?",
        "Rewrite this paragraph to sound more formal",
    ],
    "coding": [
        "Write a function to sort a list in Python",
        "Debug this error in my JavaScript code",
        "Explain this regex pattern",
        "Convert this SQL query to use a JOIN instead of a subquery",
        "Write a REST API endpoint in FastAPI",
        "Optimize this function for better time complexity",
        "What's wrong with this recursive function, it's causing a stack overflow",
        "Write unit tests for this class",
        "Explain the difference between async and sync in Python",
        "Refactor this code to use list comprehensions",
        "Write a bash script to rename all files in a folder",
        "How do I fix a merge conflict in git",
        "Write a Docker file for a Node.js app",
        "Explain what this code snippet does line by line",
        "Implement a binary search algorithm in C++",
    ],
    "vision": [
        "What's in this image?",
        "Extract the text from this screenshot",
        "Describe what you see in this photo",
        "Read the handwriting in this scanned document",
        "What objects are visible in this picture?",
        "Is there any text in this image, if so what does it say?",
        "Analyze this chart image and tell me the trend",
        "What does this diagram show?",
        "Identify the items on this receipt image",
        "Describe the scene in this photograph",
        "Extract table data from this scanned PDF page image",
        "What color is the car in this photo?",
        "Read the text on this sign in the image",
        "Compare these two images and tell me the differences",
        "OCR this image of a form",
    ],
}


def embed(text: str) -> np.ndarray:
    resp = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "prompt": text})
    resp.raise_for_status()
    return np.array(resp.json()["embedding"])


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_centroids() -> dict:
    print("Building centroids from labeled examples...")
    centroids = {}
    for category, prompts in EXAMPLES.items():
        vecs = [embed(p) for p in prompts]
        centroid = np.mean(vecs, axis=0)
        centroids[category] = centroid
        print(f"  {category}: {len(prompts)} examples embedded")
    return centroids


def route(prompt: str, centroids: dict) -> tuple[str, dict]:
    vec = embed(prompt)
    sims = {cat: cosine_sim(vec, c) for cat, c in centroids.items()}
    best_category = max(sims, key=sims.get)
    return best_category, sims


def call_model(model_name: str, prompt: str) -> str:
    resp = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def main():
    centroids = build_centroids()

    # Step 5: held-out test prompts (not in the example set)
    test_prompts = [
        "Can you fix this null pointer exception in my Java code?",
        "What year did the French Revolution start?",
        "What does this uploaded photo of a whiteboard say?",
        "Write a haiku about autumn",  # tricky: general, not coding/vision
        "Explain this code screenshot",  # ambiguous: coding + vision overlap
        "How do I center a div in CSS?",
    ]

    print("\n" + "=" * 60)
    print("ROUTER TEST (held-out prompts)")
    print("=" * 60)
    for prompt in test_prompts:
        category, sims = route(prompt, centroids)
        model = MODEL_MAP[category]
        sims_str = ", ".join(f"{k}={v:.3f}" for k, v in sims.items())
        print(f"\nPrompt: {prompt}")
        print(f"  Scores: {sims_str}")
        print(f"  -> Routed to: {category} ({model})")

    # Step 6: end-to-end demo - route + actually call the model
    print("\n" + "=" * 60)
    print("END-TO-END: route + call real model")
    print("=" * 60)
    demo_prompt = "Write a Python function to check if a number is prime"
    category, sims = route(demo_prompt, centroids)
    model = MODEL_MAP[category]
    print(f"\nPrompt: {demo_prompt}")
    print(f"Routed to: {category} -> {model}")
    print("Calling model...")
    response = call_model(model, demo_prompt)
    print(f"\nResponse:\n{response}")


if __name__ == "__main__":
    main()
