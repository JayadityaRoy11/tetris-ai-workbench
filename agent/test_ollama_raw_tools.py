import requests
import json


url = "http://localhost:11434/api/chat"

payload = {
    "model": "hhao/qwen2.5-coder-tools:7b",
    "messages": [
        {
            "role": "user",
            "content": (
                "Calculate the first 10 Fibonacci numbers. "
                "You MUST use the execute_python tool."
            ),
        }
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "execute_python",
                "description": "Execute Python code inside a sandbox.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code to execute."
                        }
                    },
                    "required": ["code"]
                }
            }
        }
    ],
    "stream": False,
}

response = requests.post(
    url,
    json=payload,
    timeout=180,
)

response.raise_for_status()

data = response.json()

print("=" * 60)
print("RAW OLLAMA TOOL-CALL TEST")
print("=" * 60)

print("\nMESSAGE:")
print(json.dumps(
    data.get("message", {}),
    indent=2
))