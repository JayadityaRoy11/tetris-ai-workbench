from langchain_ollama import ChatOllama

from agent.tools import execute_python


print("=" * 60)
print("QWEN CODER TOOL-CALL TEST")
print("=" * 60)

llm = ChatOllama(
    model="qwen2.5-coder:7b",
    temperature=0,
)

llm_with_tools = llm.bind_tools(
    [execute_python]
)

response = llm_with_tools.invoke(
    """
Calculate the first 10 Fibonacci numbers.

You MUST use the execute_python tool to perform
the calculation. Do not just write the Python code.
"""
)

print("\nCONTENT:")
print(response.content)

print("\nTOOL CALLS:")
print(response.tool_calls)

print("\nADDITIONAL KWARGS:")
print(response.additional_kwargs)