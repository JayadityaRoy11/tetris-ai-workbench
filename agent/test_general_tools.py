from langchain_ollama import ChatOllama

from agent.tools import execute_python


print("=" * 60)
print("QWEN 2.5 TOOL-CALL TEST")
print("=" * 60)

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
)

llm_with_tools = llm.bind_tools(
    [execute_python]
)

response = llm_with_tools.invoke(
    """
Calculate the first 10 Fibonacci numbers.

You MUST use the execute_python tool.
Do not return the tool request as text.
Actually call the tool.
"""
)

print("\nCONTENT:")
print(response.content)

print("\nTOOL CALLS:")
print(response.tool_calls)

print("\nADDITIONAL KWARGS:")
print(response.additional_kwargs)