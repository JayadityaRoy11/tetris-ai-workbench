from langchain_ollama import ChatOllama

from agent.tools import (
    rag_search,
    execute_python,
)


llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
)

llm_with_tools = llm.bind_tools([
    rag_search,
    execute_python,
])


response = llm_with_tools.invoke(
    "What is Jayaditya Roy's educational qualification? "
    "Use the document search tool."
)

print("=" * 60)
print("QWEN TOOL-CALLING TEST")
print("=" * 60)

print("\nContent:")
print(response.content)

print("\nTool calls:")
print(response.tool_calls)