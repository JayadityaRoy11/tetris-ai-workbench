from langchain_ollama import ChatOllama

from agent.state import AgentState
from agent.tools import (
    rag_search,
    execute_python,
    create_word_document,
    create_excel_workbook,
    create_powerpoint,
)


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

MODEL_NAME = "qwen2.5:7b"

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
)


# ---------------------------------------------------------
# TOOLS
# ---------------------------------------------------------

TOOLS = [
    rag_search,
    execute_python,
    create_word_document,
    create_excel_workbook,
    create_powerpoint,
]


# Give Qwen access to the tools.
llm_with_tools = llm.bind_tools(TOOLS)


# ---------------------------------------------------------
# SYSTEM INSTRUCTIONS
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are Team Tetris, a local sovereign AI assistant.

You operate entirely through the locally available tools.

AVAILABLE TOOLS:

1. rag_search
   Use this when the user asks about information that may
   exist in the private/local document knowledge base.

2. execute_python
   Use this when Python execution, calculations, data processing,
   or code execution is required.

3. create_word_document
   Use this when the user requests a Word/DOCX document.

4. create_excel_workbook
   Use this when the user requests an Excel/XLSX workbook.

5. create_powerpoint
   Use this when the user requests a PowerPoint/PPTX presentation.

IMPORTANT RULES:

- Do not invent information from private documents.
- Use rag_search when the answer should come from the local document
  knowledge base.
- Use execute_python when actual computation is required.
- Use file-generation tools when the user explicitly asks for a file.
- After receiving a tool result, use it to formulate the final answer.
- Do not expose internal tool implementation details unless asked.
- Keep answers concise and accurate.
"""


# ---------------------------------------------------------
# LLM NODE
# ---------------------------------------------------------

def llm_node(state: AgentState):
    """
    Call Qwen with the current conversation state.
    """

    messages = state["messages"]

    response = llm_with_tools.invoke(
        [
            ("system", SYSTEM_PROMPT),
            *messages,
        ]
    )

    return {
        "messages": [response]
    }