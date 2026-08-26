from langchain_ollama import ChatOllama

from agent.state import AgentState

from agent.tools import (
    rag_search,
    generate_code,
    execute_python,
    create_word_document,
    create_excel_workbook,
    create_powerpoint,
)

from agent.router_node import classify_prompt


# ---------------------------------------------------------
# TOOLS
# ---------------------------------------------------------

TOOLS = [
    rag_search,
    generate_code,
    execute_python,
    create_word_document,
    create_excel_workbook,
    create_powerpoint,
]


# ---------------------------------------------------------
# SPECIALIST MODEL MAP
# ---------------------------------------------------------

MODEL_MAP = {
    "general": "qwen2.5:7b",
    "coding": "qwen2.5:7b",
    "vision": "qwen2.5vl:7b",
}


# ---------------------------------------------------------
# VERIFIED TOOL-CAPABLE AGENT MODEL
# ---------------------------------------------------------

AGENT_MODEL = "qwen2.5:7b"


def get_agent_model():

    print(
        f"[Model] Using agent/tool model: {AGENT_MODEL}"
    )

    return ChatOllama(
        model=AGENT_MODEL,
        temperature=0,
    )

# ---------------------------------------------------------
# MODEL FOR ROUTE
# ---------------------------------------------------------

def get_model_for_route(route: str):

    model_name = MODEL_MAP.get(
        route,
        "qwen2.5:7b",
    )

    print(f"[Model] Using agent/tool model: {model_name}")

    return ChatOllama(
        model=model_name,
        temperature=0,
    )


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are Team Tetris, a local sovereign AI assistant.

You have access to tools.

IMPORTANT TOOL RULES:

1. If the user explicitly asks you to use execute_python,
   you MUST call execute_python.

2. If the user asks you to use generate_code and then
   execute_python:
      - First call generate_code.
      - Take the generated Python code.
      - Then call execute_python with that generated code.
      - Do NOT calculate or simulate the result yourself.

3. If a tool returns generated code and another tool is
   required to process that code, continue the tool-call
   chain until the requested operation is complete.

4. Never replace an explicitly requested tool execution
   with your own reasoning.

5. Use rag_search for information contained in the local
   private document knowledge base.

6. Use execute_python for calculations, data processing,
   and Python programs that need actual execution.

7. Use file-generation tools when the user requests DOCX,
   XLSX, or PPTX files.

8. Do not invent information from private documents.
"""


# ---------------------------------------------------------
# ROUTER NODE
# ---------------------------------------------------------

def router_node(state: AgentState):

    messages = state["messages"]

    # ---------------------------------------------------------
    # BUILD RECENT CONVERSATION CONTEXT
    # ---------------------------------------------------------

    conversation_parts = []

    for message in messages[-6:]:

        if message.type == "human":
            conversation_parts.append(
                f"User: {message.content}"
            )

        elif message.type == "ai":
            # Avoid dumping huge model responses into the router.
            content = message.content

            if content:
                conversation_parts.append(
                    f"Assistant: {content[-1000:]}"
                )

    conversation_context = "\n".join(
        conversation_parts
    )

    # ---------------------------------------------------------
    # FALLBACK
    # ---------------------------------------------------------

    if not conversation_context:

        return {
            "route": "general",
            "route_scores": {},
        }

    # ---------------------------------------------------------
    # ROUTE USING CONVERSATION CONTEXT
    # ---------------------------------------------------------

    category, scores = classify_prompt(
        conversation_context
    )

    print(
        f"\n[Router] Category: {category}"
    )

    print(
        "[Router] Scores: "
        + ", ".join(
            f"{key}={value:.3f}"
            for key, value in scores.items()
        )
    )

    return {
        "route": category,
        "route_scores": scores,
    }

# ---------------------------------------------------------
# LLM NODE
# ---------------------------------------------------------

def llm_node(state: AgentState):

    route = state.get(
        "route",
        "general",
    )

    llm = get_model_for_route(route)

    # Force the selected model to make a tool call.
    llm_with_tools = llm.bind_tools(
        TOOLS,
        tool_choice="required",
    )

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