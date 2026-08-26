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

You operate entirely through locally hosted models and tools.

TOOL USAGE RULES:

1. Use rag_search ONLY when the user asks for information
   that is likely contained in the local/private documents.

2. Use execute_python when the user explicitly asks to
   execute Python code, or when actual computation/execution
   is required to answer the request.

3. Do NOT use execute_python for simple calculations that
   you can answer directly unless the user specifically
   requests Python execution.

4. Use generate_code when the user asks you to write,
   generate, implement, debug, or refactor Python code.

5. If generated Python code needs to be executed, use
   execute_python after generate_code.

6. Use create_word_document only when the user requests
   a DOCX/Word document.

7. Use create_excel_workbook only when the user requests
   an XLSX/Excel workbook.

8. Use create_powerpoint only when the user requests
   a PPTX/PowerPoint presentation.

9. Do not call a tool merely because it is available.

10. After receiving a tool result, use that result to answer
    the user. Do not repeat the same tool call unless it is
    necessary.

11. Never invent information from private documents.

12. When a tool provides the requested result, do not
    independently fabricate or replace that result.
"""


# ---------------------------------------------------------
# ROUTER NODE
# ---------------------------------------------------------

def router_node(state: AgentState):

    messages = state["messages"]

    # ---------------------------------------------------------
    # CHECK FOR IMAGE INPUT
    # ---------------------------------------------------------

    for message in reversed(messages):

        if message.type != "human":
            continue

        content = message.content

        if isinstance(content, list):

            for item in content:

                if isinstance(item, dict):

                    if item.get("type") == "image_url":

                        print(
                            "\n[Router] Image detected"
                        )

                        print(
                            "[Router] Category: vision"
                        )

                        return {
                            "route": "vision",
                            "route_scores": {
                                "general": 0.0,
                                "coding": 0.0,
                                "vision": 1.0,
                            },
                        }

    # ---------------------------------------------------------
    # BUILD RECENT TEXT CONVERSATION CONTEXT
    # ---------------------------------------------------------

    conversation_parts = []

    for message in messages[-6:]:

        if message.type == "human":

            content = message.content

            # Ignore structured image content here.
            if isinstance(content, str):

                conversation_parts.append(
                    f"User: {content}"
                )

        elif message.type == "ai":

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
    # SEMANTIC ROUTING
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

    messages = state["messages"]

    # ---------------------------------------------------------
    # VISION MODEL
    # ---------------------------------------------------------
    # Qwen2.5-VL does not support Ollama tool calling.
    # Therefore, do NOT bind tools to the vision model.

    if route == "vision":

        response = llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                *messages,
            ]
        )

        return {
            "messages": [response]
        }

    # ---------------------------------------------------------
    # GENERAL / CODING MODELS
    # ---------------------------------------------------------

    llm_with_tools = llm.bind_tools(
        TOOLS,
        tool_choice="required",
    )

    response = llm_with_tools.invoke(
        [
            ("system", SYSTEM_PROMPT),
            *messages,
        ]
    )

    return {
        "messages": [response]
    }