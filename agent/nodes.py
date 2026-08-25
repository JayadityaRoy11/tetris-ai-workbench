from langchain_ollama import ChatOllama

from agent.state import AgentState

from agent.tools import (
    rag_search,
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

You have access to tools and must use them when the
user explicitly asks you to perform an operation with a tool.

TOOL RULES:

1. Use rag_search when the user asks for information
   contained in the local document knowledge base.

2. Use execute_python when the user asks you to:
   - calculate something using Python,
   - execute or run Python code,
   - verify a calculation programmatically,
   - generate a computed result using code.

3. When execute_python is required, DO NOT calculate the
   answer yourself. You MUST call execute_python.

4. Use create_word_document when the user requests a DOCX.

5. Use create_excel_workbook when the user requests an XLSX.

6. Use create_powerpoint when the user requests a PPTX.

7. After a tool returns its result, use that result to
   produce the final answer.

8. Never pretend that a tool was executed if it was not.

9. Do not invent information from private documents.
"""


# ---------------------------------------------------------
# ROUTER NODE
# ---------------------------------------------------------

def router_node(state: AgentState):

    messages = state["messages"]

    user_message = None

    for message in reversed(messages):

        if message.type == "human":

            user_message = message.content

            break

    if not user_message:

        return {
            "route": "general",
            "route_scores": {},
        }

    category, scores = classify_prompt(
        user_message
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