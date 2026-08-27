import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import ToolMessage

from agent.state import AgentState

from agent.nodes import (
    router_node,
    llm_node,
    TOOLS,
    get_model_for_route,
)

from agent.tools import execute_python


# ---------------------------------------------------------
# TOOL NODE
# ---------------------------------------------------------

tool_node = ToolNode(
    TOOLS,
    handle_tool_errors=True,
)


# ---------------------------------------------------------
# CODE REPAIR SETTINGS
# ---------------------------------------------------------

MAX_CODE_REPAIR_ATTEMPTS = 3


# ---------------------------------------------------------
# CODE EXTRACTION
# ---------------------------------------------------------

def extract_python_code(content: str) -> str:
    """
    Extract Python code from a model response.

    Supports:

        ```python
        code
        ```

    or plain Python code.
    """

    content = str(content).strip()

    if "```python" in content:

        code = content.split(
            "```python",
            1
        )[1]

        if "```" in code:
            code = code.split(
                "```",
                1
            )[0]

        return code.strip()

    if "```" in content:

        code = content.split(
            "```",
            1
        )[1]

        if "```" in code:
            code = code.split(
                "```",
                1
            )[0]

        return code.strip()

    return content


# ---------------------------------------------------------
# EXECUTION ERROR DETECTION
# ---------------------------------------------------------

def execution_failed(result) -> bool:
    """
    Determine whether execute_python returned an error.
    """

    text = str(result).lower()

    error_markers = [
        "traceback",
        "error:",
        "exception:",
        "typeerror",
        "valueerror",
        "nameerror",
        "syntaxerror",
        "attributeerror",
        "indexerror",
        "keyerror",
        "runtimeerror",
        "execution failed",
    ]

    return any(
        marker in text
        for marker in error_markers
    )


# ---------------------------------------------------------
# AUTOMATIC CODE EXECUTION + REPAIR NODE
# ---------------------------------------------------------

def execute_generated_code(state: AgentState):

    messages = state["messages"]

    # -----------------------------------------------------
    # FIND MOST RECENT GENERATED CODE
    # -----------------------------------------------------

    generated_code = None

    for message in reversed(messages):

        if isinstance(message, ToolMessage):

            if message.name == "generate_code":

                generated_code = message.content

                break

    if not generated_code:

        return {
            "messages": []
        }

    generated_code = extract_python_code(
        generated_code
    )

    # -----------------------------------------------------
    # CODING MODEL FOR REPAIR
    # -----------------------------------------------------

    repair_model = get_model_for_route(
        "coding"
    )

    # -----------------------------------------------------
    # CURRENT CODE
    # -----------------------------------------------------

    current_code = generated_code

    # -----------------------------------------------------
    # EXECUTION + REPAIR LOOP
    # -----------------------------------------------------

    for attempt in range(
        1,
        MAX_CODE_REPAIR_ATTEMPTS + 1,
    ):

        print(
            f"\n[Pipeline] Code execution attempt {attempt}"
        )

        print(
            "[Pipeline] Sending generated code "
            "to execute_python"
        )

        result = execute_python.invoke(
            {
                "code": current_code
            }
        )

        print(
            "[Pipeline] execute_python completed"
        )

        # -------------------------------------------------
        # SUCCESS
        # -------------------------------------------------

        if not execution_failed(result):

            print(
                "[Pipeline] Code execution SUCCESS"
            )

            print(
                "[Pipeline] Execution successful "
                "→ final response"
            )

            return {
                "messages": [
                    ToolMessage(
                        content=str(result),
                        tool_call_id=(
                            "generated-code-execution"
                        ),
                        name="execute_python",
                    )
                ]
            }

        # -------------------------------------------------
        # FAILURE
        # -------------------------------------------------

        print(
            "[Pipeline] Code execution ERROR"
        )

        # -------------------------------------------------
        # MAX ATTEMPTS REACHED
        # -------------------------------------------------

        if attempt >= MAX_CODE_REPAIR_ATTEMPTS:

            print(
                "[Pipeline] Maximum repair attempts reached"
            )

            return {
                "messages": [
                    ToolMessage(
                        content=str(result),
                        tool_call_id=(
                            "generated-code-execution"
                        ),
                        name="execute_python",
                    )
                ]
            }

        # -------------------------------------------------
        # SEND ERROR TO CODING MODEL
        # -------------------------------------------------

        print(
            "[Pipeline] Sending error to coding model"
        )

        repair_prompt = f"""
You are repairing Python code that failed during execution.

Original Python code:

{current_code}

Execution result/error:

{result}

Fix the Python code so that it correctly performs
the original user's request.

IMPORTANT RULES:

- Return ONLY the corrected Python code.
- Do NOT explain the error.
- Do NOT include markdown.
- Do NOT include code fences.
- Do NOT change the user's intended task.
- The returned response must be directly executable Python code.
"""

        repair_response = repair_model.invoke(
            repair_prompt
        )

        repaired_code = extract_python_code(
            repair_response.content
        )

        print(
            "[Pipeline] Code repaired"
        )

        current_code = repaired_code

# ---------------------------------------------------------
# DECIDE WHAT TO DO AFTER TOOLS
# ---------------------------------------------------------

def after_tools(state: AgentState):

    messages = state["messages"]

    if not messages:
        return "llm"

    last_message = messages[-1]

    # If generate_code was just executed,
    # automatically execute the generated Python.
    if isinstance(last_message, ToolMessage):

        if last_message.name == "generate_code":
            return "execute_generated_code"

    return "llm"


# ---------------------------------------------------------
# BUILD GRAPH
# ---------------------------------------------------------

builder = StateGraph(
    AgentState
)


# ---------------------------------------------------------
# NODES
# ---------------------------------------------------------

builder.add_node(
    "router",
    router_node,
)

builder.add_node(
    "llm",
    llm_node,
)

builder.add_node(
    "tools",
    tool_node,
)

builder.add_node(
    "execute_generated_code",
    execute_generated_code,
)


# ---------------------------------------------------------
# EDGES
# ---------------------------------------------------------

# START → ROUTER

builder.add_edge(
    START,
    "router",
)


# ---------------------------------------------------------
# ROUTER → LLM
# ---------------------------------------------------------

builder.add_edge(
    "router",
    "llm",
)


# ---------------------------------------------------------
# LLM → TOOLS or END
# ---------------------------------------------------------

builder.add_conditional_edges(
    "llm",
    tools_condition,
    {
        "tools": "tools",
        END: END,
    },
)


# ---------------------------------------------------------
# TOOLS → EXECUTION OR LLM
# ---------------------------------------------------------

builder.add_conditional_edges(
    "tools",
    after_tools,
    {
        "execute_generated_code": "execute_generated_code",
        "llm": "llm",
    },
)


# ---------------------------------------------------------
# EXECUTE GENERATED CODE → LLM
# ---------------------------------------------------------

builder.add_edge(
    "execute_generated_code",
    "llm",
)


# ---------------------------------------------------------
# LOCAL PERSISTENT MEMORY
# ---------------------------------------------------------

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


DB_PATH = (
    DATA_DIR
    / "chat_history.db"
)


# ---------------------------------------------------------
# SQLITE CONNECTION
# ---------------------------------------------------------

conn = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False,
)


checkpointer = SqliteSaver(
    conn
)


# ---------------------------------------------------------
# COMPILE GRAPH WITH MEMORY
# ---------------------------------------------------------

graph = builder.compile(
    checkpointer=checkpointer
)