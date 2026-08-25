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
# AUTOMATIC CODE EXECUTION NODE
# ---------------------------------------------------------

def execute_generated_code(state: AgentState):

    messages = state["messages"]

    # Find the most recent generate_code result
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

    print("\n[Pipeline] generate_code completed")
    print("[Pipeline] Sending generated code to execute_python")

    result = execute_python.invoke(
        {
            "code": generated_code
        }
    )

    print("[Pipeline] execute_python completed")

    return {
        "messages": [
            ToolMessage(
                content=result,
                tool_call_id="generated-code-execution",
                name="execute_python",
            )
        ]
    }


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

builder = StateGraph(AgentState)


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


# ROUTER → LLM

builder.add_edge(
    "router",
    "llm",
)


# LLM → TOOLS or END

builder.add_conditional_edges(
    "llm",
    tools_condition,
    {
        "tools": "tools",
        END: END,
    },
)


# TOOLS → either:
#
# generate_code → execute_generated_code
#
# normal tool → LLM

builder.add_conditional_edges(
    "tools",
    after_tools,
    {
        "execute_generated_code": "execute_generated_code",
        "llm": "llm",
    },
)


# EXECUTE GENERATED CODE → LLM

builder.add_edge(
    "execute_generated_code",
    "llm",
)


# ---------------------------------------------------------
# LOCAL PERSISTENT MEMORY
# ---------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DB_PATH = DATA_DIR / "chat_history.db"

# Create a persistent SQLite connection
conn = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False,
)

checkpointer = SqliteSaver(conn)


# ---------------------------------------------------------
# COMPILE GRAPH WITH MEMORY
# ---------------------------------------------------------

graph = builder.compile(
    checkpointer=checkpointer
)