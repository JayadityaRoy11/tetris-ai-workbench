from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from agent.state import AgentState
from agent.nodes import (
    llm_node,
    TOOLS,
)


# ---------------------------------------------------------
# TOOL NODE
# ---------------------------------------------------------

tool_node = ToolNode(
    TOOLS,
    handle_tool_errors=True,
)


# ---------------------------------------------------------
# BUILD GRAPH
# ---------------------------------------------------------

builder = StateGraph(AgentState)


# Nodes
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)


# START → LLM
builder.add_edge(
    START,
    "llm",
)


# LLM → tools OR END
builder.add_conditional_edges(
    "llm",
    tools_condition,
    {
        "tools": "tools",
        END: END,
    },
)


# Tools → LLM
builder.add_edge(
    "tools",
    "llm",
)


# ---------------------------------------------------------
# COMPILE
# ---------------------------------------------------------

graph = builder.compile()