from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition,
)

from agent.state import AgentState

from agent.nodes import (
    router_node,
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


# TOOLS → LLM
builder.add_edge(
    "tools",
    "llm",
)


# ---------------------------------------------------------
# COMPILE GRAPH
# ---------------------------------------------------------

graph = builder.compile()