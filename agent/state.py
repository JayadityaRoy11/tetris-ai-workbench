from typing import Literal

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """
    State for the Team Tetris agent.
    """

    route: Literal[
        "general",
        "coding",
        "vision",
    ] | None

    route_scores: dict[str, float]