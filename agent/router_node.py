from router.router import build_centroids, route


# ---------------------------------------------------------
# SEMANTIC ROUTER CENTROIDS
# ---------------------------------------------------------

# Build the semantic centroids once when the agent starts.
CENTROIDS = None


def initialize_router():
    global CENTROIDS

    if CENTROIDS is None:
        CENTROIDS = build_centroids()

    return CENTROIDS


# ---------------------------------------------------------
# CLASSIFY TEXT PROMPT
# ---------------------------------------------------------

def classify_prompt(prompt: str) -> tuple[str, dict]:
    """
    Classify a text prompt using the existing Phase 2
    nearest-centroid semantic router.

    This function is only responsible for semantic
    text classification.

    Image detection is handled separately by nodes.py
    using the CURRENT user message.
    """

    centroids = initialize_router()

    category, scores = route(
        prompt,
        centroids,
    )

    return category, scores