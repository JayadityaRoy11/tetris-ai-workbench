from router.router import build_centroids, route


# Build the semantic centroids once when the agent starts.
CENTROIDS = None


def initialize_router():
    global CENTROIDS

    if CENTROIDS is None:
        CENTROIDS = build_centroids()

    return CENTROIDS


def classify_prompt(prompt: str) -> tuple[str, dict]:
    """
    Classify a user prompt using the existing Phase 2
    nearest-centroid semantic router.
    """

    centroids = initialize_router()

    category, scores = route(
        prompt,
        centroids,
    )

    return category, scores