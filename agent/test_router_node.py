from agent.router_node import classify_prompt


if __name__ == "__main__":

    prompts = [
        "What is Jayaditya Roy's educational qualification?",
        "Write a Python function to calculate factorial.",
        "What does this image show?",
    ]

    print("=" * 60)
    print("PHASE 2 ROUTER INTEGRATION TEST")
    print("=" * 60)

    for prompt in prompts:

        category, scores = classify_prompt(
            prompt
        )

        print("\nPrompt:")
        print(prompt)

        print(f"Route: {category}")

        print(
            "Scores: "
            + ", ".join(
                f"{key}={value:.3f}"
                for key, value in scores.items()
            )
        )