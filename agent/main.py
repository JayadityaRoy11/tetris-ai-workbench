from langchain_core.messages import HumanMessage

from agent.graph import graph


THREAD_ID = "team-tetris-main"


def main():

    print("=" * 60)
    print("TEAM TETRIS - LANGGRAPH AGENT")
    print("=" * 60)

    print("Type 'exit' to quit.")

    config = {
        "configurable": {
            "thread_id": THREAD_ID
        }
    }

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):
            break

        if not question:
            continue

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config=config,
        )

        final_message = result["messages"][-1]

        print("\nTeam Tetris:")
        print(final_message.content)


if __name__ == "__main__":
    main()