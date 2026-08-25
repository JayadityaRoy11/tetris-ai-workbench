from langchain_core.messages import HumanMessage

from agent.graph import graph


def main():

    print("=" * 60)
    print("TEAM TETRIS - LANGGRAPH AGENT")
    print("=" * 60)

    print("Type 'exit' to quit.")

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
            }
        )

        final_message = result["messages"][-1]

        print("\nTeam Tetris:")
        print(final_message.content)


if __name__ == "__main__":
    main()