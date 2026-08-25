from agent.tools import rag_search


if __name__ == "__main__":
    question = "What is Jayaditya Roy's educational qualification?"

    result = rag_search.invoke(question)

    print("\n" + "=" * 60)
    print("RAG TOOL RESULT")
    print("=" * 60)
    print(result)