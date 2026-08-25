from agent.file_tools import create_pptx


if __name__ == "__main__":

    slides = [
        {
            "title": "Problem",
            "content": "Confidential industrial work cannot rely on cloud AI systems.",
        },
        {
            "title": "Solution",
            "content": "Team Tetris provides an on-premise agentic AI workbench.",
        },
        {
            "title": "Architecture",
            "content": "Local LLM + RAG + Docker sandbox + LangGraph.",
        },
    ]

    path = create_pptx(
        filename="test_presentation.pptx",
        title="Team Tetris",
        slides=slides,
    )

    print("=" * 60)
    print("PPTX GENERATION TEST")
    print("=" * 60)
    print(f"Created: {path}")