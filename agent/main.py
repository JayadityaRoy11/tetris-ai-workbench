import base64
import mimetypes
from pathlib import Path

from langchain_core.messages import HumanMessage

from agent.graph import graph


def image_to_data_url(image_path: str) -> str:
    """
    Convert a local image into a base64 data URL
    that can be passed to the vision model.
    """

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    mime_type, _ = mimetypes.guess_type(path)

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(
            "The selected file is not a supported image."
        )

    image_bytes = path.read_bytes()

    encoded = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


def main():

    print("=" * 60)
    print("TEAM TETRIS - LANGGRAPH AGENT")
    print("=" * 60)

    print("Type 'exit' to quit.")
    print("For images use: /image <path>")

    # ---------------------------------------------------------
    # CONVERSATION THREAD
    # ---------------------------------------------------------

    thread_id = input(
        "\nEnter conversation ID "
        "(press Enter for 'default'): "
    ).strip()

    if not thread_id:
        thread_id = "default"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    print(
        f"\n[Session] Thread ID: {thread_id}"
    )

    # ---------------------------------------------------------
    # CHAT LOOP
    # ---------------------------------------------------------

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):
            break

        if not question:
            continue

        # -----------------------------------------------------
        # IMAGE INPUT
        # -----------------------------------------------------

        if question.lower().startswith("/image "):

            image_path = question[7:].strip()

            # Remove surrounding quotes from Windows paths
            if (
                len(image_path) >= 2
                and image_path[0] == image_path[-1]
                and image_path[0] in ('"', "'")
            ):
                image_path = image_path[1:-1]

            try:

                image_url = image_to_data_url(
                    image_path
                )

                print(
                    f"[Vision] Loading image: "
                    f"{image_path}"
                )

                message = HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": (
                                "Analyze this image and "
                                "answer the user's request."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url
                            },
                        },
                    ]
                )

            except Exception as error:

                print(
                    f"\n[Vision Error] {error}"
                )

                continue

        else:

            # -------------------------------------------------
            # NORMAL TEXT INPUT
            # -------------------------------------------------

            message = HumanMessage(
                content=question
            )

        # -----------------------------------------------------
        # INVOKE LANGGRAPH
        # -----------------------------------------------------

        result = graph.invoke(
            {
                "messages": [message]
            },
            config=config,
        )

        # -----------------------------------------------------
        # FINAL RESPONSE
        # -----------------------------------------------------

        final_message = result["messages"][-1]

        print("\nTeam Tetris:")
        print(final_message.content)


if __name__ == "__main__":
    main()