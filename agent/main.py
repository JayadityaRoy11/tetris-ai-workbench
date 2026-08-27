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
    print(
        "For images use: "
        "/image \"<path>\" <question>"
    )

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

            image_input = question[7:].strip()

            # -------------------------------------------------
            # EXTRACT IMAGE PATH + OPTIONAL QUESTION
            # -------------------------------------------------

            if image_input.startswith('"'):

                closing_quote = image_input.find('"', 1)

                if closing_quote == -1:

                    print(
                        "\n[Vision Error] "
                        "Missing closing quote around image path."
                    )

                    continue

                image_path = image_input[
                    1:closing_quote
                ]

                user_request = image_input[
                    closing_quote + 1:
                ].strip()

            elif image_input.startswith("'"):

                closing_quote = image_input.find("'", 1)

                if closing_quote == -1:

                    print(
                        "\n[Vision Error] "
                        "Missing closing quote around image path."
                    )

                    continue

                image_path = image_input[
                    1:closing_quote
                ]

                user_request = image_input[
                    closing_quote + 1:
                ].strip()

            else:

                # -------------------------------------------------
                # PATH WITHOUT QUOTES
                # -------------------------------------------------

                parts = image_input.split(
                    maxsplit=1
                )

                image_path = parts[0]

                user_request = (
                    parts[1]
                    if len(parts) > 1
                    else ""
                )

            # -------------------------------------------------
            # LOAD IMAGE
            # -------------------------------------------------

            try:

                image_url = image_to_data_url(
                    image_path
                )

                print(
                    f"[Vision] Loading image: "
                    f"{image_path}"
                )

                # -------------------------------------------------
                # IMAGE + USER QUESTION
                # -------------------------------------------------

                message = HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": (
                                user_request
                                if user_request
                                else (
                                    "Analyze this image "
                                    "and describe what "
                                    "you see."
                                )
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