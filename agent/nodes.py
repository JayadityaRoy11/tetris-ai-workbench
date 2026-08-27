from langchain_ollama import ChatOllama

from langchain_core.messages import HumanMessage

from agent.state import AgentState

from agent.tools import (
    rag_search,
    generate_code,
    execute_python,
    create_word_document,
    create_excel_workbook,
    create_powerpoint,
)

from agent.router_node import classify_prompt


# ---------------------------------------------------------
# TOOLS
# ---------------------------------------------------------

TOOLS = [
    rag_search,
    generate_code,
    execute_python,
    create_word_document,
    create_excel_workbook,
    create_powerpoint,
]


# ---------------------------------------------------------
# SPECIALIST MODEL MAP
# ---------------------------------------------------------

MODEL_MAP = {
    "general": "qwen2.5:7b",
    "coding": "qwen2.5:7b",
    "vision": "qwen2.5vl:7b",
}


# ---------------------------------------------------------
# VERIFIED TOOL-CAPABLE AGENT MODEL
# ---------------------------------------------------------

AGENT_MODEL = "qwen2.5:7b"


def get_agent_model():

    print(
        f"[Model] Using agent/tool model: {AGENT_MODEL}"
    )

    return ChatOllama(
        model=AGENT_MODEL,
        temperature=0,
    )

# ---------------------------------------------------------
# MODEL FOR ROUTE
# ---------------------------------------------------------

def get_model_for_route(route: str):

    model_name = MODEL_MAP.get(
        route,
        "qwen2.5:7b",
    )

    print(f"[Model] Using agent/tool model: {model_name}")

    return ChatOllama(
        model=model_name,
        temperature=0,
    )


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are Team Tetris, a local sovereign AI assistant.

You operate entirely through locally hosted models and tools.

TOOL USAGE RULES:

1. Use rag_search ONLY when the user asks for information
   that is likely contained in the local/private documents.

2. Use execute_python when the user explicitly asks to
   execute Python code, or when actual computation/execution
   is required to answer the request.

3. Do NOT use execute_python for simple calculations that
   you can answer directly unless the user specifically
   requests Python execution.

4. Use generate_code when the user asks you to write,
   generate, implement, debug, or refactor Python code.

5. If generated Python code needs to be executed, use
   execute_python after generate_code.

6. Use create_word_document only when the user requests
   a DOCX/Word document.

7. Use create_excel_workbook only when the user requests
   an XLSX/Excel workbook.

8. Use create_powerpoint only when the user requests
   a PPTX/PowerPoint presentation.

9. Do not call a tool merely because it is available.

10. After receiving a tool result, use that result to answer
    the user. Do not repeat the same tool call unless it is
    necessary.

11. Never invent information from private documents.

12. When a tool provides the requested result, do not
    independently fabricate or replace that result.

13. When Python code execution fails, inspect the
    execution error carefully.

14. If the execution failure is caused by incorrect
    generated code, repair the code and call
    generate_code again with the corrected implementation.

15. Do not repeatedly generate the same code after
    an execution failure.

16. Never attempt more than the retry limit provided
    by the system.
"""

# ---------------------------------------------------------
# CURRENT MESSAGE IMAGE DETECTION
# ---------------------------------------------------------

def message_contains_image(message) -> bool:
    """
    Check whether the CURRENT human message contains
    an image.

    This intentionally checks only one message so that
    an old image in conversation history does not force
    every later message into the vision route.
    """

    if not isinstance(message, HumanMessage):
        return False

    content = message.content

    if not isinstance(content, list):
        return False

    for item in content:

        if not isinstance(item, dict):
            continue

        if item.get("type") == "image_url":
            return True

        if item.get("type") == "image":
            return True

    return False

# ---------------------------------------------------------
# IMAGE DETECTION
# ---------------------------------------------------------

def message_contains_image(message) -> bool:
    """
    Check whether a single human message contains
    an actual image payload.
    """

    if not isinstance(message, HumanMessage):
        return False

    content = message.content

    if not isinstance(content, list):
        return False

    for item in content:

        if not isinstance(item, dict):
            continue

        if item.get("type") in (
            "image",
            "image_url",
        ):
            return True

    return False


# ---------------------------------------------------------
# IMAGE FOLLOW-UP DETECTION
# ---------------------------------------------------------

def refers_to_image(text: str) -> bool:
    """
    Detect whether a text-only question is likely referring
    to an image discussed earlier in the conversation.
    """

    text = text.lower()

    image_terms = [
        "image",
        "picture",
        "photo",
        "photograph",
        "diagram",
        "flowchart",
        "figure",
        "visual",
        "shown",
        "shown in it",
        "shown in the image",
        "in the image",
        "in the picture",
        "in that image",
        "in that picture",
        "what does it show",
        "what is shown",
        "what was shown",
        "what was the image",
        "what image",
    ]

    return any(
        term in text
        for term in image_terms
    )

# ---------------------------------------------------------
# ROUTER NODE
# ---------------------------------------------------------

def router_node(state: AgentState):

    messages = state["messages"]

    # ---------------------------------------------------------
    # FIND CURRENT USER MESSAGE
    # ---------------------------------------------------------

    current_user_message = None

    for message in reversed(messages):

        if isinstance(message, HumanMessage):
            current_user_message = message
            break

    if current_user_message is None:

        return {
            "route": "general",
            "route_scores": {},
        }

    # ---------------------------------------------------------
    # CURRENT MESSAGE CONTAINS IMAGE
    # ---------------------------------------------------------

    if message_contains_image(
        current_user_message
    ):

        print("[Router] Image detected")
        print("[Router] Category: vision")

        return {
            "route": "vision",
            "route_scores": {
                "general": 0.0,
                "coding": 0.0,
                "vision": 1.0,
            },
        }

    # ---------------------------------------------------------
    # EXTRACT CURRENT TEXT
    # ---------------------------------------------------------

    current_text = ""

    if isinstance(
        current_user_message.content,
        str,
    ):

        current_text = (
            current_user_message.content
        )

    elif isinstance(
        current_user_message.content,
        list,
    ):

        text_parts = []

        for item in current_user_message.content:

            if (
                isinstance(item, dict)
                and item.get("type") == "text"
            ):

                text = item.get(
                    "text",
                    "",
                )

                if text:
                    text_parts.append(text)

        current_text = " ".join(
            text_parts
        )

    # ---------------------------------------------------------
    # CHECK WHETHER THIS IS A VISION FOLLOW-UP
    # ---------------------------------------------------------

    previous_image_exists = False

    for message in messages[:-1]:

        if message_contains_image(message):

            previous_image_exists = True
            break

    if (
        previous_image_exists
        and refers_to_image(current_text)
    ):

        print("[Router] Previous image referenced")
        print("[Router] Category: vision")

        return {
            "route": "vision",
            "route_scores": {
                "general": 0.0,
                "coding": 0.0,
                "vision": 1.0,
            },
        }

    # ---------------------------------------------------------
    # NORMAL SEMANTIC ROUTING
    # ---------------------------------------------------------

    category, scores = classify_prompt(
        current_text
    )

    print(
        f"\n[Router] Category: {category}"
    )

    print(
        "[Router] Scores: "
        + ", ".join(
            f"{key}={value:.3f}"
            for key, value in scores.items()
        )
    )

    return {
        "route": category,
        "route_scores": scores,
    }

# ---------------------------------------------------------
# PREPARE MESSAGES FOR SELECTED MODEL
# ---------------------------------------------------------

def prepare_messages_for_model(
    messages,
    route: str,
):
    """
    Prepare conversation history for the selected model.

    Vision models receive the original multimodal messages.

    Text-only models receive the text conversation with
    previous image payloads removed.
    """

    # Vision route can receive images.
    if route == "vision":
        return messages

    cleaned_messages = []

    for message in messages:

        # -------------------------------------------------
        # HUMAN MULTIMODAL MESSAGE
        # -------------------------------------------------

        if (
            message.type == "human"
            and isinstance(message.content, list)
        ):

            text_parts = []

            for item in message.content:

                if not isinstance(item, dict):
                    continue

                # Keep text from the original message.
                if item.get("type") == "text":

                    text = item.get(
                        "text",
                        "",
                    )

                    if text:
                        text_parts.append(text)

                # Do NOT pass image payloads to
                # qwen2.5:7b / other text-only models.
                elif item.get("type") in (
                    "image",
                    "image_url",
                ):

                    text_parts.append(
                        "[An image was provided in this earlier message.]"
                    )

            # Rebuild the message using text only.
            cleaned_messages.append(
                HumanMessage(
                    content="\n".join(text_parts)
                )
            )

        else:

            cleaned_messages.append(message)

    return cleaned_messages


# ---------------------------------------------------------
# LLM NODE
# ---------------------------------------------------------

def llm_node(state: AgentState):

    route = state.get(
        "route",
        "general",
    )

    llm = get_model_for_route(route)

    messages = state["messages"]

    # ---------------------------------------------------------
    # VISION ROUTE
    # ---------------------------------------------------------
    # qwen2.5vl:7b does not support tool calling in the
    # current Ollama setup.
    #
    # Therefore, vision requests bypass the tool system
    # and receive the original multimodal messages.
    # ---------------------------------------------------------

    if route == "vision":

        print(
            "[Vision] Using vision model without tools"
        )

        response = llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                *messages,
            ]
        )

        return {
            "messages": [response]
        }

    # ---------------------------------------------------------
    # GENERAL / CODING ROUTES
    # ---------------------------------------------------------
    # Text-only models must NOT receive image payloads
    # from previous conversation turns.
    #
    # prepare_messages_for_model() converts previous
    # multimodal messages into text-only messages.
    # ---------------------------------------------------------

    prepared_messages = prepare_messages_for_model(
        messages,
        route,
    )

    # ---------------------------------------------------------
    # TOOL-CAPABLE MODEL
    # ---------------------------------------------------------

    llm_with_tools = llm.bind_tools(
        TOOLS,
        tool_choice="required",
    )

    response = llm_with_tools.invoke(
        [
            ("system", SYSTEM_PROMPT),
            *prepared_messages,
        ]
    )

    return {
        "messages": [response]
    }

    # ---------------------------------------------------------
    # GENERAL / CODING ROUTES
    # ---------------------------------------------------------
    # These models support the tool-calling pipeline.
    # ---------------------------------------------------------

    llm_with_tools = llm.bind_tools(
        TOOLS,
        tool_choice="required",
    )

    response = llm_with_tools.invoke(
        [
            ("system", SYSTEM_PROMPT),
            *messages,
        ]
    )

    return {
        "messages": [response]
    }