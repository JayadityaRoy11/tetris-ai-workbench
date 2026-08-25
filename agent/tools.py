from langchain_core.tools import tool

from rag.rag import build_index, retrieve, DOCS_DIR, DB_DIR
from sandbox.runner import run_code

from agent.file_tools import (
    create_docx,
    create_xlsx,
    create_pptx,
)

# ---------------------------------------------------------
# RAG TOOL
# ---------------------------------------------------------

_rag_collection = None


def initialize_rag():
    global _rag_collection

    if _rag_collection is None:
        print("Initializing RAG knowledge base...")

        _rag_collection = build_index(
            DOCS_DIR,
            DB_DIR
        )

        if _rag_collection is None:
            raise RuntimeError(
                "RAG initialization failed: no documents were found."
            )

    return _rag_collection


@tool
def rag_search(question: str) -> str:
    """
    Search the local private document knowledge base.

    Use this tool when the user asks about information
    that may exist inside the uploaded/private documents.
    """

    collection = initialize_rag()

    retrieved = retrieve(
        collection,
        question,
        top_k=2
    )

    if not retrieved:
        return (
            "No relevant information was found "
            "in the document collection."
        )

    results = []

    for i, (chunk, meta) in enumerate(retrieved, start=1):
        results.append(
            f"[SOURCE {i}]\n"
            f"Document: {meta['source']}\n"
            f"Page: {meta['page']}\n"
            f"Content:\n{chunk}"
        )

    return "\n\n".join(results)


# ---------------------------------------------------------
# CODE EXECUTION TOOL
# ---------------------------------------------------------

@tool
def execute_python(code: str) -> str:
    """
    Execute Python code inside the isolated Docker sandbox.

    Use this tool for calculations, data processing,
    and Python programs that need to be executed safely.
    """

    result = run_code(code)

    if result["success"]:
        return (
            f"Execution successful.\n"
            f"Exit code: {result['exit_code']}\n\n"
            f"STDOUT:\n{result['stdout']}"
        )

    return (
        f"Execution failed.\n"
        f"Exit code: {result['exit_code']}\n"
        f"Timed out: {result['timed_out']}\n\n"
        f"STDOUT:\n{result['stdout']}\n\n"
        f"STDERR:\n{result['stderr']}"
    )

# ---------------------------------------------------------
# WORD TOOL
# ---------------------------------------------------------

@tool
def create_word_document(
    filename: str,
    title: str,
    content: str,
) -> str:
    """
    Create a Word document and save it in the output directory.

    Use this tool when the user asks for a DOCX/Word document.
    """

    return create_docx(
        filename=filename,
        title=title,
        content=content,
    )

# ---------------------------------------------------------
# EXCEL TOOL
# ---------------------------------------------------------

@tool
def create_excel_workbook(
    filename: str,
    sheet_name: str,
    rows: list[list],
) -> str:
    """
    Create an Excel workbook and save it in the output directory.

    Use this tool when the user asks for an XLSX/Excel file.
    """

    return create_xlsx(
        filename=filename,
        sheet_name=sheet_name,
        rows=rows,
    )

# ---------------------------------------------------------
# POWERPOINT TOOL
# ---------------------------------------------------------

@tool
def create_powerpoint(
    filename: str,
    title: str,
    slides: list[dict],
) -> str:
    """
    Create a PowerPoint presentation and save it in the output directory.

    Use this tool when the user asks for a PPTX/PowerPoint presentation.
    """

    return create_pptx(
        filename=filename,
        title=title,
        slides=slides,
    )