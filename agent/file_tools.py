from pathlib import Path

from docx import Document
from openpyxl import Workbook
from pptx import Presentation


OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_docx(
    filename: str,
    title: str,
    content: str,
) -> str:
    """
    Create a Word document in the output directory.
    """

    path = OUTPUT_DIR / filename

    document = Document()

    document.add_heading(title, level=1)

    for paragraph in content.split("\n"):
        paragraph = paragraph.strip()

        if paragraph:
            document.add_paragraph(paragraph)

    document.save(path)

    return str(path)


def create_xlsx(
    filename: str,
    sheet_name: str,
    rows: list[list],
) -> str:
    """
    Create an Excel workbook in the output directory.
    """

    path = OUTPUT_DIR / filename

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = sheet_name

    for row in rows:
        worksheet.append(row)

    workbook.save(path)

    return str(path)


def create_pptx(
    filename: str,
    title: str,
    slides: list[dict],
) -> str:
    """
    Create a PowerPoint presentation.
    """

    path = OUTPUT_DIR / filename

    presentation = Presentation()

    title_slide = presentation.slides.add_slide(
        presentation.slide_layouts[0]
    )

    title_slide.shapes.title.text = title

    for slide_data in slides:
        slide = presentation.slides.add_slide(
            presentation.slide_layouts[1]
        )

        slide.shapes.title.text = slide_data.get(
            "title",
            "Untitled"
        )

        slide.placeholders[1].text = slide_data.get(
            "content",
            ""
        )

    presentation.save(path)

    return str(path)