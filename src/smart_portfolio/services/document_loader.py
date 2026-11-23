import csv
import io
from pathlib import Path

import fitz
from docx import Document as DocxDocument
from openpyxl import load_workbook


def extract_text(file_bytes: bytes, filename: str) -> str:
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_bytes)

    elif extension in [".txt", ".md"]:
        return file_bytes.decode("utf-8-sig")

    elif extension == ".csv":
        return extract_csv(file_bytes)

    elif extension == ".docx":
        return extract_docx(file_bytes)

    elif extension == ".xlsx":
        return extract_xlsx(file_bytes)

    else:
        raise ValueError(f"Unsupported file type: {extension}")


def extract_pdf(file_bytes: bytes) -> str:
    text = []

    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page in pdf:
            text.append(page.get_text())

    return "\n\n".join(text)


def extract_csv(file_bytes: bytes) -> str:
    content = file_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))

    rows = []

    for row in reader:
        rows.append(
            "\n".join(
                f"{key}: {value}" for key, value in row.items() if value is not None
            )
        )

    return "\n\n".join(rows)


def extract_docx(file_bytes: bytes) -> str:
    document = DocxDocument(io.BytesIO(file_bytes))

    return "\n".join(
        paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
    )


def extract_xlsx(file_bytes: bytes) -> str:
    workbook = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)

    content = []

    for sheet in workbook.worksheets:
        content.append(f"Sheet: {sheet.title}")

        for row in sheet.iter_rows(values_only=True):
            values = [str(value) for value in row if value is not None]

            if values:
                content.append(" | ".join(values))

    workbook.close()

    return "\n".join(content)
