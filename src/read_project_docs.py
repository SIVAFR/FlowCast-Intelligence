from docx import Document
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

files = [
    ROOT / "FlowCast_PRD.docx",
    ROOT / "FlowCast_Data_Dictionary.docx"
]

for file in files:
    print("\n" + "=" * 80)
    print(file.name)
    print("=" * 80)

    doc = Document(file)

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            print(paragraph.text)

    for table in doc.tables:
        print("\n[TABLE]")
        for row in table.rows:
            print(" | ".join(cell.text for cell in row.cells))