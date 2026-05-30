from __future__ import annotations

from datetime import datetime
import textwrap
from typing import Iterable


PAGE_WIDTH = 612
PAGE_HEIGHT = 792
MARGIN_X = 48
MARGIN_TOP = 54
MARGIN_BOTTOM = 48
BODY_WIDTH_CHARS = 88


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _clean_text(value: object, fallback: str = "--") -> str:
    text = str(value if value is not None else "").strip()
    if not text:
        return fallback

    replacements = {
        "â€”": "-",
        "â€“": "-",
        "â†’": "->",
        "Ã©": "e",
        "Ã¨": "e",
        "Ãª": "e",
        "Ã ": "a",
        "Ã´": "o",
        "Ã»": "u",
        "Ã§": "c",
        "\r\n": "\n",
        "\r": "\n",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _format_confidence(value: object) -> str:
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "--"


def _split_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _wrap(text: str, width: int = BODY_WIDTH_CHARS) -> list[str]:
    wrapped: list[str] = []
    for raw_line in _split_lines(_clean_text(text)):
        lines = textwrap.wrap(
            raw_line,
            width=width,
            break_long_words=False,
            replace_whitespace=True,
        )
        wrapped.extend(lines or [""])
    return wrapped or ["--"]


def _kv(label: str, value: object) -> str:
    return f"{label}: {_clean_text(value)}"


class _PdfWriter:
    def __init__(self) -> None:
        self.pages: list[list[str]] = []
        self.current: list[str] = []
        self.y = PAGE_HEIGHT - MARGIN_TOP
        self._new_page()

    def _new_page(self) -> None:
        if self.current:
            self.pages.append(self.current)
        self.current = ["BT", f"{MARGIN_X} {PAGE_HEIGHT - MARGIN_TOP} Td"]
        self.y = PAGE_HEIGHT - MARGIN_TOP

    def _set_font(self, font: str, size: int) -> None:
        self.current.append(f"/{font} {size} Tf")

    def _line(self, text: str, *, font: str = "F1", size: int = 10, leading: int = 14) -> None:
        if self.y - leading < MARGIN_BOTTOM:
            self.current.append("ET")
            self._new_page()
        self._set_font(font, size)
        self.current.append(f"({_pdf_escape(text)}) Tj")
        self.current.append(f"0 -{leading} Td")
        self.y -= leading

    def space(self, height: int = 8) -> None:
        if self.y - height < MARGIN_BOTTOM:
            self.current.append("ET")
            self._new_page()
            return
        self.current.append(f"0 -{height} Td")
        self.y -= height

    def title(self, text: str) -> None:
        self._line(_clean_text(text), font="F2", size=18, leading=23)
        self.space(6)

    def section(self, text: str) -> None:
        self.space(8)
        self._line(_clean_text(text).upper(), font="F2", size=11, leading=16)

    def paragraph(self, text: str) -> None:
        for line in _wrap(text):
            self._line(line, size=10, leading=14)
        self.space(4)

    def key_values(self, rows: Iterable[tuple[str, object]], *, width: int = 74) -> None:
        for label, value in rows:
            for line in _wrap(_kv(label, value), width=width):
                self._line(line, size=10, leading=14)
        self.space(4)

    def bullets(self, rows: Iterable[object], *, width: int = 82) -> None:
        for row in rows:
            text = _clean_text(row)
            wrapped = textwrap.wrap(
                text,
                width=width,
                break_long_words=False,
                replace_whitespace=True,
            ) or ["--"]
            self._line(f"- {wrapped[0]}", size=10, leading=14)
            for continuation in wrapped[1:]:
                self._line(f"  {continuation}", size=10, leading=14)
        self.space(4)

    def finish(self) -> bytes:
        if not self.current or self.current[-1] != "ET":
            self.current.append("ET")
        self.pages.append(self.current)
        return _build_pdf(self.pages)


def _build_pdf(pages: list[list[str]]) -> bytes:
    objects: list[bytes] = []
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")

    page_object_ids = [3 + index * 2 for index in range(len(pages))]
    kid_refs = " ".join(f"{object_id} 0 R" for object_id in page_object_ids)
    objects.append(
        f"2 0 obj << /Type /Pages /Count {len(pages)} /Kids [{kid_refs}] >> endobj\n".encode(
            "ascii"
        )
    )

    font_object_id = 3 + len(pages) * 2
    for index, commands in enumerate(pages):
        page_id = page_object_ids[index]
        content_id = page_id + 1
        stream = "\n".join(commands).encode("latin-1", errors="replace")
        page = (
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << /Font << /F1 {font_object_id} 0 R /F2 {font_object_id + 1} 0 R >> >> "
            f"/Contents {content_id} 0 R >> endobj\n"
        )
        objects.append(page.encode("ascii"))
        objects.append(
            f"{content_id} 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        )

    objects.append(
        f"{font_object_id} 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        f"{font_object_id + 1} 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n".encode(
            "ascii"
        )
    )

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = b""
    cursor = len(header)
    for obj in objects:
        offsets.append(cursor)
        body += obj
        cursor += len(obj)

    xref_start = cursor
    xref = [b"xref\n", f"0 {len(objects) + 1}\n".encode("ascii"), b"0000000000 65535 f \n"]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        b"trailer << /Size "
        + str(len(objects) + 1).encode("ascii")
        + b" /Root 1 0 R >>\nstartxref\n"
        + str(xref_start).encode("ascii")
        + b"\n%%EOF"
    )
    return header + body + b"".join(xref) + trailer


def generate_pdf_report(
    case_id: str,
    diagnosis: dict,
    report_agent1: str,
    symptoms: str,
    active_zone: str,
) -> bytes:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    label = _clean_text(diagnosis.get("label"), "--")
    pathology = _clean_text(diagnosis.get("pathology"), "--")
    confidence = _format_confidence(diagnosis.get("confidence", 0))
    clinical_lines = _split_lines(_clean_text(symptoms, "No clinical input submitted."))
    vision_lines = _split_lines(_clean_text(report_agent1, "No radiographic report available."))

    writer = _PdfWriter()
    writer.title("MedAI Vision - AI-Assisted Clinico-Radiological Report")
    writer.key_values(
        [
            ("Generated on", now),
            ("Case ID", case_id),
            ("Document purpose", "Decision-support summary to be validated by a qualified clinician"),
        ]
    )

    writer.section("Results Summary")
    writer.key_values(
        [
            ("Status", label),
            ("Detected pathology", pathology),
            ("Confidence score", confidence),
            ("Estimated severity", diagnosis.get("severity", "--")),
            ("Image-clinical concordance", diagnosis.get("concordance", "--")),
            ("Proposed decision", diagnosis.get("decision", "--")),
        ]
    )

    writer.section("Clinical Interpretation")
    writer.paragraph(diagnosis.get("argumentation", "--"))

    writer.section("Radiographic Analysis - Agent 1")
    writer.key_values([("Grad-CAM active zone", active_zone)])
    writer.bullets(vision_lines)

    writer.section("Submitted Clinical Data")
    writer.bullets(clinical_lines)

    writer.section("Recommendations")
    writer.paragraph(diagnosis.get("recommendation", "--"))

    writer.section("Limitations and Medical Validation")
    writer.paragraph(
        diagnosis.get(
            "warning",
            "This report is intended for diagnostic support only. Any medical decision must be validated by a qualified physician.",
        )
    )

    return writer.finish()
