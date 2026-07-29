"""Markdown -> PDF export using ReportLab, styled to evoke a LaTeX-typeset document
(serif font, justified body text, numbered section headings, real table rendering).

Deliberately NOT using WeasyPrint/wkhtmltopdf/a LaTeX toolchain: those need system
libraries (Pango/Cairo, or a multi-GB LaTeX distribution) that broke this project's dev
environment once already. ReportLab is pure Python — zero system dependencies.
"""
import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.platypus.flowables import HRFlowable

from src.config import REPORTS_DIR

logger = logging.getLogger(__name__)

# DeepScholar report palette (matches the Streamlit UI).
_INK = colors.HexColor("#1E2033")
_PRIMARY = colors.HexColor("#6C5CE7")
_PRIMARY_DK = colors.HexColor("#5A4BD6")
_ACCENT = colors.HexColor("#00C2A8")
_LINE = colors.HexColor("#E7E7F0")


# Classic academic serif (Times) — pre-registered by ReportLab with WinAnsi encoding,
# so it renders French accents, œ, €, ½, curly quotes, en/em dashes, etc. out of the box.
# Characters OUTSIDE that charset (e.g. the script small L 'ℓ', Greek, math symbols) are
# transliterated by _sanitize_glyphs so the PDF never shows a ■ tofu box.
_FONT = "Times-Roman"
_FONT_BOLD = "Times-Bold"
_FONT_ITALIC = "Times-Italic"

# Citation → URL map for the report currently being rendered (set by markdown_to_pdf).
# _ACTIVE_CITATION_NUMS is the set of valid bibliography numbers; in-text [n] links to
# the internal anchor "ref{n}" only for numbers that actually have a bibliography entry.
_ACTIVE_CITATION_URLS: dict[int, str] = {}
_ACTIVE_CITATION_NUMS: set[int] = set()
_CITATION_RE = re.compile(r"\[(\d{1,3})\]")
# Bibliography entry at line start, tolerating optional **bold** markers: "**[1]**" / "[1]".
_BIB_ENTRY_RE = re.compile(r"^\*{0,2}\[(\d{1,3})\]\*{0,2}\s+(.*)$")
_BIB_LINE_SCAN_RE = re.compile(r"(?m)^\*{0,2}\[(\d{1,3})\]\*{0,2}\s")


def _sanitize_glyphs(text: str) -> str:
    """
    Replace any character Times (WinAnsi/cp1252) can't draw with a best-effort ASCII
    transliteration (e.g. 'ℓ' → 'l', 'α' → 'a'), so the PDF never shows a ■ tofu box.
    French accents / œ / € / ½ are all in cp1252 and pass through untouched.
    """
    out = []
    for ch in text:
        if ch in "\n\t":
            out.append(ch)
            continue
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            out.append(unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode())
    return "".join(out)

_INLINE_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_INLINE_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+?)\*(?!\*)")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_TABLE_ROW_RE = re.compile(r"^\|(.+)\|$")
_TABLE_SEP_RE = re.compile(r"^\|?[\s:|-]+\|?$")
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
_ITALIC_LINE_RE = re.compile(r"^\*([^*].*?)\*$")  # a whole-line *italic* (e.g. the date subtitle)

_PAGE_WIDTH, _PAGE_HEIGHT = LETTER
_MARGIN = 0.85 * inch
_CONTENT_WIDTH = _PAGE_WIDTH - 2 * _MARGIN


def _inline_markup(text: str) -> str:
    """
    Convert Markdown **bold**/*italic*/[text](url) to ReportLab's mini-markup
    (<b>/<i>/<link href="...">), so bibliography/reading-list links stay clickable
    in the PDF, not just in the Markdown/Streamlit rendering.

    Escapes stray angle brackets/ampersands FIRST so nothing in the source text can be
    misread as markup, then inserts fresh tags — order matters here.
    """
    text = _sanitize_glyphs(text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = _INLINE_BOLD_RE.sub(r"<b>\1</b>", text)
    text = _INLINE_ITALIC_RE.sub(r"<i>\1</i>", text)
    text = _INLINE_LINK_RE.sub(r'<link href="\2" color="#6C5CE7"><u>\1</u></link>', text)
    # Make in-text [n] citations clickable → jump to the matching bibliography entry
    # (an internal anchor "ref{n}"), NOT straight to the web. The bibliography line
    # itself carries the outbound "Lien".
    if _ACTIVE_CITATION_NUMS:
        def _cite(m: "re.Match") -> str:
            n = int(m.group(1))
            if n in _ACTIVE_CITATION_NUMS:
                return f'<link href="#ref{n}" color="#6C5CE7">[{n}]</link>'
            return m.group(0)
        text = _CITATION_RE.sub(_cite, text)
    return text


def _build_styles() -> dict[str, ParagraphStyle]:
    """LaTeX-like style sheet: serif font, justified body, numbered headings."""
    return {
        "Title": ParagraphStyle(
            "DSTitle", fontName=_FONT_BOLD, fontSize=20, leading=24,
            spaceAfter=6, alignment=TA_CENTER, textColor=_INK,
        ),
        "Subtitle": ParagraphStyle(
            "DSSubtitle", fontName=_FONT_ITALIC, fontSize=9.5, leading=12,
            alignment=TA_CENTER, spaceAfter=16, textColor=colors.grey,
        ),
        "Heading2": ParagraphStyle(
            "DSHeading2", fontName=_FONT_BOLD, fontSize=14, leading=17,
            spaceBefore=16, spaceAfter=8, textColor=_PRIMARY_DK,
        ),
        "Heading3": ParagraphStyle(
            "DSHeading3", fontName=_FONT_BOLD, fontSize=11.5, leading=14,
            spaceBefore=10, spaceAfter=6, textColor=_PRIMARY,
        ),
        "Body": ParagraphStyle(
            "DSBody", fontName=_FONT, fontSize=10.3, leading=14.5,
            alignment=TA_JUSTIFY, spaceAfter=7,
        ),
        "Bullet": ParagraphStyle(
            "DSBullet", fontName=_FONT, fontSize=10.3, leading=14.5,
            alignment=TA_JUSTIFY, leftIndent=16, spaceAfter=4,
        ),
        "Caption": ParagraphStyle(
            "DSCaption", fontName=_FONT_ITALIC, fontSize=8.5, leading=11,
            alignment=TA_CENTER, spaceAfter=14, textColor=colors.grey,
        ),
        "TableCell": ParagraphStyle(
            "DSTableCell", fontName=_FONT, fontSize=8.3, leading=10.5,
        ),
        "TableHeader": ParagraphStyle(
            "DSTableHeader", fontName=_FONT_BOLD, fontSize=8.3, leading=10.5,
            textColor=colors.white,
        ),
    }


def _parse_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


def _parse_table(lines: list[str], start_idx: int, styles: dict) -> tuple[Optional[Table], int]:
    """
    Parse a Markdown pipe-table starting at lines[start_idx] (the header row), assuming
    lines[start_idx + 1] is already confirmed to be the '---|---' separator row.

    Returns:
        (Table flowable, index of the first line after the table) — or (None, start_idx)
        if the header row turns out to have no columns.
    """
    header = _parse_table_row(lines[start_idx])
    if not header:
        return None, start_idx

    rows = [header]
    idx = start_idx + 2
    while idx < len(lines) and _TABLE_ROW_RE.match(lines[idx].strip()):
        rows.append(_parse_table_row(lines[idx]))
        idx += 1

    num_cols = len(header)
    col_width = _CONTENT_WIDTH / max(1, num_cols)

    table_data = []
    for r_idx, row in enumerate(rows):
        style = styles["TableHeader"] if r_idx == 0 else styles["TableCell"]
        cells = row + [""] * (num_cols - len(row))  # tolerate ragged rows
        table_data.append([Paragraph(_inline_markup(cell), style) for cell in cells[:num_cols]])

    table = Table(table_data, colWidths=[col_width] * num_cols, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _PRIMARY),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f5")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table, idx


def _build_image_flowables(alt: str, path: str, styles: dict) -> list:
    """Embed an image with a caption, scaled to fit the content width."""
    image_path = Path(path)
    if not image_path.exists():
        return [Paragraph(f"<i>[Image introuvable : {alt or path}]</i>", styles["Caption"])]

    try:
        reader = ImageReader(str(image_path))
        iw, ih = reader.getSize()
        ratio = min(1.0, _CONTENT_WIDTH / iw) if iw else 1.0
        flowables: list = [Image(str(image_path), width=iw * ratio, height=ih * ratio)]
    except Exception as e:
        logger.warning(f"Failed to embed image {path}: {e}")
        return [Paragraph(f"<i>[Image illisible : {alt or path}]</i>", styles["Caption"])]

    if alt:
        flowables.append(Paragraph(_inline_markup(alt), styles["Caption"]))
    return flowables


def _draw_page_furniture(canvas, doc) -> None:
    """Draw the branded running header (wordmark + rule) and footer (page number)."""
    canvas.saveState()
    w, h = LETTER

    # Header: indigo rule + "DeepScholar" wordmark left, report label right.
    top_y = h - _MARGIN * 0.55
    canvas.setStrokeColor(_PRIMARY)
    canvas.setLineWidth(2)
    canvas.line(_MARGIN, top_y, w - _MARGIN, top_y)
    canvas.setFillColor(_PRIMARY)
    canvas.setFont(_FONT_BOLD, 8.5)
    canvas.drawString(_MARGIN, top_y + 3, "DeepScholar")
    canvas.setFillColor(colors.grey)
    canvas.setFont(_FONT_ITALIC, 8)
    canvas.drawRightString(w - _MARGIN, top_y + 3, "Rapport de recherche scientifique")

    # Footer: hairline + page number centered + tool credit left.
    bot_y = _MARGIN * 0.62
    canvas.setStrokeColor(_LINE)
    canvas.setLineWidth(0.6)
    canvas.line(_MARGIN, bot_y, w - _MARGIN, bot_y)
    canvas.setFillColor(colors.grey)
    canvas.setFont(_FONT, 8)
    canvas.drawString(_MARGIN, bot_y - 11, "Généré par DeepScholar")
    canvas.drawCentredString(w / 2.0, bot_y - 11, str(doc.page))
    canvas.restoreState()


def markdown_to_pdf(
    markdown_text: str, pdf_path: str, citation_urls: Optional[dict[int, str]] = None
) -> None:
    """
    Convert the DeepScholar Markdown report into a LaTeX-styled PDF: serif font,
    justified paragraphs, numbered `##`/`###` headings, real tables, bold/italic,
    clickable [n] citations, and embedded figures (e.g. the citation graph).
    """
    global _ACTIVE_CITATION_URLS, _ACTIVE_CITATION_NUMS
    _ACTIVE_CITATION_URLS = dict(citation_urls or {})  # copy: never mutate caller's map
    # Valid citation targets = the bibliography entries actually present in the report.
    _ACTIVE_CITATION_NUMS = {int(m.group(1)) for m in _BIB_LINE_SCAN_RE.finditer(markdown_text)}

    # PDF metadata (shown in the viewer's tab/title bar & properties) — otherwise
    # ReportLab leaves the author as the default "anonymous".
    title_match = re.search(r"(?m)^#\s+(.+)$", markdown_text)
    pdf_title = _sanitize_glyphs(title_match.group(1).strip()) if title_match else "Rapport DeepScholar"

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=LETTER,
        topMargin=_MARGIN,
        bottomMargin=_MARGIN,
        leftMargin=_MARGIN,
        rightMargin=_MARGIN,
        title=pdf_title,
        author="DeepScholar",
        creator="DeepScholar",
        subject="Rapport de recherche scientifique",
    )
    styles = _build_styles()
    story: list = []
    h2_counter = 0
    h3_counter = 0

    lines = markdown_text.split("\n")
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()

        if not stripped:
            story.append(Spacer(1, 0.08 * inch))
            i += 1
            continue

        # A whole-line *italic* before the first section is the centered date subtitle.
        if h2_counter == 0:
            italic_line = _ITALIC_LINE_RE.match(stripped)
            if italic_line:
                story.append(Paragraph(_sanitize_glyphs(italic_line.group(1)), styles["Subtitle"]))
                i += 1
                continue

        image_match = _IMAGE_RE.match(stripped)
        if image_match:
            alt, path = image_match.groups()
            story.extend(_build_image_flowables(alt, path, styles))
            i += 1
            continue

        is_table_start = (
            _TABLE_ROW_RE.match(stripped)
            and i + 1 < len(lines)
            and _TABLE_SEP_RE.match(lines[i + 1].strip())
        )
        if is_table_start:
            table, next_i = _parse_table(lines, i, styles)
            if table:
                story.append(table)
                story.append(Spacer(1, 0.15 * inch))
                i = next_i
                continue

        if stripped.startswith("### "):
            h3_counter += 1
            numbered = f"{h2_counter}.{h3_counter} {stripped[4:]}"
            story.append(Paragraph(_inline_markup(numbered), styles["Heading3"]))
            i += 1
            continue

        if stripped.startswith("## "):
            h2_counter += 1
            h3_counter = 0
            numbered = f"{h2_counter}. {stripped[3:]}"
            story.append(Paragraph(_inline_markup(numbered), styles["Heading2"]))
            i += 1
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(_inline_markup(stripped[2:]), styles["Title"]))
            story.append(HRFlowable(width="45%", thickness=2.2, color=_ACCENT,
                                    spaceBefore=2, spaceAfter=16, hAlign="CENTER"))
            i += 1
            continue

        if stripped.startswith("- "):
            story.append(Paragraph(f"&bull;&nbsp;&nbsp;{_inline_markup(stripped[2:])}", styles["Bullet"]))
            i += 1
            continue

        # A bibliography entry ("**[n]** ..."): drop an internal anchor so in-text [n]
        # links land here, and keep the leading [n] literal (never a self-link).
        bib_match = _BIB_ENTRY_RE.match(stripped)
        if bib_match:
            n = bib_match.group(1)
            body = _inline_markup(bib_match.group(2))
            story.append(Paragraph(f'<a name="ref{n}"/><b>[{n}]</b> {body}', styles["Body"]))
            i += 1
            continue

        story.append(Paragraph(_inline_markup(stripped), styles["Body"]))
        i += 1

    try:
        doc.build(story, onFirstPage=_draw_page_furniture, onLaterPages=_draw_page_furniture)
    finally:
        _ACTIVE_CITATION_URLS.clear()


def export_pdf(
    markdown_text: str,
    filename: str = "rapport",
    dest_dir: Path = REPORTS_DIR,
    citation_urls: Optional[dict[int, str]] = None,
) -> dict[str, bool | str | None]:
    """
    Save a Markdown report to disk and export it as a PDF.

    Args:
        markdown_text: Full Markdown report content
        filename: Base filename (without extension)
        dest_dir: Destination directory
        citation_urls: Optional {n: url} to make [n] citations clickable in the PDF

    Returns:
        {success, markdown_path, pdf_path, error}
    """
    if not markdown_text or not markdown_text.strip():
        return {"success": False, "markdown_path": None, "pdf_path": None, "error": "Empty report"}

    try:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        markdown_path = dest_dir / f"{filename}.md"
        pdf_path = dest_dir / f"{filename}.pdf"

        markdown_path.write_text(markdown_text, encoding="utf-8")
        markdown_to_pdf(markdown_text, str(pdf_path), citation_urls=citation_urls)

        logger.info(f"Exported report to {markdown_path} and {pdf_path}")
        return {
            "success": True,
            "markdown_path": str(markdown_path),
            "pdf_path": str(pdf_path),
            "error": None,
        }

    except Exception as e:
        error_msg = f"Failed to export report: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "markdown_path": None, "pdf_path": None, "error": error_msg}
