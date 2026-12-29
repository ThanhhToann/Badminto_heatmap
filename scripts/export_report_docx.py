"""Export docs/BAO_CAO_CUOI_KY_DRAFT.md to formatted Word document (.docx) (TV5).

Embeds images (such as assets/flowchart_pipeline.png and
outputs/tv5_jump_parallax_comparison.png), formats Markdown tables, headings,
lists, blockquotes, and mathematical expressions cleanly within <= 10 pages.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _latex_inline_to_pretty(expr: str) -> str:
    """Convert inline LaTeX math into clean Unicode mathematical text for Word."""
    s = expr.strip()
    # Unwrap common macros
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\hat\{([^}]*)\}", lambda m: m.group(1) + "\u0302", s)
    s = s.replace(r"\mathbb{R}", "ℝ")
    # Common symbols
    replacements = [
        (r"\times", "×"),
        (r"\approx", "≈"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\in", "∈"),
        (r"\Delta", "Δ"),
        (r"\alpha", "α"),
        (r"\sigma", "σ"),
        (r"\delta", "δ"),
        (r"\qquad", "   "),
        (r"\quad", "  "),
        (r"\,", " "),
        (r"\|", "‖"),
        (r"^{3×3}", "³ˣ³"),
        (r"^{3\times 3}", "³ˣ³"),
        (r"^2", "²"),
        (r"^T", "ᵀ"),
        (r"\to", "→"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    # Clean remaining braces around subscripts/superscripts e.g. X_{raw} -> X_raw
    s = re.sub(r"_\{([^}]*)\}", r"_\1", s)
    s = re.sub(r"\^\{([^}]*)\}", r"^\1", s)
    s = s.replace("{", "").replace("}", "")
    return s


def _add_math_unicode_runs(paragraph, pretty_math: str, base_size: float, base_color: Optional[RGBColor]) -> None:
    """Render cleaned Unicode math with real Word subscripts (e.g. X_raw -> X with subscript raw)."""
    parts = re.split(r"(_[A-Za-z0-9,+-]+)", pretty_math)
    for part in parts:
        if not part:
            continue
        if part.startswith("_") and len(part) > 1:
            r = paragraph.add_run(part[1:])
            r.font.subscript = True
        else:
            r = paragraph.add_run(part)
        r.font.name = "Cambria Math"
        r.font.size = Pt(base_size)
        if base_color is not None:
            r.font.color.rgb = base_color


def _render_display_math_png(latex_expr: str, out_dir: Path) -> Optional[Tuple[Path, float]]:
    """Render a display equation ($$...$$) to a crisp 300-DPI PNG using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except Exception:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(latex_expr.encode("utf-8")).hexdigest()[:10]
    out_path = out_dir / f"eq_{digest}.png"

    # Special clean renderer for the 3x3 Homography matrix equation
    if r"\begin{bmatrix}" in latex_expr:
        fig, ax = plt.subplots(figsize=(7.6, 1.45), dpi=300)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 2.2)

        def draw_bracket(x_left, x_right, y0=0.25, y1=1.95, tick=0.14):
            lw = 1.6
            ax.plot([x_left + tick, x_left, x_left, x_left + tick], [y1, y1, y0, y0], color="#0F2C59", lw=lw)
            ax.plot([x_right - tick, x_right, x_right, x_right - tick], [y1, y1, y0, y0], color="#0F2C59", lw=lw)

        kw = dict(fontsize=13, color="#0F2C59", ha="center", va="center")
        ax.text(0.85, 1.10, r"$s$", **kw)
        draw_bracket(1.20, 2.05)
        for y, t in [(1.65, r"$X$"), (1.10, r"$Y$"), (0.55, r"$1$")]:
            ax.text(1.625, y, t, **kw)
        ax.text(2.45, 1.10, r"$=$", **kw)

        draw_bracket(2.85, 6.75)
        mat = [
            [r"$h_{11}$", r"$h_{12}$", r"$h_{13}$"],
            [r"$h_{21}$", r"$h_{22}$", r"$h_{23}$"],
            [r"$h_{31}$", r"$h_{32}$", r"$h_{33}$"],
        ]
        xs = [3.55, 4.80, 6.05]
        ys = [1.65, 1.10, 0.55]
        for r_i, y in enumerate(ys):
            for c_i, x in enumerate(xs):
                ax.text(x, y, mat[r_i][c_i], **kw)

        draw_bracket(7.10, 7.95)
        for y, t in [(1.65, r"$u$"), (1.10, r"$v$"), (0.55, r"$1$")]:
            ax.text(7.525, y, t, **kw)

        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        plt.close(fig)
        return out_path, 4.5

    # Standard matplotlib mathtext expression
    expr = latex_expr.strip()
    expr = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", expr)
    expr = expr.replace(r"\qquad", r"\;\;\;\;")
    expr = expr.replace(r"\quad", r"\;\;")

    fig = plt.figure(figsize=(8.0, 0.9), dpi=300)
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.5, f"${expr}$", fontsize=13.5, color="#0F2C59", ha="center", va="center")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)

    with Image.open(out_path) as im:
        w_px, _ = im.size
    # Scale width proportionally at ~210 px/inch, capped at 5.8 in
    width_in = min(5.8, max(1.8, w_px / 225.0))
    return out_path, width_in


def _set_cell_background(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _set_table_borders(table, color: str = "B0BEC5") -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tbl_pr.append(borders)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_lbl = p.add_run("Báo cáo cuối kỳ — Nhóm 5 | Trang ")
    run_lbl.font.name = "Times New Roman"
    run_lbl.font.size = Pt(9.5)
    run_lbl.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    for field_name, sep in (("PAGE", " / "), ("NUMPAGES", "")):
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), field_name)
        r = OxmlElement("w:r")
        r_pr = OxmlElement("w:rPr")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "19")
        r_pr.append(sz)
        r.append(r_pr)
        fld.append(r)
        p._p.append(fld)
        if sep:
            s_run = p.add_run(sep)
            s_run.font.name = "Times New Roman"
            s_run.font.size = Pt(9.5)
            s_run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def _add_formatted_runs(paragraph, text: str, base_size: float = 10.5, base_color: Optional[RGBColor] = None, force_bold: bool = False) -> None:
    """Parse inline **bold**, *italic*, `code`, $math$, and [label](url) tokens into Word runs."""
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)")
    tokens = pattern.split(text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            pretty = _latex_inline_to_pretty(tok[1:-1])
            _add_math_unicode_runs(paragraph, pretty, base_size=base_size, base_color=base_color)
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            _add_formatted_runs(paragraph, tok[2:-2], base_size=base_size, base_color=base_color, force_bold=True)
            continue
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
            if force_bold:
                r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            if force_bold:
                r.bold = True
            r.font.name = "Consolas"
            r.font.size = Pt(max(base_size - 1.0, 8.5))
            r.font.color.rgb = RGBColor(0x1D, 0x35, 0x57)
        else:
            r = paragraph.add_run(tok)
            if force_bold:
                r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        if base_color is not None and not (tok.startswith("`") and tok.endswith("`")):
            r.font.color.rgb = base_color


def _resolve_image_path(raw_path: str, md_dir: Path) -> Optional[Path]:
    clean = raw_path.strip().strip('"').strip("'")
    candidates = [
        Path(clean),
        md_dir / clean,
        PROJECT_ROOT / clean,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return all(bool(re.fullmatch(r":?-{2,}:?", c)) for c in cells if c != "")


def _parse_table_row(line: str) -> List[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert_markdown_to_docx(
    md_path: Path,
    out_docx_path: Path,
) -> Tuple[Path, List[str]]:
    """Convert Markdown report into a styled academic DOCX file.

    Returns (output_path, list_of_embedded_image_paths).
    """
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    _add_page_number_footer(section)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10.5)
    normal_style.paragraph_format.line_spacing = 1.12
    normal_style.paragraph_format.space_after = Pt(3)

    embedded_images: List[str] = []
    i = 0
    n = len(lines)
    in_code_block = False
    code_buffer: List[str] = []

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Fenced code or math blocks
        if stripped.startswith("```"):
            if not in_code_block:
                in_code_block = True
                code_buffer = []
            else:
                in_code_block = False
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run("\n".join(code_buffer))
                r.font.name = "Consolas"
                r.font.size = Pt(8.8)
                r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
            i += 1
            continue

        if in_code_block:
            code_buffer.append(line)
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            i += 1
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Image: ![caption](path)
        img_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img_match:
            caption, raw_img_path = img_match.group(1), img_match.group(2)
            resolved = _resolve_image_path(raw_img_path, md_path.parent)
            if resolved is not None:
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(4)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.add_run().add_picture(str(resolved), width=Inches(5.8))
                embedded_images.append(str(resolved))

                if caption:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_after = Pt(5)
                    rc = p_cap.add_run(caption)
                    rc.italic = True
                    rc.font.name = "Times New Roman"
                    rc.font.size = Pt(9.5)
                    rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            else:
                p_miss = doc.add_paragraph()
                r_miss = p_miss.add_run(f"[Không tìm thấy hình ảnh: {raw_img_path}]")
                r_miss.italic = True
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(stripped[2:].strip())
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15.5)
            r.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)
            i += 1
            continue

        if stripped.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, stripped[3:].strip(), base_size=12.5, base_color=RGBColor(0x1D, 0x35, 0x57), force_bold=True)
            i += 1
            continue

        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, stripped[4:].strip(), base_size=11.0, base_color=RGBColor(0x2B, 0x4C, 0x7E), force_bold=True)
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and (i + 1 < n) and _is_table_separator(lines[i + 1]):
            headers = _parse_table_row(stripped)
            rows: List[List[str]] = []
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_parse_table_row(lines[i]))
                i += 1

            n_cols = len(headers)
            table = doc.add_table(rows=1 + len(rows), cols=n_cols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_borders(table)

            for c_idx, h_text in enumerate(headers):
                cell = table.rows[0].cells[c_idx]
                _set_cell_background(cell, "1D3557")
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                _add_formatted_runs(p, f"**{h_text}**", base_size=9.5, base_color=RGBColor(0xFF, 0xFF, 0xFF))

            for r_idx, row_vals in enumerate(rows):
                bg = "F1F5F9" if r_idx % 2 == 1 else "FFFFFF"
                for c_idx in range(n_cols):
                    val = row_vals[c_idx] if c_idx < len(row_vals) else ""
                    cell = table.rows[r_idx + 1].cells[c_idx]
                    _set_cell_background(cell, bg)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    _add_formatted_runs(p, val, base_size=9.2)

            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(2)
            continue

        # Blockquote
        if stripped.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, stripped[2:].strip(), base_size=10.0, base_color=RGBColor(0x33, 0x41, 0x55))
            i += 1
            continue

        # Display math block $$...$$ -> render as high-DPI equation image
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            eq_expr = stripped[2:-2].strip()
            rendered = _render_display_math_png(eq_expr, out_docx_path.parent / "_equations")
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(4)
            if rendered is not None:
                eq_img, width_in = rendered
                p.add_run().add_picture(str(eq_img), width=Inches(width_in))
            else:
                _add_math_unicode_runs(p, _latex_inline_to_pretty(eq_expr), base_size=10.5, base_color=RGBColor(0x0F, 0x2C, 0x59))
            i += 1
            continue

        # Bullet list
        bullet_match = re.match(r"^(\s*)[-*]\s+(.+)$", line)
        if bullet_match:
            indent_spaces = len(bullet_match.group(1))
            content = bullet_match.group(2).strip()
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(0.28 + 0.18 * (indent_spaces // 2))
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            _add_formatted_runs(p, content, base_size=10.2)
            i += 1
            continue

        # Numbered list
        num_match = re.match(r"^(\s*)(\d+\.)\s+(.+)$", line)
        if num_match:
            indent_spaces = len(num_match.group(1))
            prefix = num_match.group(2)
            content = num_match.group(3).strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22 + 0.18 * (indent_spaces // 2))
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            _add_formatted_runs(p, f"**{prefix}** {content}", base_size=10.2)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        _add_formatted_runs(p, stripped, base_size=10.5)
        i += 1

    out_docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx_path))
    return out_docx_path, embedded_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Markdown draft report to DOCX (TV5).")
    parser.add_argument(
        "--input",
        default="docs/BAO_CAO_CUOI_KY_DRAFT.md",
        help="Input markdown report path",
    )
    parser.add_argument(
        "--output",
        default="outputs/Bao_cao_cuoi_ky_khung_Nhom5.docx",
        help="Output Word .docx path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path, images = convert_markdown_to_docx(Path(args.input), Path(args.output))
    print(f"Exported DOCX: {out_path}")
    print(f"Embedded {len(images)} image(s): {images}")


if __name__ == "__main__":
    main()
