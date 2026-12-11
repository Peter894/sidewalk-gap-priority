"""Turn docs/paper.md into docs/paper.docx (two-column, IEEE-style layout) so it can be opened in Word and exported to PDF.

paper.md is the source of truth. Edit the Markdown, then rerun:  python docs/build_paper_docx.py
Needs python-docx (pip install python-docx). Supports the small Markdown subset the paper uses: headings, paragraphs,
bullets, numbered lists, pipe tables, images, **bold**, *italic*, `code` and [text](url) links.
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "paper.md", HERE / "paper.docx"
FONT = "Times New Roman"
COL_W = 3.45  # inches, one column


def set_font(run, size=None, bold=None, italic=None, mono=False):
    run.font.name = "Courier New" if mono else FONT
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), "Courier New" if mono else FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_hyperlink(par, text, url, size):
    part = par.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    rf = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), FONT)
    rpr.append(rf)
    c = OxmlElement("w:color"); c.set(qn("w:val"), "1F4E9C"); rpr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2))); rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    h.append(r); par._p.append(h)


TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(par, text, size=10, bold=False, italic=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            set_font(par.add_run(part[2:-2]), size, True, italic)
        elif part.startswith("`") and part.endswith("`"):
            set_font(par.add_run(part[1:-1]), size - 1, bold, italic, mono=True)
        elif part.startswith("[") and "](" in part:
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part).groups()
            add_hyperlink(par, label, url, size)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            set_font(par.add_run(part[1:-1]), size, bold, True)
        else:
            set_font(par.add_run(part), size, bold, italic)


def fmt(par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=4, left=None, hang=None, keep_next=False):
    pf = par.paragraph_format
    par.alignment = align
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), 1.0
    if left is not None:
        pf.left_indent = Inches(left)
    if hang is not None:
        pf.first_line_indent = Inches(-hang)
    pf.keep_with_next = keep_next


def set_columns(section, n, space_twips=360):
    sp = section._sectPr
    cols = sp.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sp.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(space_twips))


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcpr.append(s)


def cell_margins(table, top=20, bottom=20, left=50, right=50):
    tblpr = table._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblpr.append(m)


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    n = len(header)
    t = doc.add_table(rows=1 + len(body), cols=n)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    cell_margins(t)
    # first column wider when it holds labels; spread the rest evenly
    first = 0.34 if n >= 4 else 0.40
    widths = [COL_W * first] + [COL_W * (1 - first) / (n - 1)] * (n - 1)
    size = 7 if n >= 4 else 7.5
    for i, row in enumerate([header] + body):
        for j, txt in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j])
            p = c.paragraphs[0]; fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=0)
            add_inline(p, txt, size, bold=(i == 0))
            if i == 0:
                shade(c, "E7ECEF")
    sp = doc.add_paragraph(); fmt(sp, after=2); set_font(sp.add_run(""), 3)


def parse_table(lines):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def build():
    md = SRC.read_text().splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.75))
    st = doc.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(10)

    i, body_started, in_refs = 0, False, False
    while i < len(md):
        ln = md[i]
        if not ln.strip():
            i += 1; continue
        if ln.startswith("# "):
            p = doc.add_paragraph(); fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=6)
            set_font(p.add_run(ln[2:].strip()), 16, True)
            i += 1
            # author block: lines until the first "## "
            while i < len(md) and not md[i].startswith("## "):
                if md[i].strip():
                    p = doc.add_paragraph(); fmt(p, WD_ALIGN_PARAGRAPH.CENTER, after=1)
                    add_inline(p, md[i].strip(), 10)
                i += 1
            new = doc.add_section(WD_SECTION.CONTINUOUS)
            for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
                setattr(new, side, Inches(0.75))
            set_columns(new, 2)
            continue
        if ln.startswith("## "):
            title = ln[3:].strip(); in_refs = title == "References"
            p = doc.add_paragraph(); fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3, keep_next=True)
            set_font(p.add_run(title.upper() if title in ("Abstract", "References") else title), 10.5, True)
            i += 1; continue
        if ln.startswith("### "):
            p = doc.add_paragraph(); fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=3, after=2, keep_next=True)
            set_font(p.add_run(ln[4:].strip()), 10, True, True)
            i += 1; continue
        if ln.startswith("!["):
            alt, path = re.match(r"!\[(.*)\]\((.*)\)", ln).groups()
            p = doc.add_paragraph(); fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=2, after=1, keep_next=True)
            p.add_run().add_picture(str((HERE.parent / path)), width=Inches(COL_W))
            cap = doc.add_paragraph(); fmt(cap, WD_ALIGN_PARAGRAPH.JUSTIFY, after=6)
            m = re.match(r"(Figure \d+\.)\s*(.*)", alt)
            if m:
                set_font(cap.add_run(m.group(1) + " "), 8, True); add_inline(cap, m.group(2), 8)
            else:
                add_inline(cap, alt, 8)
            i += 1; continue
        if ln.startswith("|"):
            blk = []
            while i < len(md) and md[i].startswith("|"):
                blk.append(md[i]); i += 1
            add_table(doc, parse_table(blk)); continue
        if re.match(r"^\s*[-•] ", ln) or re.match(r"^\d+\. ", ln):
            numbered = bool(re.match(r"^\d+\. ", ln)); k = 0
            while i < len(md) and (re.match(r"^\s*[-•] ", md[i]) or re.match(r"^\d+\. ", md[i])):
                k += 1
                text = re.sub(r"^\s*(?:[-•]|\d+\.) ", "", md[i])
                p = doc.add_paragraph(); fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=2, left=0.2, hang=0.17)
                set_font(p.add_run((f"{k}." if numbered else "•") + "\t"), 10)
                p.paragraph_format.tab_stops.add_tab_stop(Inches(0.2))
                add_inline(p, text, 10)
                i += 1
            continue
        # paragraph: join consecutive plain lines (references stay one per line)
        buf = [ln.strip()]; i += 1
        if not in_refs:
            while i < len(md) and md[i].strip() and not re.match(r"^(#|\||!\[|\s*[-•] |\d+\. )", md[i]):
                buf.append(md[i].strip()); i += 1
        text = " ".join(buf)
        p = doc.add_paragraph()
        if in_refs:
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=2, left=0.3, hang=0.3); add_inline(p, text, 8)
        elif text.startswith("**Table "):
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2, keep_next=True); add_inline(p, text, 8)
        elif text.startswith("**Keywords"):
            fmt(p, after=4); add_inline(p, text, 9, italic=False)
        else:
            fmt(p); add_inline(p, text, 10)
    doc.core_properties.author = "Eric Peterson"; doc.core_properties.last_modified_by = "Eric Peterson"
    doc.core_properties.title = "Does Fusing Public Spatial Data Beat Crash History for Ranking Sidewalk Gaps?"
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
