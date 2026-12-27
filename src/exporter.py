"""Write the ranked professors to a formatted Excel workbook (pandas + openpyxl)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .schemas import Professor, ResearchProfile

COLUMNS = [
    # (header, width, wrap)
    ("Rank", 6, False),
    ("Professor", 24, False),
    ("Designation", 20, True),
    ("Department", 22, True),
    ("University", 24, True),
    ("Email", 30, False),
    ("Match Score", 11, False),
    ("Match Level", 11, False),
    ("Matching Research Areas", 34, True),
    ("Professor's Research Interests", 48, True),
    ("Research Info From", 26, True),
    ("Why It Matches", 48, True),
    ("Talking Point For Your Email", 48, True),
    ("Profile URL", 34, False),
    ("Judge Score", 10, False),
    ("Semantic Similarity", 11, False),
    ("Scored By", 14, False),
    ("Found On Page", 34, False),
]
LEVEL_COLORS = {"Strong": "C6EFCE", "Good": "E2F0D9", "Moderate": "FFF2CC", "Weak": "FCE4D6", "None": "F2F2F2"}
HEADER_FILL = PatternFill("solid", fgColor="1F3864")


def _research_cell(p: Professor) -> str:
    interests = "; ".join(p.research_interests)
    summary = p.research_summary if len(p.research_summary) <= 400 else p.research_summary[:400] + " ..."
    if interests and summary:
        return f"{interests}\n\n{summary}"
    return interests or summary


def professors_dataframe(professors: list[Professor]) -> pd.DataFrame:
    rows = []
    for rank, p in enumerate(professors, start=1):
        rows.append({
            "Rank": rank,
            "Professor": p.name,
            "Designation": p.designation,
            "Department": p.department,
            "University": p.institution,
            "Email": p.email,
            "Match Score": p.final_score,
            "Match Level": p.match_level,
            "Matching Research Areas": "; ".join(p.matching_areas),
            "Professor's Research Interests": _research_cell(p),
            "Research Info From": p.research_source,
            "Why It Matches": p.reason,
            "Talking Point For Your Email": p.talking_point,
            "Profile URL": p.profile_url,
            "Judge Score": p.llm_score,
            "Semantic Similarity": p.semantic_similarity,
            "Scored By": p.scored_by,
            "Found On Page": p.source_url,
        })
    return pd.DataFrame(rows, columns=[c[0] for c in COLUMNS])


def _format_table_sheet(ws, n_rows: int) -> None:
    for idx, (header, width, wrap) in enumerate(COLUMNS, start=1):
        letter = get_column_letter(idx)
        ws.column_dimensions[letter].width = width
        cell = ws.cell(row=1, column=idx)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in range(2, n_rows + 2):
            ws.cell(row=row, column=idx).alignment = Alignment(vertical="top", wrap_text=wrap)
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "C2"
    if n_rows:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{n_rows + 1}"

    headers = [c[0] for c in COLUMNS]
    email_col = headers.index("Email") + 1
    url_cols = [headers.index("Profile URL") + 1, headers.index("Found On Page") + 1]
    score_col = headers.index("Match Score") + 1
    level_col = headers.index("Match Level") + 1
    for row in range(2, n_rows + 2):
        email = ws.cell(row=row, column=email_col)
        if email.value:
            email.hyperlink = f"mailto:{email.value}"
            email.style = "Hyperlink"
            email.alignment = Alignment(vertical="top")       # the style resets alignment
        for col in url_cols:
            cell = ws.cell(row=row, column=col)
            if cell.value:
                cell.hyperlink = str(cell.value)
                cell.style = "Hyperlink"
                cell.alignment = Alignment(vertical="top")
        level = ws.cell(row=row, column=level_col)
        if level.value in LEVEL_COLORS:
            level.fill = PatternFill("solid", fgColor=LEVEL_COLORS[level.value])
        ws.cell(row=row, column=score_col).number_format = "0.0"
        ws.cell(row=row, column=score_col).font = Font(bold=True)
    if n_rows:
        letter = get_column_letter(score_col)
        ws.conditional_formatting.add(
            f"{letter}2:{letter}{n_rows + 1}",
            ColorScaleRule(start_type="num", start_value=40, start_color="F8CBAD",
                           mid_type="num", mid_value=70, mid_color="FFEB84",
                           end_type="num", end_value=100, end_color="63BE7B"))


def write_excel(path: Path, kept: list[Professor], excluded: list[Professor], summary: dict,
                profile: ResearchProfile, include_excluded: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary_rows = [(k, v) for k, v in summary.items()]
    summary_rows += [("", ""), ("YOUR RESEARCH PROFILE (used for matching)", "")]
    summary_rows += [
        ("Summary", profile.summary),
        ("Core research areas", "; ".join(profile.core_research_areas)),
        ("Methods and techniques", "; ".join(profile.methods_and_techniques)),
        ("Application domains", "; ".join(profile.application_domains)),
        ("Related fields", "; ".join(profile.related_fields)),
        ("Keywords", ", ".join(profile.keywords)),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=["Item", "Value"])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        professors_dataframe(kept).to_excel(writer, sheet_name="Ranked Professors", index=False)
        summary_df.to_excel(writer, sheet_name="Run Summary", index=False)
        # Professors nobody could judge, because neither the website nor OpenAlex says what they study.
        unknown = [p for p in excluded if not p.has_research_info()]
        if unknown:
            professors_dataframe(unknown).to_excel(writer, sheet_name="Check By Hand", index=False)
            _format_table_sheet(writer.sheets["Check By Hand"], len(unknown))
        if include_excluded:
            professors_dataframe(excluded).to_excel(writer, sheet_name="Filtered Out", index=False)

        _format_table_sheet(writer.sheets["Ranked Professors"], len(kept))
        if include_excluded:
            _format_table_sheet(writer.sheets["Filtered Out"], len(excluded))

        ws = writer.sheets["Run Summary"]
        ws.column_dimensions["A"].width = 42
        ws.column_dimensions["B"].width = 110
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = HEADER_FILL
        for row in ws.iter_rows(min_row=2):
            row[0].font = Font(bold=True)
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
    return path
