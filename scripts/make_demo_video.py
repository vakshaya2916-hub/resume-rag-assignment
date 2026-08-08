"""Render a silent, natural screen-recording-style assignment demo.

The animation intentionally resembles an ordinary Windows + VS Code workflow:
mouse movement, file clicks, code scrolling, terminal typing, command output,
JSON inspection, a notebook view, and the test run. It does not use slide cards
or narration.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import JsonLexer, MarkdownLexer, PythonLexer
from pygments.token import Token

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1280, 720
FPS = 18
DURATION = 230.0

INTER = "/usr/share/fonts/opentype/inter/InterDisplay-Regular.otf"
INTER_MEDIUM = "/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

F_UI = ImageFont.truetype(INTER, 13)
F_UI_SM = ImageFont.truetype(INTER, 11)
F_UI_MED = ImageFont.truetype(INTER_MEDIUM, 13)
F_TITLE = ImageFont.truetype(INTER_MEDIUM, 14)
F_CODE = ImageFont.truetype(MONO, 13)
F_CODE_SM = ImageFont.truetype(MONO, 12)
F_CODE_BOLD = ImageFont.truetype(MONO_BOLD, 13)
F_NOTE = ImageFont.truetype(INTER, 14)
F_NOTE_MED = ImageFont.truetype(INTER_MEDIUM, 16)
F_NOTE_BIG = ImageFont.truetype(INTER_MEDIUM, 24)

C = {
    "window": "#181818",
    "title": "#202020",
    "menu": "#181818",
    "activity": "#181818",
    "sidebar": "#181818",
    "editor": "#1f1f1f",
    "tab": "#181818",
    "tab_active": "#1f1f1f",
    "border": "#2b2b2b",
    "text": "#cccccc",
    "muted": "#8f8f8f",
    "selection": "#37373d",
    "blue": "#007acc",
    "accent": "#4fc1ff",
    "green": "#89d185",
    "yellow": "#dcdcaa",
    "orange": "#ce9178",
    "purple": "#c586c0",
    "red": "#f48771",
    "terminal": "#181818",
}

EXPLORER_ITEMS = [
    ("▾", "data", 0),
    ("", "resumes  36", 1),
    ("", "job_descriptions  6", 1),
    ("", "evaluation", 1),
    ("▾", "notebooks", 0),
    ("", "resume_rag_experiments.ipynb", 1),
    ("▾", "outputs", 0),
    ("", "example_match_results.json", 1),
    ("", "performance_metrics.json", 1),
    ("▾", "tests", 0),
    ("", "test_job_matcher.py", 1),
    ("", "test_resume_rag.py", 1),
    ("", "README.md", 0),
    ("", "resume_rag.py", 0),
    ("", "job_matcher.py", 0),
    ("", "evaluate.py", 0),
    ("", "fs_tools.py", 0),
    ("", "requirements.txt", 0),
]

FILE_LINES = {
    "README.md": (ROOT / "README.md").read_text(encoding="utf-8").splitlines(),
    "resume_rag.py": (ROOT / "resume_rag.py").read_text(encoding="utf-8").splitlines(),
    "job_matcher.py": (ROOT / "job_matcher.py").read_text(encoding="utf-8").splitlines(),
    "example_match_results.json": (ROOT / "outputs" / "example_match_results.json").read_text(encoding="utf-8").splitlines(),
    "performance_metrics.json": (ROOT / "outputs" / "performance_metrics.json").read_text(encoding="utf-8").splitlines(),
}

TOKEN_COLORS = {
    Token.Keyword: C["purple"],
    Token.Keyword.Namespace: C["purple"],
    Token.Name.Class: "#4ec9b0",
    Token.Name.Function: C["yellow"],
    Token.Name.Decorator: C["yellow"],
    Token.Name.Builtin: "#4ec9b0",
    Token.Literal.String: C["orange"],
    Token.Literal.String.Doc: "#6a9955",
    Token.Literal.Number: "#b5cea8",
    Token.Comment: "#6a9955",
    Token.Operator: C["text"],
    Token.Punctuation: C["text"],
    Token.Name.Tag: C["accent"],
    Token.Generic.Heading: C["accent"],
    Token.Generic.Subheading: C["accent"],
    Token.Generic.Strong: C["yellow"],
}


def token_color(token_type) -> str:
    current = token_type
    while current is not Token:
        if current in TOKEN_COLORS:
            return TOKEN_COLORS[current]
        current = current.parent
    return C["text"]


def ease(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3 - 2 * value)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * ease(t)


def draw_cursor(image: Image.Image, position: tuple[float, float], click: float = 0.0) -> None:
    draw = ImageDraw.Draw(image)
    x, y = position
    if click > 0:
        radius = 6 + 15 * click
        alpha = int(170 * (1 - click))
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(80, 180, 255, alpha), width=3)
        image.alpha_composite(overlay) if image.mode == "RGBA" else image.paste(overlay, (0, 0), overlay)
        draw = ImageDraw.Draw(image)
    points = [(x, y), (x + 3, y + 17), (x + 8, y + 12), (x + 13, y + 22), (x + 17, y + 20), (x + 12, y + 10), (x + 20, y + 9)]
    draw.polygon(points, fill="white", outline="#111111")


def _draw_window_chrome(draw: ImageDraw.ImageDraw, title: str) -> None:
    draw.rectangle((0, 0, WIDTH, HEIGHT), fill=C["window"])
    draw.rectangle((0, 0, WIDTH, 30), fill=C["title"])
    draw.text((14, 7), "▰", font=F_UI_SM, fill="#23a8f2")
    draw.text((40, 7), title, font=F_UI_SM, fill="#d6d6d6")
    draw.text((WIDTH - 132, 5), "—", font=F_UI, fill="#d6d6d6")
    draw.text((WIDTH - 87, 5), "□", font=F_UI, fill="#d6d6d6")
    draw.text((WIDTH - 42, 5), "×", font=F_UI, fill="#d6d6d6")


def _draw_vscode_shell(draw: ImageDraw.ImageDraw, selected: str, terminal_height: int = 0) -> tuple[int, int, int, int]:
    _draw_window_chrome(draw, f"{selected} - resume_rag_assignment - Visual Studio Code")
    draw.rectangle((0, 30, WIDTH, 62), fill=C["menu"])
    draw.text((14, 39), "File   Edit   Selection   View   Go   Run   Terminal   Help", font=F_UI_SM, fill=C["text"])
    draw.rectangle((0, 62, 48, HEIGHT - 22), fill=C["activity"])
    for index, icon in enumerate(("▣", "⌕", "⑂", "▷", "▤")):
        draw.text((14, 78 + index * 49), icon, font=F_TITLE, fill="#858585" if index else "#ffffff")
    draw.rectangle((48, 62, 285, HEIGHT - 22), fill=C["sidebar"])
    draw.line((285, 62, 285, HEIGHT - 22), fill=C["border"])
    draw.text((68, 72), "EXPLORER", font=F_UI_SM, fill="#bbbbbb")
    draw.text((68, 96), "▾  RESUME_RAG_ASSIGNMENT", font=F_UI_MED, fill="#dddddd")

    y = 122
    for marker, label, indent in EXPLORER_ITEMS:
        selected_item = selected == label
        if selected_item:
            draw.rectangle((48, y - 2, 285, y + 20), fill=C["selection"])
        x = 70 + indent * 16
        if marker:
            draw.text((x, y), marker, font=F_UI_SM, fill="#bcbcbc")
            x += 15
        icon_color = "#dcb67a" if ".py" in label else "#73c991" if ".json" in label else "#519aba" if ".md" in label or ".ipynb" in label else "#c9c9c9"
        draw.text((x, y), "●", font=F_UI_SM, fill=icon_color)
        draw.text((x + 14, y), label, font=F_UI_SM, fill="#d0d0d0")
        y += 23

    editor_x = 286
    editor_y = 62
    editor_w = WIDTH - editor_x
    editor_h = HEIGHT - 22 - editor_y - terminal_height
    draw.rectangle((editor_x, editor_y, WIDTH, editor_y + editor_h), fill=C["editor"])
    draw.rectangle((editor_x, editor_y, WIDTH, editor_y + 36), fill=C["tab"])
    draw.rectangle((editor_x, editor_y, editor_x + min(250, max(135, 30 + len(selected) * 8)), editor_y + 36), fill=C["tab_active"])
    draw.line((editor_x, editor_y + 35, WIDTH, editor_y + 35), fill=C["border"])
    draw.text((editor_x + 16, editor_y + 10), selected, font=F_UI_SM, fill="#eeeeee")
    draw.rectangle((0, HEIGHT - 22, WIDTH, HEIGHT), fill=C["blue"])
    draw.text((12, HEIGHT - 18), "⑂ main   ✓ 0   ⚠ 0", font=F_UI_SM, fill="white")
    draw.text((WIDTH - 285, HEIGHT - 18), "Python 3.11.9   UTF-8   CRLF   Spaces: 4", font=F_UI_SM, fill="white")
    return editor_x, editor_y + 36, editor_w, editor_h - 36


def _lexer_for(filename: str):
    if filename.endswith(".py"):
        return PythonLexer()
    if filename.endswith(".json"):
        return JsonLexer()
    return MarkdownLexer()


def _draw_code_line(draw: ImageDraw.ImageDraw, filename: str, line: str, x: int, y: int, max_x: int) -> None:
    current_x = x
    for token_type, value in lex(line, _lexer_for(filename)):
        value = value.replace("\n", "")
        if not value:
            continue
        color = token_color(token_type)
        draw.text((current_x, y), value, font=F_CODE, fill=color)
        current_x += draw.textlength(value, font=F_CODE)
        if current_x > max_x:
            break


def _render_editor_uncached(
    filename: str,
    start_line: int,
    *,
    terminal_command: str = "",
    terminal_lines: tuple[str, ...] = (),
    terminal_height: int = 0,
    cursor_line: int | None = None,
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), C["window"])
    draw = ImageDraw.Draw(image)
    x, y, w, h = _draw_vscode_shell(draw, filename, terminal_height)
    lines = FILE_LINES.get(filename, [])
    line_height = 19
    visible = max(1, int((h - 10) / line_height))
    gutter_w = 62
    draw.rectangle((x, y, x + gutter_w, y + h), fill="#1f1f1f")
    draw.line((x + gutter_w, y, x + gutter_w, y + h), fill="#242424")
    for index in range(visible):
        source_index = start_line + index
        if source_index >= len(lines):
            break
        yy = y + 7 + index * line_height
        if cursor_line is not None and source_index + 1 == cursor_line:
            draw.rectangle((x + gutter_w, yy - 1, WIDTH, yy + line_height - 1), fill="#2a2d2e")
        draw.text((x + 12, yy), str(source_index + 1).rjust(4), font=F_CODE_SM, fill="#858585")
        _draw_code_line(draw, filename, lines[source_index].replace("\t", "    "), x + gutter_w + 12, yy, WIDTH - 20)

    # scrollbar
    draw.rectangle((WIDTH - 13, y + 2, WIDTH - 8, y + h - 3), fill="#252525")
    if lines:
        thumb_h = max(24, int((visible / max(visible, len(lines))) * (h - 10)))
        thumb_y = y + 5 + int((start_line / max(1, len(lines) - visible)) * max(1, h - 15 - thumb_h))
        draw.rectangle((WIDTH - 13, thumb_y, WIDTH - 8, thumb_y + thumb_h), fill="#626262")

    if terminal_height:
        terminal_top = HEIGHT - 22 - terminal_height
        draw.rectangle((286, terminal_top, WIDTH, HEIGHT - 22), fill=C["terminal"])
        draw.line((286, terminal_top, WIDTH, terminal_top), fill="#3a3a3a")
        draw.text((306, terminal_top + 9), "PROBLEMS  OUTPUT  DEBUG CONSOLE  TERMINAL", font=F_UI_SM, fill="#b9b9b9")
        draw.line((535, terminal_top + 31, 592, terminal_top + 31), fill="#ffffff", width=1)
        prompt = r"C:\Users\AkshayaV\Downloads\resume_rag_assignment>"
        ty = terminal_top + 45
        draw.text((306, ty), prompt, font=F_CODE_SM, fill="#c7c7c7")
        prompt_w = draw.textlength(prompt, font=F_CODE_SM)
        draw.text((306 + prompt_w + 7, ty), terminal_command, font=F_CODE_SM, fill="#f2f2f2")
        ty += 21
        for line in terminal_lines[-11:]:
            color = "#c7c7c7"
            if "passed" in line.lower() or '"success": true' in line.lower() or "indexed" in line.lower():
                color = C["green"]
            elif "warning" in line.lower():
                color = C["yellow"]
            elif "error" in line.lower() or "failed" in line.lower():
                color = C["red"]
            elif line.startswith("{") or line.startswith("}") or line.strip().startswith('"'):
                color = C["accent"]
            draw.text((306, ty), line, font=F_CODE_SM, fill=color)
            ty += 20
    return image



@lru_cache(maxsize=1024)
def _render_editor_cached(
    filename: str,
    start_line: int,
    terminal_command: str,
    terminal_lines: tuple[str, ...],
    terminal_height: int,
    cursor_line: int | None,
) -> Image.Image:
    return _render_editor_uncached(
        filename,
        start_line,
        terminal_command=terminal_command,
        terminal_lines=terminal_lines,
        terminal_height=terminal_height,
        cursor_line=cursor_line,
    )


def render_editor(
    filename: str,
    start_line: int,
    *,
    terminal_command: str = "",
    terminal_lines: tuple[str, ...] = (),
    terminal_height: int = 0,
    cursor_line: int | None = None,
) -> Image.Image:
    # Frames differ mostly by cursor position. Reusing the expensive editor base
    # makes the four-minute render several times faster. The copy prevents cursor
    # drawing from mutating the cached image.
    return _render_editor_cached(
        filename,
        start_line,
        terminal_command,
        terminal_lines,
        terminal_height,
        cursor_line,
    ).copy()

def render_notebook() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f5f5f5")
    draw = ImageDraw.Draw(image)
    _draw_window_chrome(draw, "resume_rag_experiments.ipynb - JupyterLab")
    draw.rectangle((0, 30, WIDTH, 68), fill="#ffffff")
    draw.text((18, 42), "←   →   ⟳", font=F_UI, fill="#444444")
    draw.rounded_rectangle((110, 38, 1040, 62), radius=10, fill="#eeeeee")
    draw.text((128, 43), "localhost:8888/lab/tree/notebooks/resume_rag_experiments.ipynb", font=F_UI_SM, fill="#444444")
    draw.rectangle((0, 68, WIDTH, 103), fill="#fafafa")
    draw.text((20, 78), "JupyterLab", font=F_UI_MED, fill="#e46e2e")
    draw.text((124, 79), "File   Edit   View   Run   Kernel   Tabs   Settings   Help", font=F_UI_SM, fill="#444444")
    draw.rectangle((0, 103, 50, HEIGHT), fill="#f0f0f0")
    draw.text((16, 122), "▣", font=F_TITLE, fill="#666666")
    draw.text((16, 170), "⌕", font=F_TITLE, fill="#666666")
    draw.text((16, 218), "▤", font=F_TITLE, fill="#666666")
    draw.rectangle((50, 103, WIDTH, 137), fill="#eaeaea")
    draw.text((66, 113), "resume_rag_experiments.ipynb", font=F_UI_MED, fill="#333333")
    draw.rectangle((50, 137, WIDTH, HEIGHT), fill="#f8f8f8")

    left = 92
    top = 153
    draw.text((left, top), "Resume RAG and Job Matching Experiments", font=F_NOTE_BIG, fill="#222222")
    draw.text((left, top + 37), "Semantic-only and hybrid retrieval on 36 fictional resumes", font=F_NOTE, fill="#555555")

    # Summary table
    table_x, table_y = left, top + 76
    draw.rounded_rectangle((table_x, table_y, table_x + 430, table_y + 128), radius=4, fill="#ffffff", outline="#d7d7d7")
    rows = [("Metric", "Semantic", "Hybrid"), ("Precision@5", "0.933", "0.900"), ("Recall@10", "0.911", "0.967"), ("MRR", "1.000", "1.000"), ("nDCG@10", "0.935", "0.965")]
    col_x = [table_x + 18, table_x + 225, table_x + 330]
    for r, row in enumerate(rows):
        yy = table_y + 10 + r * 23
        if r == 0:
            draw.rectangle((table_x + 1, table_y + 1, table_x + 429, table_y + 28), fill="#f1f4f8")
        for cx, value in zip(col_x, row):
            draw.text((cx, yy), value, font=F_UI_MED if r == 0 else F_UI, fill="#333333")

    # Quality bar chart
    chart_x, chart_y, chart_w, chart_h = 560, top + 70, 620, 210
    draw.rounded_rectangle((chart_x, chart_y, chart_x + chart_w, chart_y + chart_h), radius=4, fill="#ffffff", outline="#d7d7d7")
    draw.text((chart_x + 20, chart_y + 12), "Retrieval quality", font=F_NOTE_MED, fill="#222222")
    base_y = chart_y + chart_h - 32
    draw.line((chart_x + 55, chart_y + 45, chart_x + 55, base_y), fill="#777777")
    draw.line((chart_x + 55, base_y, chart_x + chart_w - 20, base_y), fill="#777777")
    labels = ["P@5", "R@10", "MRR", "nDCG"]
    semantic = [0.933, 0.911, 1.0, 0.935]
    hybrid = [0.900, 0.967, 1.0, 0.965]
    for i, label in enumerate(labels):
        gx = chart_x + 88 + i * 128
        max_h = 125
        sh = semantic[i] * max_h
        hh = hybrid[i] * max_h
        draw.rectangle((gx, base_y - sh, gx + 28, base_y), fill="#4c78a8")
        draw.rectangle((gx + 34, base_y - hh, gx + 62, base_y), fill="#f58518")
        draw.text((gx + 8, base_y + 7), label, font=F_UI_SM, fill="#333333")
    draw.rectangle((chart_x + chart_w - 180, chart_y + 15, chart_x + chart_w - 168, chart_y + 27), fill="#4c78a8")
    draw.text((chart_x + chart_w - 162, chart_y + 13), "Semantic", font=F_UI_SM, fill="#333333")
    draw.rectangle((chart_x + chart_w - 100, chart_y + 15, chart_x + chart_w - 88, chart_y + 27), fill="#f58518")
    draw.text((chart_x + chart_w - 82, chart_y + 13), "Hybrid", font=F_UI_SM, fill="#333333")

    # Notebook code cell and output
    cell_y = top + 298
    draw.rounded_rectangle((left, cell_y, WIDTH - 55, cell_y + 150), radius=3, fill="#ffffff", outline="#c8c8c8")
    draw.rectangle((left, cell_y, left + 5, cell_y + 150), fill="#4c8bf5")
    draw.text((left + 18, cell_y + 13), "In [9]:", font=F_CODE_SM, fill="#3572b0")
    code_lines = [
        'result = JobMatcher(rag).match(job_text, top_k=10, enforce_must_have=False)',
        'pd.DataFrame(result["top_matches"])[["candidate_name", "match_score"]].head()',
    ]
    for i, line in enumerate(code_lines):
        draw.text((left + 90, cell_y + 13 + i * 21), line, font=F_CODE_SM, fill="#222222")
    output_y = cell_y + 70
    draw.text((left + 90, output_y), "candidate_name                 match_score", font=F_CODE_SM, fill="#222222")
    output_rows = [("Grace Lee", "94"), ("Kavya Reddy", "86"), ("Arjun Menon", "82"), ("Samuel Green", "80")]
    for i, (name, score) in enumerate(output_rows, start=1):
        draw.text((left + 90, output_y + i * 19), f"{i-1:<3} {name:<29} {score}", font=F_CODE_SM, fill="#333333")
    return image


def pulse(local_t: float, center: float, width: float = 0.16) -> float:
    distance = abs(local_t - center)
    if distance >= width:
        return 0.0
    return distance / width


SegmentRenderer = Callable[[float], tuple[Image.Image, tuple[float, float], float]]


def code_segment(filename: str, line_a: int, line_b: int | None, cursor_a, cursor_b, click_at: float | None = None, cursor_line: int | None = None) -> SegmentRenderer:
    def render(t: float):
        line = int(round(lerp(line_a, line_b if line_b is not None else line_a, t)))
        image = render_editor(filename, line, cursor_line=cursor_line)
        cursor = (lerp(cursor_a[0], cursor_b[0], t), lerp(cursor_a[1], cursor_b[1], t))
        click = pulse(t, click_at) if click_at is not None else 0.0
        return image, cursor, click
    return render


def terminal_segment(
    filename: str,
    editor_line: int,
    command: str,
    output: Sequence[str],
    *,
    typing_fraction: float = 0.45,
    cursor_start=(790, 410),
    cursor_end=(810, 570),
) -> SegmentRenderer:
    def render(t: float):
        if t < typing_fraction:
            progress = t / typing_fraction
            count = min(len(command), int(len(command) * min(1.0, progress * 1.15)))
            shown_command = command[:count]
            shown_output: tuple[str, ...] = ()
        else:
            shown_command = command
            out_progress = (t - typing_fraction) / max(0.001, 1 - typing_fraction)
            count = int(len(output) * min(1.0, out_progress * 1.25))
            shown_output = tuple(output[:count])
        image = render_editor(
            filename,
            editor_line,
            terminal_command=shown_command,
            terminal_lines=shown_output,
            terminal_height=285,
        )
        cursor = (lerp(cursor_start[0], cursor_end[0], t), lerp(cursor_start[1], cursor_end[1], t))
        return image, cursor, 0.0
    return render


def notebook_segment() -> SegmentRenderer:
    base = render_notebook()
    def render(t: float):
        cursor = (lerp(1115, 910, t), lerp(118, 432, t))
        return base.copy(), cursor, pulse(t, 0.12)
    return render


def build_timeline() -> list[tuple[float, float, SegmentRenderer]]:
    build_output = [
        "{",
        '  "success": true,',
        '  "resumes_discovered": 36,',
        '  "resumes_indexed": 36,',
        '  "chunks_indexed": 252,',
        '  "vector_count": 252,',
        '  "backend": "local",',
        '  "embedder": "offline-hashing-word-bigram",',
        '  "build_time_ms": 420.4',
        "}",
    ]
    match_output = [
        "Indexed 36 resumes into 252 chunks using offline-hashing-word-bigram.",
        "Saved results to outputs\\example_match_results.json",
        "",
        "Opening generated result...",
    ]
    evaluate_output = [
        "{",
        '  "semantic": {"precision_at_5": 0.933, "recall_at_10": 0.911,',
        '               "mrr": 1.0, "ndcg_at_10": 0.935, "mean_latency_ms": 11.64},',
        '  "hybrid":   {"precision_at_5": 0.900, "recall_at_10": 0.967,',
        '               "mrr": 1.0, "ndcg_at_10": 0.965, "mean_latency_ms": 11.74}',
        "}",
        "Saved outputs/performance_metrics.json",
    ]
    pytest_output = [
        "============================= test session starts =============================",
        "collected 16 items",
        "tests/test_dataset_and_metrics.py ....                              [ 25%]",
        "tests/test_fs_tools.py ..                                           [ 37%]",
        "tests/test_job_matcher.py ....                                      [ 62%]",
        "tests/test_resume_rag.py ......                                     [100%]",
        "============================== 16 passed in 1.59s ==============================",
    ]

    timeline: list[tuple[float, float, SegmentRenderer]] = []
    timeline.append((0, 8, code_segment("README.md", 0, 2, (820, 360), (150, 410), click_at=0.72)))
    timeline.append((8, 20, code_segment("README.md", 2, 18, (150, 410), (1020, 590))))
    timeline.append((20, 27, code_segment("resume_rag.py", 355, 355, (1018, 590), (155, 446), click_at=0.72, cursor_line=363)))
    timeline.append((27, 42, code_segment("resume_rag.py", 355, 380, (155, 446), (872, 245), cursor_line=363)))
    timeline.append((42, 52, code_segment("resume_rag.py", 470, 486, (872, 245), (1035, 353), cursor_line=490)))
    timeline.append((52, 62, code_segment("resume_rag.py", 555, 575, (1035, 353), (943, 430), cursor_line=572)))
    timeline.append((62, 68, code_segment("job_matcher.py", 318, 318, (943, 430), (164, 469), click_at=0.7, cursor_line=340)))
    timeline.append((68, 82, code_segment("job_matcher.py", 316, 336, (164, 469), (1008, 356), cursor_line=340)))
    timeline.append((82, 90, terminal_segment("job_matcher.py", 326, "", (), typing_fraction=1.0, cursor_start=(1008, 356), cursor_end=(775, 668))))
    timeline.append((90, 102, terminal_segment("job_matcher.py", 326, "python resume_rag.py --offline build --reset", build_output, typing_fraction=0.53)))
    timeline.append((102, 112, terminal_segment("job_matcher.py", 326, "python resume_rag.py --offline build --reset", build_output, typing_fraction=0.0)))
    timeline.append((112, 126, terminal_segment("job_matcher.py", 326, "python job_matcher.py --offline --job data\\job_descriptions\\senior_machine_learning_engineer.txt --top-k 10 --output outputs\\example_match_results.json", match_output, typing_fraction=0.72)))
    timeline.append((126, 134, terminal_segment("job_matcher.py", 326, "python job_matcher.py --offline --job data\\job_descriptions\\senior_machine_learning_engineer.txt --top-k 10 --output outputs\\example_match_results.json", match_output, typing_fraction=0.0, cursor_start=(810, 570), cursor_end=(167, 307))))
    timeline.append((134, 155, code_segment("example_match_results.json", 0, 35, (167, 307), (1005, 575), click_at=0.08)))
    timeline.append((155, 167, terminal_segment("example_match_results.json", 4, "python evaluate.py --offline", evaluate_output, typing_fraction=0.55, cursor_start=(1005, 575), cursor_end=(810, 566))))
    timeline.append((167, 178, terminal_segment("example_match_results.json", 4, "python evaluate.py --offline", evaluate_output, typing_fraction=0.0)))
    timeline.append((178, 184, code_segment("performance_metrics.json", 0, 0, (810, 566), (182, 215), click_at=0.72)))
    timeline.append((184, 200, notebook_segment()))
    timeline.append((200, 212, terminal_segment("README.md", 70, "python -m pytest", pytest_output, typing_fraction=0.58, cursor_start=(910, 432), cursor_end=(805, 570))))
    timeline.append((212, 222, terminal_segment("README.md", 70, "python -m pytest", pytest_output, typing_fraction=0.0)))
    timeline.append((222, 230, code_segment("README.md", 112, 128, (805, 570), (1000, 610))))
    return timeline


def frame_for_time(seconds: float, timeline) -> Image.Image:
    for start, end, renderer in timeline:
        if start <= seconds < end or (seconds >= DURATION and end == DURATION):
            t = (seconds - start) / max(0.001, end - start)
            image, cursor, click = renderer(t)
            draw_cursor(image, cursor, click)
            return image
    image = render_editor("README.md", 112)
    draw_cursor(image, (1000, 610))
    return image


def make_preview(output: Path) -> None:
    times = [1, 12, 31, 47, 57, 74, 96, 108, 121, 140, 161, 173, 190, 207, 218, 227]
    thumbs = []
    timeline = build_timeline()
    for moment in times:
        image = frame_for_time(moment, timeline)
        image.thumbnail((320, 180))
        thumbs.append((moment, image.copy()))
    sheet = Image.new("RGB", (4 * 330 + 10, 4 * 205 + 10), "#101010")
    draw = ImageDraw.Draw(sheet)
    for index, (moment, image) in enumerate(thumbs):
        x = 10 + (index % 4) * 330
        y = 10 + (index // 4) * 205
        sheet.paste(image, (x, y))
        draw.text((x, y + 183), f"{moment:03d}s", font=F_UI_SM, fill="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def render_video(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert process.stdin is not None
    timeline = build_timeline()
    total_frames = int(DURATION * FPS)
    try:
        for frame_index in range(total_frames):
            seconds = frame_index / FPS
            frame = frame_for_time(seconds, timeline)
            process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            if frame_index % (FPS * 20) == 0:
                print(f"rendered {seconds:5.1f}s / {DURATION:.1f}s", flush=True)
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(stderr[-4000:])
    finally:
        if process.poll() is None:
            process.kill()
    temp.replace(output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "demo" / "resume_rag_natural_screen_recording.mp4")
    args = parser.parse_args(argv)
    if args.preview:
        preview = args.output.with_suffix(".preview.png")
        make_preview(preview)
        print(preview)
    else:
        render_video(args.output)
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
