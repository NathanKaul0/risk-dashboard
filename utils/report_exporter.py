"""
report_exporter.py
Renders an AI-generated markdown report to a downloadable PDF-style HTML string.
Uses Streamlit's download_button — no extra dependencies beyond what's already installed.
"""
from datetime import datetime, timezone
import re


def _md_to_html(md: str) -> str:
    """Very lightweight markdown-to-HTML conversion for report content."""
    lines = md.split("\n")
    html_lines = []
    for line in lines:
        # Headers
        if line.startswith("### "):
            html_lines.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("## "):
            html_lines.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("# "):
            html_lines.append(f"<h1>{line[2:]}</h1>")
        # Bold
        elif line.startswith("**") and line.endswith("**"):
            html_lines.append(f"<p><strong>{line[2:-2]}</strong></p>")
        # Numbered list
        elif re.match(r"^\d+\.", line):
            html_lines.append(f"<li>{line[line.index('.')+1:].strip()}</li>")
        # Bullet
        elif line.startswith("- "):
            html_lines.append(f"<li>{line[2:]}</li>")
        # Blank line
        elif line.strip() == "":
            html_lines.append("<br>")
        else:
            # inline bold
            line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", line)
            html_lines.append(f"<p>{line}</p>")
    return "\n".join(html_lines)


def build_report_html(
    section_title: str,
    report_markdown: str,
    metrics_table: str = "",
) -> str:
    now = datetime.now(timezone.utc).strftime("%d %b %Y  %H:%M UTC")
    body = _md_to_html(report_markdown)
    metrics_block = ""
    if metrics_table:
        metrics_block = f"""
        <div class="metrics-block">
            <div class="section-label">Supporting Metrics</div>
            <pre>{metrics_table}</pre>
        </div>
        """

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Risk Report — {section_title}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
  body {{
    font-family: 'IBM Plex Sans', sans-serif;
    background: #ffffff;
    color: #1a1e24;
    max-width: 800px;
    margin: 0 auto;
    padding: 48px 40px;
    font-size: 13px;
    line-height: 1.7;
  }}
  .header {{
    border-bottom: 2px solid #1a1e24;
    padding-bottom: 16px;
    margin-bottom: 32px;
  }}
  .firm-label {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    color: #8b96a2;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 4px;
  }}
  h1.report-title {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.3rem;
    font-weight: 600;
    margin: 4px 0;
    color: #1a1e24;
  }}
  .meta {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #8b96a2;
    margin-top: 6px;
  }}
  h1, h2 {{
    font-family: 'IBM Plex Mono', monospace;
    color: #1a1e24;
    border-bottom: 1px solid #e0e4e8;
    padding-bottom: 6px;
    margin-top: 28px;
  }}
  h3 {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #4a5260;
    margin-top: 20px;
  }}
  p {{ margin: 8px 0; }}
  li {{ margin: 4px 0; }}
  pre {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    background: #f5f7f9;
    border: 1px solid #e0e4e8;
    border-radius: 3px;
    padding: 14px;
    overflow-x: auto;
    color: #3a4048;
  }}
  .metrics-block {{
    margin-top: 28px;
    border-top: 1px solid #e0e4e8;
    padding-top: 16px;
  }}
  .section-label {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #8b96a2;
    margin-bottom: 8px;
  }}
  .disclaimer {{
    border-top: 1px solid #e0e4e8;
    margin-top: 48px;
    padding-top: 12px;
    font-size: 0.65rem;
    color: #b0b8c4;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.6;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="firm-label">Risk Intelligence Platform — Confidential</div>
    <h1 class="report-title">Risk Report: {section_title}</h1>
    <div class="meta">Generated: {now} &nbsp;|&nbsp; AI-assisted analysis via GPT-4o</div>
  </div>

  {body}

  {metrics_block}

  <div class="disclaimer">
    FOR INFORMATIONAL PURPOSES ONLY. NOT INVESTMENT ADVICE.
    Past performance is not indicative of future results.
    AI-generated commentary is supplementary and should not be relied upon as the
    sole basis for investment decisions.
    Generated: {now}
  </div>
</body>
</html>"""


def render_download_button(
    section_title: str,
    report_markdown: str,
    metrics_table: str = "",
    key: str = "download_report",
):
    """Render a Streamlit download button for the HTML report."""
    import streamlit as st
    html = build_report_html(section_title, report_markdown, metrics_table)
    filename = section_title.lower().replace(" ", "_").replace("/", "_") + "_risk_report.html"
    st.download_button(
        label="Export Report",
        data=html.encode("utf-8"),
        file_name=filename,
        mime="text/html",
        key=key,
    )