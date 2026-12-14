"""Compile report/AI_Assignment_2_Report.md into a submission-ready A4 PDF."""

import base64
import os
import re
import shutil
import subprocess
import tempfile

import markdown

REPORT_MD = os.path.join("report", "AI_Assignment_2_Report.md")
OUTPUT_PDF = "ICT_Y4_Artificial_Intelligence_4_Yousef_Mahmoud_Ibrahim_Hefnawi_20231397_Assignment2.pdf"

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI Assignment 2 Report</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 15mm 14mm 15mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    font-size: 10.5pt;
    line-height: 1.5;
    color: #1f2933;
    max-width: 100%;
    margin: 0;
  }}
  h1 {{
    font-size: 18pt;
    color: #12355b;
    border-bottom: 2.5px solid #147a6c;
    padding-bottom: 6px;
    margin-top: 0;
    margin-bottom: 12px;
  }}
  h2 {{
    font-size: 13.5pt;
    color: #12355b;
    border-left: 4px solid #147a6c;
    padding-left: 8px;
    margin-top: 20px;
    margin-bottom: 8px;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11.2pt;
    color: #1f5a8a;
    margin-top: 14px;
    margin-bottom: 6px;
    break-after: avoid;
  }}
  p, li {{
    margin-top: 4px;
    margin-bottom: 6px;
  }}
  hr {{
    border: none;
    border-top: 1px solid #cbd2d9;
    margin: 14px 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 9.2pt;
    break-inside: avoid;
  }}
  th {{
    background-color: #2b8ca3;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 6px 8px;
    border: 1px solid #227285;
  }}
  td {{
    padding: 5px 8px;
    border: 1px solid #d9e2ec;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background-color: #f4f9fb;
  }}
  blockquote {{
    background-color: #f0f6fa;
    border-left: 4px solid #1f5a8a;
    margin: 10px 0;
    padding: 8px 12px;
    break-inside: avoid;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 9pt;
    background-color: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  img {{
    display: block;
    max-width: 90%;
    height: auto;
    margin: 8px auto 3px auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    break-inside: avoid;
  }}
  p:has(> img) {{
    text-align: center;
    break-inside: avoid;
  }}
  p:has(> em) {{
    text-align: center;
    font-size: 9.2pt;
    color: #486581;
    margin-top: 2px;
    margin-bottom: 12px;
  }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def _embed_images_as_base64(html: str, base_dir: str) -> str:
    """Replace relative image src paths with inline base64 data URIs for offline PDF rendering."""

    def replace_src(match: re.Match) -> str:
        rel_path = match.group(1)
        abs_path = os.path.normpath(os.path.join(base_dir, rel_path))
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Referenced image not found: {abs_path}")
        with open(abs_path, "rb") as img_f:
            encoded = base64.b64encode(img_f.read()).decode("ascii")
        return f'src="data:image/png;base64,{encoded}"'

    return re.sub(r'src="([^"]+\.png)"', replace_src, html)


def _find_browser() -> str:
    for path in BROWSER_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found to render the PDF.")


def build_pdf(md_path: str = REPORT_MD, pdf_path: str = OUTPUT_PDF) -> str:
    """Convert the Markdown report into a styled A4 PDF via headless browser printing."""
    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    body_html = _embed_images_as_base64(body_html, os.path.dirname(os.path.abspath(md_path)))
    full_html = HTML_TEMPLATE.format(body=body_html)

    browser = _find_browser()
    abs_pdf = os.path.abspath(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="a2_pdf_")
    try:
        html_file = os.path.join(tmp_dir, "report.html")
        profile_dir = os.path.join(tmp_dir, "profile")
        with open(html_file, "w", encoding="utf-8") as f:
            f.write(full_html)

        file_uri = "file:///" + html_file.replace("\\", "/")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={abs_pdf}",
            file_uri,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not os.path.exists(abs_pdf):
            raise RuntimeError(
                f"Browser PDF export failed (code {result.returncode}): {result.stderr}"
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return abs_pdf


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated PDF: {out} ({os.path.getsize(out) // 1024} KB)")
