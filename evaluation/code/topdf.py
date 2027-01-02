"""Render results/report.md to the PDF.

Uses the markdown package instead of pandoc, so the PDF can be rebuilt on a
machine without pandoc installed (which is most of them, including the demo
laptop). Tables, fenced code and headings all render through xhtml2pdf.
"""
import re
import sys

import markdown
from xhtml2pdf import pisa

_source = open("results/report.md", encoding="utf-8").read()
html = markdown.markdown(_source, extensions=["tables", "fenced_code", "sane_lists"])
html = ("<html><head><meta charset='utf-8'></head><body>" + html + "</body></html>")
css = """
@page { size: A4; margin: 1.7cm 1.5cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 9pt; line-height: 1.38; color: #111; }
h1 { font-size: 16pt; margin: 0 0 8pt 0; line-height: 1.2; }
h2 { font-size: 12pt; margin: 14pt 0 5pt 0; border-bottom: 0.6pt solid #999; padding-bottom: 2pt; }
h3 { font-size: 10pt; margin: 11pt 0 4pt 0; }
p { margin: 0 0 6pt 0; }
ul { margin: 0 0 6pt 0; padding-left: 14pt; }
li { margin-bottom: 2.5pt; }
table { border: 0.5pt solid #888; width: 100%; margin: 6pt 0 9pt 0; font-size: 7.6pt; }
th, td { border: 0.5pt solid #888; padding: 2.2pt 3pt; text-align: left; vertical-align: top;
        word-wrap: break-word; overflow-wrap: break-word; }
th { background-color: #eeeeee; font-weight: bold; }
code { font-family: Courier, monospace; font-size: 7.8pt; }
"""
html = re.sub(r'\s(xml:lang|lang)="[^"]*"', "", html)
html = re.sub(r"<nav[^>]*>.*?</nav>", "", html, flags=re.S)
html = re.sub(r"<header[^>]*>.*?</header>", "", html, flags=re.S)
html = html.replace("</head>", "<style>" + css + "</style></head>")
open("report.html", "w").write(html)
with open(sys.argv[1], "wb") as f:
    st = pisa.CreatePDF(html, dest=f)
print("errors:", st.err)
