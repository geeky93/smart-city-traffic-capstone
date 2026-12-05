"""Render the Markdown reports to PDF (pandoc -> self-contained HTML -> wkhtmltopdf).

Usage:  python tools/build_reports.py            # build every report
        python tools/build_reports.py part2      # build only reports whose path contains 'part2'

Requires pandoc (>= 3) and wkhtmltopdf on PATH. The Markdown sources are the editable
originals, and the PDFs are the submission copies.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[1]
CSS = REPO / "tools" / "report.css"
REPORTS = [
    "part1_data_analytics/insights_report.md",
    "part2_python/part2_report.md",
    "part3_machine_learning/responsible_ai_report.md",
    "final_capstone_report.md",
]


def build(md_rel: str) -> Path:
    md = REPO / md_rel
    pdf = md.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "report.html"
        subprocess.run(["pandoc", str(md), "-f", "markdown+pipe_tables+raw_html", "-s", "--embed-resources",
                        "--css", str(CSS), "--resource-path", str(md.parent), "--metadata", f"pagetitle={md.stem}",
                        "-o", str(html)], check=True, cwd=md.parent)
        subprocess.run(["wkhtmltopdf", "--quiet", "--enable-local-file-access", "--page-size", "A4",
                        "--margin-top", "16mm", "--margin-bottom", "16mm", "--margin-left", "16mm",
                        "--margin-right", "16mm", "--footer-font-size", "7", "--footer-font-name", "DejaVu Sans",
                        "--footer-right", "Page [page] of [topage]", "--footer-left",
                        "Smart City Traffic Intelligence | NUS SoC AMLDS Capstone", str(html), str(pdf)], check=True)
    logger.info("Built %s", pdf.relative_to(REPO))
    return pdf


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(module)s | %(message)s")
    selected = [r for r in REPORTS if len(sys.argv) < 2 or sys.argv[1] in r]
    try:
        for r in selected:
            build(r)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error("Report build failed", exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
