"""
Render docs/proposal_src/proposal.html to docs/proposal.pdf with
headless Chrome (no LaTeX toolchain needed), then report the page
count.

    python docs/proposal_src/build_pdf.py [--chrome PATH]

The HTML references ../../results/early_benchmark.png, so run
`python -m readmapper bench` first if results/ is empty.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HTML = os.path.join(HERE, "proposal.html")
PDF = os.path.join(os.path.dirname(HERE), "proposal.pdf")
CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome") or "", shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
]


def find_chrome(explicit: str = "") -> str:
    for path in [explicit] + CANDIDATES:
        if path and os.path.exists(path):
            return path
    sys.exit("no Chrome/Chromium/Edge found; pass --chrome PATH")


def page_count(pdf_path: str) -> int:
    with open(pdf_path, "rb") as fh:
        data = fh.read()
    return len(re.findall(rb"/Type\s*/Page(?!s)", data))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--chrome", default="")
    args = ap.parse_args()
    chrome = find_chrome(args.chrome)
    if not os.path.exists(os.path.join(HERE, "..", "..", "results", "early_benchmark.png")):
        sys.exit("results/early_benchmark.png missing: run `python -m readmapper bench` first")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={PDF}",
                    "file://" + HTML], check=True, capture_output=True)
    print(f"{PDF}: {page_count(PDF)} pages")


if __name__ == "__main__":
    main()
