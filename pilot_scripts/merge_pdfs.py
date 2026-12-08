r"""Merge PDFs, or trim one, with optional page ranges (1-based, inclusive).

  python merge_pdfs.py out.pdf paperA.pdf:1-14 paperB.pdf:1-12     # two papers, references cut off
  python merge_pdfs.py trimmed.pdf paper.pdf:1-14                  # one paper without its reference list

Needs: pip install pypdf
Cutting the reference pages saves a lot of ingestion time, because long author lists make the
3B model run on and hit the 7-minute timeout. NOTE: merging is only a quick stand-in for real
multi-document support; the answer will not say which paper a fact came from.
"""
import sys

from pypdf import PdfReader, PdfWriter


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, specs = sys.argv[1], sys.argv[2:]
    writer = PdfWriter()
    for spec in specs:
        path, _, pages = spec.rpartition(":") if ":" in spec[3:] else (spec, "", "")
        reader = PdfReader(path)
        first, last = 1, len(reader.pages)
        if pages:
            a, _, b = pages.partition("-")
            first, last = int(a), int(b or a)
        last = min(last, len(reader.pages))
        for i in range(first - 1, last):
            writer.add_page(reader.pages[i])
        print(f"{path}: pages {first}-{last} of {len(reader.pages)}")
    with open(out, "wb") as f:
        writer.write(f)
    print("Wrote", out)


if __name__ == "__main__":
    main()
