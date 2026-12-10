"""Stage the container build context and the static assets for `wrangler deploy`.

build/  -> Docker context: src/mekong (code), tokenizer json, model/checkpoint.pt
public/ -> Workers static assets: index.html, static/*, _headers

Usage (from this folder):  python stage_build.py [--checkpoint ../../runs/sft/long-v1/checkpoint.pt]
"""

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STATIC = REPO / "src/mekong/serve/static"
CSP = "; ".join(
    [
        "default-src 'self'",
        "style-src 'self' https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src 'self' data:",
        "frame-ancestors 'none'",
    ]
)
HEADERS = f"""/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer
  Content-Security-Policy: {CSP}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=REPO / "runs/sft/long-v1/checkpoint.pt")
    args = ap.parse_args()

    build, public = HERE / "build", HERE / "public"
    for d in (build, public):
        shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(
        REPO / "src/mekong",
        build / "src/mekong",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (build / "tokenizer").mkdir(parents=True)
    shutil.copy2(REPO / "tokenizer/mekong-bpe-8k.json", build / "tokenizer")
    (build / "model").mkdir()
    shutil.copy2(args.checkpoint, build / "model/checkpoint.pt")

    (public / "static").mkdir(parents=True)
    shutil.copy2(STATIC / "index.html", public / "index.html")
    for name in ("app.css", "app.js", "mascot.js"):
        shutil.copy2(STATIC / name, public / "static" / name)
    (public / "_headers").write_text(HEADERS, encoding="utf-8")
    print(f"staged model {args.checkpoint} -> {build}, assets -> {public}")


if __name__ == "__main__":
    main()
