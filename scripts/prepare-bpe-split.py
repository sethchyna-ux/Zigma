#!/usr/bin/env python3
"""Create disjoint, content-hashed paragraph splits before tokenizer training."""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(source: Path, destination: Path):
    raw_bytes = source.read_bytes()
    text = raw_bytes.decode("utf-8")
    # Treat line endings as formatting, not as corpus content. The source
    # corpus currently contains both LF and CRLF paragraph separators.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized_bytes = text.encode("utf-8")
    # Identical paragraphs always belong to the same split, avoiding duplicate
    # leakage. This is paragraph-held-out, not document-held-out evaluation.
    groups = {"train": [], "validation": []}
    seen = set()
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        digest = hashlib.sha256(paragraph.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        split = "validation" if int(digest[:8], 16) % 100 < 5 else "train"
        groups[split].append(paragraph)
    if not all(groups.values()):
        raise ValueError("Corpus needs enough distinct paragraphs for both splits")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        source_relative = source.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        source_relative = source.name
    manifest = {"source": str(source.resolve()), "source_relative": source_relative,
                "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "source_normalized_sha256": hashlib.sha256(normalized_bytes).hexdigest(),
                "normalization": "CRLF and CR converted to LF before splitting; outputs use LF",
                "method": "SHA256 paragraph split, 5% held out; exact deduplication",
                "splits": {}}
    for name, paragraphs in groups.items():
        data = ("\n\n".join(paragraphs) + "\n").encode()
        (destination / f"{name}.txt").write_bytes(data)
        manifest["splits"][name] = {"bytes": len(data), "paragraphs": len(paragraphs),
                                    "sha256": hashlib.sha256(data).hexdigest()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
