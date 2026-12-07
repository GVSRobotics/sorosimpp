#!/usr/bin/env python3
"""Validate robot and world files against docs/hurdf.xsd and docs/world.xsd.

    pip install lxml
    python tools/check_models.py [file ...]

Without files: every .urdf and .world file of models/, examples/ and tests/. Exits with 1
if a file does not validate.
"""
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    schemas = {
        ".urdf": etree.XMLSchema(etree.parse(str(ROOT / "docs" / "hurdf.xsd"))),
        ".world": etree.XMLSchema(etree.parse(str(ROOT / "docs" / "world.xsd"))),
    }
    files = [Path(f) for f in sys.argv[1:]]
    if not files:
        files = sorted(f for d in ("models", "examples", "tests") for s in schemas for f in (ROOT / d).rglob("*" + s))
    failed = 0
    for file in files:
        try:
            document = etree.parse(str(file))
        except etree.XMLSyntaxError as e:
            print(f"{file}: {e}")
            failed += 1
            continue
        schema = schemas[file.suffix]
        if not schema.validate(document):
            failed += 1
            for error in schema.error_log:
                print(f"{file}:{error.line}: {error.message}")
    print(f"{len(files)} files, {failed} invalid")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
