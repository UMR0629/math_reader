import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "packages" / "parsing-core"))

from parsing_core.pdf_ingest import main


if __name__ == "__main__":
    raise SystemExit(main())
