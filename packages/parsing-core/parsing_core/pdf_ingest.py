import argparse
import hashlib
import json
import mimetypes
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from uuid import uuid4


SCHEMA_VERSION = "0.1.0"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    return str(uuid4())


def _pdf_anchor(page_index: int, bbox: Optional[Tuple[float, float, float, float]] = None) -> Dict[str, Any]:
    anchor: Dict[str, Any] = {"kind": "pdf", "pageIndex": page_index}
    if bbox is not None:
        anchor["bbox"] = [bbox[0], bbox[1], bbox[2], bbox[3]]
    return anchor


def _asset_mime_type(ext: str) -> str:
    ext = ext.lower().lstrip(".")
    mime = mimetypes.types_map.get(f".{ext}")
    if mime:
        return mime
    if ext == "jpg":
        return "image/jpeg"
    if ext == "jpeg":
        return "image/jpeg"
    if ext == "png":
        return "image/png"
    if ext == "webp":
        return "image/webp"
    if ext == "svg":
        return "image/svg+xml"
    return "application/octet-stream"


def _require_pymupdf() -> Any:
    try:
        import fitz

        return fitz
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "Missing dependency: pymupdf. Install with: pip install pymupdf"
        ) from e


@dataclass(frozen=True)
class IngestResult:
    document: Dict[str, Any]
    assets: List[Dict[str, Any]]
    blocks: List[Dict[str, Any]]

    def iter_objects(self) -> Iterable[Dict[str, Any]]:
        yield self.document
        yield from self.assets
        yield from self.blocks


def ingest_pdf_to_objects(pdf_path: str, *, title: Optional[str] = None) -> IngestResult:
    fitz = _require_pymupdf()
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(str(path))

    document_id = _uuid()
    doc_sha = _sha256_file(path)
    document: Dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "kind": "Document",
        "id": document_id,
        "source": {
            "type": "pdf",
            "uri": str(path),
            "filename": path.name,
            "sha256": doc_sha,
        },
        "title": title,
        "createdAt": _now_iso(),
    }

    blocks: List[Dict[str, Any]] = []
    assets: List[Dict[str, Any]] = []

    pdf = fitz.open(str(path))
    try:
        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)

            text = page.get_text("text") or ""
            if text.strip():
                block_id = _uuid()
                blocks.append(
                    {
                        "schemaVersion": SCHEMA_VERSION,
                        "kind": "Block",
                        "id": block_id,
                        "documentId": document_id,
                        "type": "paragraph",
                        "anchors": [_pdf_anchor(page_index)],
                        "content": {"text": text},
                    }
                )

            for img in page.get_images(full=True):
                xref = img[0]
                extracted = pdf.extract_image(xref)
                image_bytes = extracted.get("image")
                if not image_bytes:
                    continue

                ext = (extracted.get("ext") or "png").lower()
                asset_id = _uuid()
                image_sha = _sha256_bytes(image_bytes)

                rects = page.get_image_rects(xref)
                bbox = None
                if rects:
                    r = rects[0]
                    bbox = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))

                assets.append(
                    {
                        "schemaVersion": SCHEMA_VERSION,
                        "kind": "Asset",
                        "id": asset_id,
                        "documentId": document_id,
                        "type": "image",
                        "uri": "",
                        "mimeType": _asset_mime_type(ext),
                        "sha256": image_sha,
                        "byteSize": len(image_bytes),
                        "anchor": _pdf_anchor(page_index, bbox=bbox),
                        "createdAt": _now_iso(),
                    }
                )

                block_id = _uuid()
                blocks.append(
                    {
                        "schemaVersion": SCHEMA_VERSION,
                        "kind": "Block",
                        "id": block_id,
                        "documentId": document_id,
                        "type": "figure",
                        "anchors": [_pdf_anchor(page_index, bbox=bbox)],
                        "content": {},
                        "assetIds": [asset_id],
                    }
                )
    finally:
        pdf.close()

    return IngestResult(document=document, assets=assets, blocks=blocks)


def write_ingest_output(
    result: IngestResult, *, output_dir: str, write_assets: bool = True
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    fitz = _require_pymupdf()
    pdf_path = Path(result.document["source"]["uri"])
    pdf = fitz.open(str(pdf_path))
    try:
        if write_assets:
            pdf_page_images: Dict[Tuple[int, int], bytes] = {}
            for page_index in range(pdf.page_count):
                page = pdf.load_page(page_index)
                for img in page.get_images(full=True):
                    xref = img[0]
                    extracted = pdf.extract_image(xref)
                    image_bytes = extracted.get("image")
                    if image_bytes:
                        pdf_page_images[(page_index, xref)] = image_bytes

            sha_to_bytes: Dict[str, bytes] = {}
            for b in pdf_page_images.values():
                sha_to_bytes[_sha256_bytes(b)] = b

            for asset in result.assets:
                sha = asset["sha256"]
                mime = asset["mimeType"]
                ext = mimetypes.guess_extension(mime) or ".bin"
                filename = f"{asset['id']}{ext}"
                path = assets_dir / filename
                data = sha_to_bytes.get(sha)
                if data is None:
                    continue
                path.write_bytes(data)
                asset["uri"] = str(path)

        out_path = out_dir / "objects.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for obj in result.iter_objects():
                f.write(json.dumps(obj, ensure_ascii=False))
                f.write("\n")
        return out_path
    finally:
        pdf.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to a PDF file")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--title", default=None, help="Document title override")
    parser.add_argument("--no-assets", action="store_true", help="Do not write image assets")
    args = parser.parse_args(argv)

    result = ingest_pdf_to_objects(args.pdf, title=args.title)
    write_ingest_output(result, output_dir=args.out, write_assets=not args.no_assets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
