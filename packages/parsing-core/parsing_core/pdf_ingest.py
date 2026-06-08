import argparse
import hashlib
import json
import mimetypes
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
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


def _is_heading_block(
    *,
    page_height: float,
    page_median_font_size: float,
    block_top: float,
    block_font_sizes: List[float],
    block_text: str,
) -> bool:
    if not block_font_sizes:
        return False
    if page_median_font_size <= 0:
        return False
    if block_top > page_height * 0.25:
        return False
    text = " ".join(block_text.split())
    if not text:
        return False
    if len(text) > 160:
        return False
    block_med = median(block_font_sizes)
    return block_med >= page_median_font_size * 1.35


def ingest_pdf_to_objects(
    pdf_path: str,
    *,
    title: Optional[str] = None,
    chunk_mode: str = "text_blocks",
) -> IngestResult:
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

            if chunk_mode == "page":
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
            elif chunk_mode == "text_blocks":
                page_dict = page.get_text("dict")

                page_font_sizes: List[float] = []
                for b in page_dict.get("blocks", []):
                    if b.get("type") != 0:
                        continue
                    for line in b.get("lines", []):
                        for span in line.get("spans", []):
                            size = span.get("size")
                            if isinstance(size, (int, float)) and size > 0:
                                page_font_sizes.append(float(size))
                page_median = median(page_font_sizes) if page_font_sizes else 0.0

                text_blocks: List[Tuple[Tuple[float, float, float, float], str, List[float]]] = []
                for b in page_dict.get("blocks", []):
                    if b.get("type") != 0:
                        continue
                    bbox_raw = b.get("bbox")
                    if not bbox_raw or len(bbox_raw) != 4:
                        continue
                    bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
                    block_sizes: List[float] = []
                    parts: List[str] = []
                    for line in b.get("lines", []):
                        for span in line.get("spans", []):
                            t = span.get("text") or ""
                            if t:
                                parts.append(t)
                            size = span.get("size")
                            if isinstance(size, (int, float)) and size > 0:
                                block_sizes.append(float(size))
                        parts.append("\n")
                    text = "".join(parts).strip()
                    if not text:
                        continue
                    text_blocks.append((bbox, text, block_sizes))

                text_blocks.sort(key=lambda x: (x[0][1], x[0][0]))
                for bbox, text, block_sizes in text_blocks:
                    block_id = _uuid()
                    btype = "section_heading" if _is_heading_block(
                        page_height=float(page.rect.height),
                        page_median_font_size=page_median,
                        block_top=bbox[1],
                        block_font_sizes=block_sizes,
                        block_text=text,
                    ) else "paragraph"
                    blocks.append(
                        {
                            "schemaVersion": SCHEMA_VERSION,
                            "kind": "Block",
                            "id": block_id,
                            "documentId": document_id,
                            "type": btype,
                            "anchors": [_pdf_anchor(page_index, bbox=bbox)],
                            "content": {"text": text},
                        }
                    )
            else:
                raise ValueError("chunk_mode must be one of: page, text_blocks")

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
    result: IngestResult,
    *,
    output_dir: str,
    write_assets: bool = True,
    render_pages: bool = False,
    render_scale: float = 1.0,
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

        page_render_assets: List[Dict[str, Any]] = []
        if render_pages:
            for page_index in range(pdf.page_count):
                page = pdf.load_page(page_index)
                mat = fitz.Matrix(render_scale, render_scale)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                data = pix.tobytes("png")
                sha = _sha256_bytes(data)

                asset_id = _uuid()
                filename = f"{asset_id}.png"
                path = assets_dir / filename
                path.write_bytes(data)

                page_render_assets.append(
                    {
                        "schemaVersion": SCHEMA_VERSION,
                        "kind": "Asset",
                        "id": asset_id,
                        "documentId": result.document["id"],
                        "type": "page_render",
                        "uri": str(path),
                        "mimeType": "image/png",
                        "sha256": sha,
                        "byteSize": len(data),
                        "width": pix.width,
                        "height": pix.height,
                        "anchor": _pdf_anchor(page_index),
                        "createdAt": _now_iso(),
                    }
                )

        out_path = out_dir / "objects.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for obj in result.iter_objects():
                f.write(json.dumps(obj, ensure_ascii=False))
                f.write("\n")
            for obj in page_render_assets:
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
    parser.add_argument(
        "--chunk-mode",
        default="text_blocks",
        choices=["text_blocks", "page"],
        help="How to chunk PDF text into Blocks",
    )
    parser.add_argument(
        "--render-pages",
        action="store_true",
        help="Render each page to a PNG Asset (useful for vector figures and OCR)",
    )
    parser.add_argument(
        "--render-scale",
        type=float,
        default=1.0,
        help="Page render scale factor when --render-pages is enabled",
    )
    args = parser.parse_args(argv)

    result = ingest_pdf_to_objects(args.pdf, title=args.title, chunk_mode=args.chunk_mode)
    write_ingest_output(
        result,
        output_dir=args.out,
        write_assets=not args.no_assets,
        render_pages=args.render_pages,
        render_scale=args.render_scale,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
