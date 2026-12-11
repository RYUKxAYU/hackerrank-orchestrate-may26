"""Corpus loader and heading-aware markdown chunker for data/{claude,hackerrank,visa}."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from models import DocumentChunk

COMPANY_DIR_MAP: Dict[str, str] = {
    "claude": "Claude",
    "hackerrank": "HackerRank",
    "visa": "Visa",
}

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)


def _derive_product_area(company: str, rel_parts: Tuple[str, ...]) -> str:
    """Map corpus relative path segments to concise snake_case product_area labels."""
    if company == "HackerRank":
        top = rel_parts[0].lower() if len(rel_parts) > 1 else "general_help"
        if top == "hackerrank_community":
            return "community"
        return top.replace("-", "_")

    if company == "Claude":
        top = rel_parts[0].lower() if len(rel_parts) > 1 else "general_support"
        if top == "privacy-and-legal":
            return "privacy"
        if top == "claude-api-and-console":
            return "api_and_console"
        if top == "identity-management-sso-jit-scim":
            return "identity_management"
        if top == "claude" and len(rel_parts) > 2:
            sub = rel_parts[1].lower().replace("-", "_")
            if sub == "get_started_with_claude":
                return "get_started"
            return sub
        return top.replace("-", "_")

    if company == "Visa":
        stem = Path(rel_parts[-1]).stem.lower()
        joined = "/".join(p.lower() for p in rel_parts)
        if "travel" in joined:
            return "travel_support"
        if "dispute" in stem:
            return "dispute_resolution"
        if "fraud" in stem:
            return "fraud_protection"
        if "data-security" in stem:
            return "data_security"
        if "rules" in stem or "regulations" in stem:
            return "visa_rules"
        return "general_support"

    return "general_support"


def _parse_frontmatter(raw_text: str) -> Tuple[Dict[str, object], str]:
    """Extract YAML frontmatter and body from a markdown article."""
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text.strip()
    fm_block = match.group(1)
    body = raw_text[match.end() :].strip()
    try:
        metadata = yaml.safe_load(fm_block) or {}
        if not isinstance(metadata, dict):
            metadata = {}
    except yaml.YAMLError:
        metadata = {}
    return metadata, body


def _clean_markdown(text: str) -> str:
    """Normalize whitespace and non-breaking spaces while keeping structure intact."""
    text = text.replace("\u00a0", " ").replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_sections(body: str, default_section: str) -> List[Tuple[str, str]]:
    """Split markdown body by top-level headings (#, ##, ###) preserving section titles."""
    matches = list(HEADING_RE.finditer(body))
    if not matches:
        return [(default_section, body)] if body else []

    sections: List[Tuple[str, str]] = []
    preamble = body[: matches[0].start()].strip()
    if preamble:
        sections.append((default_section, preamble))

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        if content:
            sections.append((heading, content))
    return sections


def _chunk_text(text: str, max_chars: int = 1600, overlap_chars: int = 220) -> List[str]:
    """Split long section text along paragraph boundaries with overlap."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current, current_len = [], 0
            start = 0
            while start < len(para):
                end = min(start + max_chars, len(para))
                chunks.append(para[start:end].strip())
                if end == len(para):
                    break
                start = max(end - overlap_chars, start + 1)
            continue

        added = len(para) + (2 if current else 0)
        if current and current_len + added > max_chars:
            chunks.append("\n\n".join(current))
            # Retain trailing paragraph for context continuity if it fits overlap budget
            tail = current[-1]
            if len(tail) <= overlap_chars:
                current = [tail, para]
                current_len = len(tail) + 2 + len(para)
            else:
                current = [para]
                current_len = len(para)
        else:
            current.append(para)
            current_len += added

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _read_text_longpath(path: Path) -> str:
    """Read UTF-8 text safely even when Windows paths exceed the 260-char MAX_PATH limit."""
    resolved = path.resolve()
    if os.name == "nt":
        raw_path = str(resolved)
        if not raw_path.startswith("\\\\?\\"):
            raw_path = "\\\\?\\" + raw_path
        with open(raw_path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    return resolved.read_text(encoding="utf-8", errors="replace")


def load_corpus(data_dir: Path, max_chars: int = 1600, overlap_chars: int = 220) -> List[DocumentChunk]:
    """Load and chunk all markdown articles across data/{claude,hackerrank,visa}."""
    chunks: List[DocumentChunk] = []
    if not data_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {data_dir}")

    for company_slug, company_name in sorted(COMPANY_DIR_MAP.items()):
        company_dir = data_dir / company_slug
        if not company_dir.exists():
            continue

        md_files = sorted(company_dir.rglob("*.md"))
        for md_path in md_files:
            if md_path.name.lower() == "index.md":
                continue

            raw = _read_text_longpath(md_path)
            meta, body = _parse_frontmatter(raw)
            body = _clean_markdown(body)
            if not body:
                continue

            rel_path = md_path.relative_to(data_dir).as_posix()
            rel_parts = md_path.relative_to(company_dir).parts
            title = str(meta.get("title") or md_path.stem.replace("-", " ")).strip()
            source_url = str(meta.get("source_url") or meta.get("final_url") or "").strip()
            raw_bc = meta.get("breadcrumbs")
            breadcrumbs = [str(b).strip() for b in raw_bc] if isinstance(raw_bc, list) else []
            product_area = _derive_product_area(company_name, rel_parts)
            doc_id = f"{company_slug}:{md_path.relative_to(company_dir).as_posix()}"

            sections = _split_into_sections(body, default_section=title)
            if not sections:
                sections = [(title, body)]

            # Keep short articles as a single chunk for higher fidelity
            if len(body) <= max_chars:
                header = f"Title: {title}\nCategory: {' > '.join(breadcrumbs) if breadcrumbs else product_area}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}#0",
                        doc_id=doc_id,
                        company=company_name,
                        product_area=product_area,
                        title=title,
                        section=title,
                        source_url=source_url,
                        breadcrumbs=breadcrumbs,
                        rel_path=rel_path,
                        text=f"{header}\n\n{body}",
                    )
                )
                continue

            chunk_idx = 0
            for section_name, section_body in sections:
                for piece in _chunk_text(section_body, max_chars=max_chars, overlap_chars=overlap_chars):
                    header = (
                        f"Title: {title}\n"
                        f"Section: {section_name}\n"
                        f"Category: {' > '.join(breadcrumbs) if breadcrumbs else product_area}"
                    )
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_id}#{chunk_idx}",
                            doc_id=doc_id,
                            company=company_name,
                            product_area=product_area,
                            title=title,
                            section=section_name,
                            source_url=source_url,
                            breadcrumbs=breadcrumbs,
                            rel_path=rel_path,
                            text=f"{header}\n\n{piece}",
                        )
                    )
                    chunk_idx += 1

    return chunks
