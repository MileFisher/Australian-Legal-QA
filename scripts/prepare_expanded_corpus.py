"""Download a bounded legal-source snapshot, then build a local expanded index CSV.

Network access occurs only with --download. Subsequent builds use saved source files.
"""

import argparse
import io
import json
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT, EXPANDED_DIR
from corpus import build_expanded, file_hash

DATASET = "isaacus/open-australian-legal-corpus"
REVISION = "ef45e3fec41a960919a31149eee6dab9aa39f725"
FEDERAL_API = "https://api.prod.legislation.gov.au/v1/"
SOURCES = ROOT / "data" / "expanded_sources"
FEDERAL_TERMS = "https://www.legislation.gov.au/terms-of-use"
FEDERAL_REUSE = "https://www.legislation.gov.au/help-and-resources/using-the-legislation-register/data-share-and-reuse"
MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024
_last_federal_request = 0.0
EXTRACTION = "DOCX body paragraphs and table cells; tabs and breaks preserved; TOC-styled paragraphs and page headers/footers excluded."


def fetch(url):
    global _last_federal_request
    for attempt in range(3):
        try:
            if urllib.parse.urlparse(url).netloc.endswith("legislation.gov.au"):
                # The Register's robots.txt asks automated clients for a 10-second delay.
                time.sleep(max(0, 10 - (time.monotonic() - _last_federal_request)))
                _last_federal_request = time.monotonic()
            request = urllib.request.Request(url, headers={"User-Agent": "Australian-Legal-QA academic corpus preparation"})
            with urllib.request.urlopen(request, timeout=45) as response:
                raw = response.read(MAX_DOWNLOAD_BYTES + 1)
                if len(raw) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Source response exceeds the 32 MiB download limit.")
                return raw, dict(response.headers.items())
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2)


def api(endpoint, **params):
    raw, _ = fetch(FEDERAL_API + endpoint + "?" + urllib.parse.urlencode(params))
    return json.loads(raw)["value"]


def docx_text(raw):
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.getinfo("word/document.xml").file_size > 64 * 1024 * 1024:
            raise ValueError("DOCX body exceeds the 64 MiB uncompressed limit.")
        root = ET.fromstring(archive.read("word/document.xml"))
    # Preserve paragraph and table-cell boundaries; omit repeating page furniture.
    paragraphs = []
    for paragraph in root.findall(".//w:body//w:p", namespace):
        style = paragraph.find("w:pPr/w:pStyle", namespace)
        if style is not None and style.get("{" + namespace["w"] + "}val", "").casefold().startswith("toc"):
            # Contents entries repeat headings with page numbers, not provisions.
            continue
        parts = []
        for node in paragraph.iter():
            tag = node.tag.rsplit("}", 1)[-1]
            if tag == "t":
                parts.append(node.text or "")
            elif tag == "tab":
                parts.append("\t")
            elif tag in ("br", "cr"):
                parts.append("\n")
        paragraphs.append("".join(parts))
    return "\n".join(p for p in paragraphs if p.strip())


def download_sources(destination=SOURCES):
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f"Source snapshot already exists: {destination}. Omit --download to rebuild offline.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sources-", dir=destination.parent) as temp:
        staging = Path(temp) / "snapshot"
        staging.mkdir()
        documents, receipts = [], []
        groups = [("new_south_wales", "primary_legislation", 25),
                  ("new_south_wales", "decision", 10), ("commonwealth", "decision", 10)]
        for jurisdiction, kind, count in groups:
            params = dict(dataset=DATASET, config="corpus", split="corpus", length=count,
                          where=f'"jurisdiction"=\'{jurisdiction}\' AND "type"=\'{kind}\'')
            url = "https://datasets-server.huggingface.co/filter?" + urllib.parse.urlencode(params)
            raw, headers = fetch(url)
            revision = next((v for k, v in headers.items() if k.lower() == "x-revision"), None)
            if revision != REVISION:
                raise ValueError(f"Dataset viewer revision {revision} differs from pinned revision {REVISION}.")
            data = json.loads(raw)
            if len(data["rows"]) != count or any(row["truncated_cells"] for row in data["rows"]):
                raise ValueError("Dataset response contains missing or truncated documents.")
            name = f"{jurisdiction}_{kind}.json"
            (staging / name).write_bytes(raw)
            receipts.append({"url": url, "file": name, "revision": revision, "partial_export": data.get("partial", False)})
            for item in data["rows"]:
                row = item["row"]
                documents.append(dict(document_id=row["version_id"], citation=row["citation"],
                    jurisdiction=row["jurisdiction"], document_type=row["type"], url=row["url"],
                    source_version=row["version_id"], document_date=row.get("date") or "Not recorded",
                    source_name=f"Open Australian Legal Corpus ({row['source']})", text=row["text"]))
            print(f"Downloaded {count} {jurisdiction} {kind} documents", flush=True)
        for title_id in ("C2009A00028", "C2004A03712"):
            versions = api("Versions", **{"$filter": f"titleId eq '{title_id}' and isCurrent eq true"})
            if len(versions) != 1:
                raise ValueError(f"Expected one current version for {title_id}.")
            version = versions[0]
            register_id = version["registerId"]
            entries = api("documents", **{"$filter": f"registerId eq '{register_id}' and format eq 'Word' and type eq 'Primary'"})
            if not entries or any(row["extension"] != ".docx" for row in entries):
                raise ValueError(f"Missing DOCX volumes for {register_id}.")
            texts = []
            for row in sorted(entries, key=lambda row: row["volumeNumber"]):
                url = FEDERAL_API + (f"documents/find(registerId='{register_id}',type='Primary',format='Word',"
                       f"uniqueTypeNumber={row['uniqueTypeNumber']},volumeNumber={row['volumeNumber']},"
                       f"rectificationVersionNumber={row['rectificationVersionNumber']})")
                raw, _ = fetch(url)
                name = f"{register_id}_volume{row['volumeNumber']}.docx"
                (staging / name).write_bytes(raw)
                texts.append(docx_text(raw))
                receipts.append({"url": url, "file": name, "version": version})
            documents.append(dict(document_id=f"federal_register:{register_id}", citation=version["name"] + " (Cth)",
                jurisdiction="commonwealth", document_type="primary_legislation", url=f"https://www.legislation.gov.au/{register_id}/text",
                source_version=register_id, document_date=version["start"], source_name="Federal Register of Legislation",
                text="\n\n".join(texts)))
            print(f"Downloaded all {len(texts)} volumes of {version['name']} ({register_id})", flush=True)
        license_url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/LICENCE.md"
        license_raw, _ = fetch(license_url)
        (staging / "SOURCE_LICENCE.md").write_bytes(license_raw)
        terms_raw, _ = fetch(FEDERAL_TERMS)
        (staging / "FEDERAL_REUSE_TERMS.html").write_bytes(terms_raw)
        (staging / "documents.jsonl").write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in documents), encoding="utf-8")
        downloaded_at = datetime.now(timezone.utc)
        manifest = dict(downloaded_at=downloaded_at.isoformat(), dataset=DATASET,
                        dataset_revision=REVISION, selection="First 25 NSW Acts and 10 decisions per jurisdiction in the partial viewer export; complete Fair Work and Privacy Act compilations",
                        receipts=receipts, licence_url=license_url,
                        federal_terms_url=FEDERAL_TERMS, federal_reuse_terms_url=FEDERAL_REUSE,
                        federal_text_extraction=EXTRACTION,
                        federal_attribution=f"Based on content from the Federal Register of Legislation at {downloaded_at.strftime('%d %B %Y')}. For the latest information on Australian Government legislation please go to https://www.legislation.gov.au.",
                        files={p.name: file_hash(p) for p in staging.iterdir()})
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--output", type=Path, default=EXPANDED_DIR)
    args = parser.parse_args()
    try:
        if args.download:
            download_sources(args.sources)
        result = build_expanded(args.sources, args.output)
        print(f"Built {result['passages']:,} passages / {result['documents']:,} documents at {args.output}")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Corpus preparation failed: {error}") from error
