"""
Download public W3C accessibility documents into data/raw/.

Sources (all W3C, permissive licence with attribution):
  - WCAG 2.2: https://www.w3.org/TR/WCAG22/
  - Understanding WCAG 2.2 (index page + per-criterion pages)
  - WAI-ARIA Authoring Practices Guide 1.2: https://www.w3.org/WAI/ARIA/apg/

W3C Document Licence: https://www.w3.org/copyright/document-license-2023/
Permission granted for reproduction with attribution.

Usage:
    python ingestion/download_corpus.py [--output data/raw] [--max-pages 1000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

REPO_ROOT = Path(__file__).parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "data" / "raw"

SEED_URLS = [
    # WCAG 2.2 (single-page spec)
    "https://www.w3.org/TR/WCAG22/",
    # Understanding WCAG 2.2 (overview + per-criterion)
    "https://www.w3.org/WAI/WCAG22/Understanding/",
    # WAI-ARIA Authoring Practices Guide
    "https://www.w3.org/WAI/ARIA/apg/",
]

# Domains/paths allowed to crawl (stay within W3C accessibility docs)
ALLOWED_PREFIXES = [
    "https://www.w3.org/TR/WCAG22",
    "https://www.w3.org/WAI/WCAG22/Understanding",
    "https://www.w3.org/WAI/ARIA/apg",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; carag-corpus-downloader/1.0; +https://github.com/edenmironi/conversation-aware-rag-eval)"
}

DELAY_SECONDS = 0.5  # polite crawl delay


def url_allowed(url: str) -> bool:
    return any(url.startswith(p) for p in ALLOWED_PREFIXES)


def fetch_page(url: str, session: requests.Session) -> dict | None:
    try:
        resp = session.get(url, timeout=15, headers=HEADERS)
        resp.raise_for_status()
        if "text/html" not in resp.headers.get("content-type", ""):
            return None
        return {"url": url, "html": resp.text, "status": resp.status_code}
    except Exception as e:
        print(f"  [warn] Failed {url}: {e}")
        return None


def extract_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    links = []
    for tag in soup.find_all("a", href=True):
        href = tag["href"]
        full = urljoin(base_url, href).split("#")[0]  # strip fragments
        if full.startswith("https://") and url_allowed(full):
            links.append(full)
    return list(set(links))


def extract_title(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    title = soup.find("title")
    return title.get_text(strip=True) if title else ""


def crawl(seed_urls: list[str], max_pages: int, output_dir: Path) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    visited: set[str] = set()
    queue = list(seed_urls)
    pages = []
    session = requests.Session()

    pbar = tqdm(total=max_pages, desc="Downloading corpus")
    while queue and len(pages) < max_pages:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        result = fetch_page(url, session)
        time.sleep(DELAY_SECONDS)
        if result is None:
            continue

        title = extract_title(result["html"])
        page = {
            "url": url,
            "title": title,
            "raw_html": result["html"],
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        pages.append(page)

        # Save each page as a JSON file
        file_id = hashlib.sha256(url.encode()).hexdigest()[:12]
        out_path = output_dir / f"{file_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(page, f, ensure_ascii=False)

        # Discover more links
        new_links = extract_links(result["html"], url)
        for link in new_links:
            if link not in visited:
                queue.append(link)

        pbar.update(1)
        pbar.set_postfix({"queue": len(queue), "title": title[:40]})

    pbar.close()

    # Write an index manifest
    manifest_path = output_dir / "_manifest.json"
    manifest = [
        {
            "url": p["url"],
            "title": p["title"],
            "file": f"{hashlib.sha256(p['url'].encode()).hexdigest()[:12]}.json",
        }
        for p in pages
    ]
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[corpus] Downloaded {len(pages)} pages to {output_dir}")
    print(f"[corpus] Manifest: {manifest_path}")
    return pages


def main():
    parser = argparse.ArgumentParser(description="Download W3C accessibility corpus")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pages", type=int, default=800)
    args = parser.parse_args()

    crawl(SEED_URLS, args.max_pages, args.output)


if __name__ == "__main__":
    main()
