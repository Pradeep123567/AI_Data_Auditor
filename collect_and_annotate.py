"""
Phase 1: Automated Dataset Collection (Playwright) & Zero-Shot Annotation (Grounding DINO + SAM).

Collects at least 150 unique, high-resolution, valid Circuit Board (PCB) images from
publicly accessible Wikimedia Commons sources, validates each image against quality and
deduplication criteria, runs zero-shot foundation-model detection (and optional SAM
segmentation), saves visualizations, and exports strict COCO JSON annotations.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, unquote, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps
from playwright.sync_api import BrowserContext, Page, sync_playwright

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
ANNOTATED_IMAGES_DIR = DATA_DIR / "annotated_images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
COCO_JSON_PATH = ANNOTATIONS_DIR / "instances.json"
METADATA_MANIFEST_PATH = RAW_IMAGES_DIR / "metadata.json"
ANNOTATION_OVERRIDES_PATH = ANNOTATIONS_DIR / "manual_overrides.json"

MIN_REQUIRED_IMAGES = 150
DEFAULT_TARGET_IMAGES = 155
MIN_IMAGE_WIDTH = 600
MIN_IMAGE_HEIGHT = 450
MIN_FILE_BYTES = 15_000
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB safety cap
MAX_ASPECT_RATIO = 3.5
DHASH_HAMMING_THRESHOLD = 5

USER_AGENT = (
    "AIDataAuditor/1.0 (Educational Computer Vision Dataset Pipeline; "
    "Playwright Automated Collector)"
)

SEARCH_QUERIES = [
    "printed circuit board",
    "circuit board",
    "motherboard pcb",
    "electronics pcb assembly",
    "microcontroller pcb",
    "arduino circuit board",
    "soldered circuit board",
    "raspberry pi pcb",
    "computer motherboard",
    "integrated circuit pcb",
    "gpu pcb board",
    "surface mount pcb",
]

CATEGORY_PAGES = [
    "https://commons.wikimedia.org/wiki/Category:Printed_circuit_boards",
    "https://commons.wikimedia.org/wiki/Category:Motherboards",
    "https://commons.wikimedia.org/wiki/Category:Surface_mount_technology",
    "https://commons.wikimedia.org/wiki/Category:Arduino",
]

EXCLUDED_EXTENSIONS = (".svg", ".gif", ".pdf", ".djvu", ".webm", ".ogv", ".ogg", ".mp4", ".tif", ".tiff")
EXCLUDED_KEYWORDS = (
    "diagram",
    "schematic",
    "logo",
    "icon",
    "symbol",
    "flag",
    "map",
    "chart",
    "pinout",
    "block_diagram",
    "flowchart",
    "illustration",
    "drawing",
    "vector",
    "blueprint",
    "circuit_symbol",
    "wiki-logo",
    "alamy",
    "shutterstock",
    "gettyimages",
    "istockphoto",
    "dreamstime",
    "123rf",
    "depositphotos",
    "vecteezy",
    "stock.adobe",
)

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
SAM_MODEL_ID = "facebook/sam-vit-base"
PCB_TEXT_PROMPTS = ["printed circuit board"]
DEFAULT_BOX_THRESHOLD = 0.33
DEFAULT_TEXT_THRESHOLD = 0.25
DEFAULT_NMS_IOU_THRESHOLD = 0.45
MIN_BOX_AREA_RATIO = 0.015


# ---------------------------------------------------------------------------
# Image Validation & Deduplication Helpers
# ---------------------------------------------------------------------------
def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def is_candidate_relevant(url: str, title_or_alt: str) -> bool:
    """Filter out non-photographic extensions and schematic/diagram keywords."""
    lower_url = unquote(url).lower().split("?")[0]
    if any(ext in lower_url for ext in EXCLUDED_EXTENSIONS):
        return False
    combined = f"{lower_url} {title_or_alt.lower()}"
    if any(kw in combined for kw in EXCLUDED_KEYWORDS):
        return False
    return True


def is_near_duplicate(
    dhash_val: int,
    existing_dhashes: list[int],
    threshold: int = DHASH_HAMMING_THRESHOLD,
) -> bool:
    """Check whether dhash_val is within `threshold` Hamming bits of any seen image."""
    for seen in existing_dhashes:
        if hamming_distance(dhash_val, seen) <= threshold:
            return True
    return False


def validate_image_bytes(
    raw_bytes: bytes,
    min_width: int = MIN_IMAGE_WIDTH,
    min_height: int = MIN_IMAGE_HEIGHT,
) -> tuple[bool, Image.Image | None, str]:
    """
    Validate raw downloaded bytes as a high-resolution photographic RGB image.

    Returns:
        (is_valid, rgb_pil_image_or_none, reason_if_invalid)
    """
    if not raw_bytes or len(raw_bytes) < MIN_FILE_BYTES:
        return False, None, f"file too small ({len(raw_bytes)} bytes)"
    if len(raw_bytes) > MAX_FILE_BYTES:
        return False, None, f"file exceeds size cap ({len(raw_bytes)} bytes)"

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = img.convert("RGB")
    except Exception as exc:
        return False, None, f"corrupted or unreadable image ({exc})"

    w, h = rgb.size
    if w < min_width or h < min_height:
        return False, None, f"low resolution ({w}x{h} < {min_width}x{min_height})"

    aspect = max(w / h, h / w)
    if aspect > MAX_ASPECT_RATIO:
        return False, None, f"extreme aspect ratio ({aspect:.2f})"

    arr = np.asarray(rgb, dtype=np.float32)
    if float(np.std(arr)) < 8.0:
        return False, None, "uniform or blank image"

    # Reject white-background line drawings / schematics (>78% near-white pixels)
    near_white_ratio = float(np.mean(np.all(arr > 240.0, axis=-1)))
    if near_white_ratio > 0.78:
        return False, None, f"likely diagram/schematic (white ratio={near_white_ratio:.2f})"

    return True, rgb, "ok"


# ---------------------------------------------------------------------------
# Wikimedia Commons URL Resolution & Playwright Collection
# ---------------------------------------------------------------------------
def derive_wikimedia_highres_urls(thumb_url: str) -> list[str]:
    """
    Given a Wikimedia thumbnail URL, derive high-resolution candidate URLs:
    1) Original full-resolution file on upload.wikimedia.org
    2) 1280px high-resolution render fallback (avoids tiny thumbnails)
    """
    candidates: list[str] = []
    if not thumb_url:
        return candidates

    clean = thumb_url.split("?")[0]
    # Pattern: https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ab/File.jpg/330px-File.jpg
    match = re.match(
        r"^https?://(?:thumb|upload)\.wikimedia\.org/wikipedia/commons/thumb/([0-9a-f]+/[0-9a-f]+/[^/]+)/\d+px-(.+)$",
        clean,
        re.IGNORECASE,
    )
    if match:
        rel_path = match.group(1)
        filename_part = match.group(2)
        original_url = f"https://upload.wikimedia.org/wikipedia/commons/{rel_path}"
        hi_res_1280 = (
            f"https://thumb.wikimedia.org/wikipedia/commons/thumb/"
            f"{rel_path}/1280px-{filename_part}"
        )
        # Prefer original unless filename suggests TIFF/XCF/PNG huge source fallback
        if not rel_path.lower().endswith((".tif", ".tiff", ".xcf")):
            candidates.append(original_url)
        candidates.append(hi_res_1280)
    elif "upload.wikimedia.org/wikipedia/commons/" in clean and "/thumb/" not in clean:
        candidates.append(clean)

    return candidates


def gather_bing_image_candidates(
    page: Page,
    query: str,
    max_scrolls: int = 6,
) -> list[dict[str, str]]:
    """
    Use Playwright to browse Bing Image Search filtered for large high-resolution images,
    scrolling and clicking 'See more images' for pagination.
    """
    url = (
        f"https://www.bing.com/images/search"
        f"?q={quote_plus(query)}&qft=+filterui:imagesize-large&form=IRFLTR"
    )
    print(f"[Collector] Searching Bing Large Images: '{query}'")
    page.goto(url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1800)

    prev_count = 0
    for step in range(max_scrolls):
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(1400)
        see_more = page.locator("a.btn_seemore, input.btn_seemore, .btn_seemore").first
        if see_more.count() > 0 and see_more.is_visible():
            try:
                see_more.click()
                page.wait_for_timeout(1800)
            except Exception:
                pass
        curr_count = page.locator("a.iusc").count()
        if curr_count == prev_count and step >= 2:
            break
        prev_count = curr_count

    items: list[dict[str, str]] = []
    seen_murls: set[str] = set()
    cards = page.locator("a.iusc")
    total = cards.count()
    for idx in range(total):
        try:
            raw_m = cards.nth(idx).get_attribute("m")
            if not raw_m:
                continue
            meta = json.loads(raw_m)
            murl = meta.get("murl") or ""
            if not murl or not murl.startswith("http") or murl in seen_murls:
                continue
            seen_murls.add(murl)
            items.append(
                {
                    "file_page": meta.get("purl") or murl,
                    "direct_url": murl,
                    "thumb_url": meta.get("turl") or "",
                    "title": meta.get("t") or "",
                    "source_website": urlparse(meta.get("purl") or murl).netloc.lower() or "bing.com",
                    "license_name": "unknown",
                    "license_url": "unknown",
                    "creator": "unknown",
                }
            )
        except Exception:
            continue

    print(f"[Collector] Found {len(items)} large-image candidates on Bing for '{query}'")
    return items


def gather_flickr_candidates(
    page: Page,
    query: str,
    max_scrolls: int = 8,
) -> list[dict[str, str]]:
    """
    Use Playwright to browse Flickr photo search with scrolling and 'Load more' pagination,
    upgrading thumbnail URLs to high-resolution (_b / _c) Flickr image URLs.
    """
    url = f"https://www.flickr.com/search/?text={quote_plus(query)}&media=photos"
    print(f"[Collector] Searching Flickr: '{query}'")
    page.goto(url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(2000)

    for _ in range(max_scrolls):
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(1500)
        load_more = page.locator("button:has-text('Load more')").first
        if load_more.count() > 0 and load_more.is_visible():
            try:
                load_more.click()
                page.wait_for_timeout(1800)
            except Exception:
                pass

    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for img in page.locator("img").all():
        try:
            src = img.get_attribute("src") or ""
            alt = img.get_attribute("alt") or ""
            if "live.staticflickr.com" not in src:
                continue
            if src.startswith("//"):
                src = "https:" + src
            clean = src.split("?")[0]
            # Upgrade Flickr small suffixes (_s, _q, _t, _m, _n, _w, _z) to large (_b = 1024px, _c = 800px)
            hi_b = re.sub(r"_(?:s|q|t|m|n|w|z)(\.[a-zA-Z]+)$", r"_b\1", clean)
            hi_c = re.sub(r"_(?:s|q|t|m|n|w|z)(\.[a-zA-Z]+)$", r"_c\1", clean)
            if hi_b == clean and not re.search(r"_[bchk]\.[a-zA-Z]+$", clean):
                hi_b = re.sub(r"(\.[a-zA-Z]+)$", r"_b\1", clean)
            if hi_b in seen:
                continue
            seen.add(hi_b)
            items.append(
                {
                    "file_page": clean,
                    "direct_url": hi_b,
                    "fallback_url": hi_c,
                    "thumb_url": "",
                    "title": alt,
                    "source_website": "flickr.com",
                    "license_name": "unknown",
                    "license_url": "unknown",
                    "creator": "unknown",
                }
            )
        except Exception:
            continue

    print(f"[Collector] Found {len(items)} Flickr candidates for '{query}'")
    return items


def gather_openverse_candidates(
    page: Page,
    query: str,
    max_pages: int = 8,
) -> list[dict[str, str]]:
    """
    Use Playwright to open Openverse image search and paginate high-resolution CC results.
    """
    captured: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    search_url = f"https://openverse.org/search/image?q={quote_plus(query)}"
    print(f"[Collector] Searching Openverse: '{query}'")
    page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1200)

    for page_num in range(1, max_pages + 1):
        api_url = (
            f"https://api.openverse.org/v1/images/"
            f"?q={quote_plus(query)}&page={page_num}&page_size=20"
        )
        try:
            resp = page.context.request.get(api_url, timeout=20000)
            if not resp.ok:
                break
            payload = resp.json()
            results = payload.get("results", [])
            if not results:
                break
            for item in results:
                img_url = item.get("url") or ""
                if not img_url or img_url in seen_urls:
                    continue
                w = item.get("width") or 0
                h = item.get("height") or 0
                if (w and w < MIN_IMAGE_WIDTH) or (h and h < MIN_IMAGE_HEIGHT):
                    continue
                seen_urls.add(img_url)
                ov_license = item.get("license")
                ov_ver = item.get("license_version")
                lic_name = (
                    f"CC {ov_license.upper()} {ov_ver}".strip()
                    if ov_license
                    else "unknown"
                )
                captured.append(
                    {
                        "file_page": item.get("foreign_landing_url") or img_url,
                        "direct_url": img_url,
                        "thumb_url": item.get("thumbnail") or "",
                        "title": item.get("title") or "",
                        "source_website": urlparse(item.get("foreign_landing_url") or img_url).netloc.lower()
                        or "openverse.org",
                        "license_name": lic_name,
                        "license_url": item.get("license_url") or "unknown",
                        "creator": item.get("creator") or "unknown",
                    }
                )
            if not payload.get("next"):
                break
            time.sleep(0.35)
        except Exception:
            break

    print(f"[Collector] Found {len(captured)} high-res candidates on Openverse for '{query}'")
    return captured


def load_metadata_manifest(manifest_path: Path = METADATA_MANIFEST_PATH) -> dict[str, dict[str, str]]:
    """Load per-image source/license metadata manifest if present."""
    if not manifest_path.exists():
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_metadata_manifest(
    manifest: dict[str, dict[str, str]],
    manifest_path: Path = METADATA_MANIFEST_PATH,
) -> None:
    """Persist per-image source/license metadata manifest cleanly to disk."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def resolve_original_from_file_page(context: BrowserContext, file_page_url: str) -> dict[str, str]:
    """Open a Wikimedia File: page in a temporary tab and extract URL, license, and creator."""
    info = {
        "original_url": "",
        "license_name": "unknown",
        "license_url": "unknown",
        "creator": "unknown",
    }
    tab = context.new_page()
    try:
        tab.goto(file_page_url, wait_until="domcontentloaded", timeout=25000)
        full_link = tab.locator("div.fullMedia a.internal").first
        if full_link.count() > 0:
            href = full_link.get_attribute("href")
            if href:
                if href.startswith("//"):
                    href = "https:" + href
                info["original_url"] = href.split("?")[0]
        lic_short = tab.locator("span.licensetpl_short").first
        if lic_short.count() > 0:
            txt = (lic_short.inner_text() or "").strip()
            if txt:
                info["license_name"] = txt
        lic_link = tab.locator("span.licensetpl_link").first
        if lic_link.count() > 0:
            lurl = (lic_link.inner_text() or "").strip()
            if lurl:
                info["license_url"] = lurl
        author_cell = tab.locator("#fileinfotpl_aut + td").first
        if author_cell.count() > 0:
            author = " ".join((author_cell.inner_text() or "").split())
            if author:
                info["creator"] = author[:120]
    except Exception:
        pass
    finally:
        tab.close()
    return info


def gather_mediasearch_candidates(
    page: Page,
    query: str,
    max_scroll_steps: int = 8,
) -> list[dict[str, str]]:
    """Use Playwright to search Wikimedia Commons Special:MediaSearch with scrolling/pagination."""
    url = (
        f"https://commons.wikimedia.org/w/index.php"
        f"?search={quote_plus(query)}&title=Special:MediaSearch&type=image"
    )
    print(f"[Collector] Searching MediaSearch: '{query}'")
    page.goto(url, wait_until="domcontentloaded", timeout=35000)
    page.wait_for_timeout(2000)

    previous_count = 0
    for step in range(max_scroll_steps):
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(1800)

        load_more = page.locator("button.sdms-load-more")
        if load_more.count() > 0 and load_more.first.is_visible():
            try:
                load_more.first.click()
                page.wait_for_timeout(2000)
            except Exception:
                pass

        current_count = page.locator("a.sdms-image-result").count()
        if current_count == previous_count and step >= 2:
            break
        previous_count = current_count

    results = page.locator("a.sdms-image-result")
    total = results.count()
    items: list[dict[str, str]] = []
    for idx in range(total):
        try:
            anchor = results.nth(idx)
            file_href = anchor.get_attribute("href") or ""
            img = anchor.locator("img").first
            thumb_src = img.get_attribute("src") or img.get_attribute("data-src") or ""
            alt = img.get_attribute("alt") or ""
            if file_href or thumb_src:
                items.append(
                    {
                        "file_page": file_href,
                        "thumb_url": thumb_src,
                        "title": alt,
                        "source_website": "commons.wikimedia.org",
                        "license_name": "unknown",
                        "license_url": "unknown",
                        "creator": "unknown",
                    }
                )
        except Exception:
            continue

    print(f"[Collector] Found {len(items)} raw candidates for '{query}'")
    return items


def gather_category_candidates(
    page: Page,
    category_url: str,
    max_pages: int = 4,
) -> list[dict[str, str]]:
    """Collect image candidates from a Wikimedia Commons Category gallery with pagination."""
    items: list[dict[str, str]] = []
    next_url: str | None = category_url
    for page_num in range(1, max_pages + 1):
        if not next_url:
            break
        print(f"[Collector] Browsing category page {page_num}: {next_url}")
        try:
            page.goto(next_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1200)
        except Exception as exc:
            print(f"[Collector] Category navigation failed: {exc}")
            break

        boxes = page.locator("li.gallerybox")
        count = boxes.count()
        for idx in range(count):
            try:
                box = boxes.nth(idx)
                link = box.locator("a.mw-file-description").first
                file_href = link.get_attribute("href") or ""
                if file_href.startswith("/"):
                    file_href = "https://commons.wikimedia.org" + file_href
                img = box.locator("img").first
                thumb_src = img.get_attribute("src") or ""
                if thumb_src.startswith("//"):
                    thumb_src = "https:" + thumb_src
                alt = img.get_attribute("alt") or ""
                items.append(
                    {
                        "file_page": file_href,
                        "thumb_url": thumb_src,
                        "title": alt,
                        "source_website": "commons.wikimedia.org",
                        "license_name": "unknown",
                        "license_url": "unknown",
                        "creator": "unknown",
                    }
                )
            except Exception:
                continue

        next_link = page.locator("#mw-category-media a:has-text('next page')").first
        if next_link.count() > 0:
            href = next_link.get_attribute("href")
            next_url = f"https://commons.wikimedia.org{href}" if href and href.startswith("/") else href
        else:
            next_url = None

    return items


def scan_existing_raw_images(
    raw_dir: Path,
) -> tuple[int, set[str], list[int], list[Path]]:
    """Validate and index any existing images in `raw_dir` to prevent duplicates on resume."""
    seen_sha256: set[str] = set()
    seen_dhashes: list[int] = []
    valid_paths: list[Path] = []
    max_index = 0

    for path in sorted(raw_dir.glob("image_*.jpg")):
        match = re.match(r"image_(\d+)\.jpg$", path.name)
        if match:
            max_index = max(max_index, int(match.group(1)))
        try:
            raw_bytes = path.read_bytes()
            ok, rgb, reason = validate_image_bytes(raw_bytes)
            if not ok or rgb is None:
                print(f"[Collector] Removing invalid existing file {path.name}: {reason}")
                path.unlink(missing_ok=True)
                continue
            sha = hashlib.sha256(rgb.tobytes()).hexdigest()
            dh = compute_dhash(rgb)
            if sha in seen_sha256 or is_near_duplicate(dh, seen_dhashes):
                print(f"[Collector] Removing duplicate existing file {path.name}")
                path.unlink(missing_ok=True)
                continue
            seen_sha256.add(sha)
            seen_dhashes.append(dh)
            valid_paths.append(path)
        except Exception:
            path.unlink(missing_ok=True)

    return max_index, seen_sha256, seen_dhashes, valid_paths


def reindex_raw_images(
    raw_dir: Path,
    manifest: dict[str, dict[str, str]] | None = None,
) -> list[Path]:
    """Ensure saved valid images are sequentially named image_001.jpg ... image_NNN.jpg."""
    existing = sorted(raw_dir.glob("image_*.jpg"))
    temp_entries: list[tuple[Path, dict[str, str] | None]] = []
    for idx, p in enumerate(existing, start=1):
        meta = manifest.get(p.name) if manifest is not None else None
        tmp = raw_dir / f".tmp_reindex_{idx:04d}.jpg"
        p.rename(tmp)
        temp_entries.append((tmp, meta))

    final_paths: list[Path] = []
    updated_manifest: dict[str, dict[str, str]] = {}
    for idx, (tmp, meta) in enumerate(temp_entries, start=1):
        target = raw_dir / f"image_{idx:03d}.jpg"
        tmp.rename(target)
        final_paths.append(target)
        if manifest is not None and meta is not None:
            updated_manifest[target.name] = meta

    if manifest is not None:
        manifest.clear()
        manifest.update(updated_manifest)
    return final_paths


def collect_images(
    raw_dir: Path = RAW_IMAGES_DIR,
    target_count: int = DEFAULT_TARGET_IMAGES,
    min_required: int = MIN_REQUIRED_IMAGES,
    headless: bool = True,
) -> list[Path]:
    """
    Collect at least `min_required` unique, valid, high-resolution PCB images using Playwright.

    Raises:
        RuntimeError: If fewer than `min_required` valid images are collected.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_count = max(target_count, min_required)

    next_index, seen_sha256, seen_dhashes, valid_paths = scan_existing_raw_images(raw_dir)
    manifest = load_metadata_manifest(raw_dir / "metadata.json")
    if len(valid_paths) >= target_count:
        final = reindex_raw_images(raw_dir, manifest)
        save_metadata_manifest(manifest, raw_dir / "metadata.json")
        print(f"[Collector] Already have {len(final)} valid unique images.")
        return final

    seen_file_pages: set[str] = set()
    rate_limited_hosts: set[str] = set()
    host_429_counts: dict[str, int] = {}
    attempted = 0
    rejected = 0

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1440, "height": 900},
        )
        page = context.new_page()

        def process_candidates(candidates: list[dict[str, str]]) -> None:
            nonlocal next_index, attempted, rejected
            for item in candidates:
                if len(valid_paths) >= target_count:
                    return

                file_page = item.get("file_page", "")
                direct_url = item.get("direct_url", "")
                fallback_url = item.get("fallback_url", "")
                thumb_url = item.get("thumb_url", "")
                title = item.get("title", "")

                dedup_key = direct_url or file_page or thumb_url
                if not dedup_key or dedup_key in seen_file_pages:
                    continue
                seen_file_pages.add(dedup_key)

                if not is_candidate_relevant(f"{file_page} {direct_url} {thumb_url}", title):
                    rejected += 1
                    continue

                candidate_urls: list[str] = []
                if direct_url:
                    candidate_urls.append(direct_url)
                if fallback_url and fallback_url != direct_url:
                    candidate_urls.append(fallback_url)
                candidate_urls.extend(derive_wikimedia_highres_urls(thumb_url))
                resolved_meta: dict[str, str] = {}
                if not candidate_urls and file_page:
                    resolved_meta = resolve_original_from_file_page(context, file_page)
                    if resolved_meta.get("original_url"):
                        candidate_urls.append(resolved_meta["original_url"])

                if not candidate_urls:
                    rejected += 1
                    continue

                downloaded_rgb: Image.Image | None = None
                winning_url = ""
                for dl_url in candidate_urls:
                    host = urlparse(dl_url).netloc.lower()
                    if host in rate_limited_hosts:
                        continue
                    attempted += 1
                    try:
                        time.sleep(0.20)
                        resp = context.request.get(dl_url, timeout=20000)
                        if resp.status in (429, 503):
                            host_429_counts[host] = host_429_counts.get(host, 0) + 1
                            if host_429_counts[host] >= 3:
                                print(f"[Collector] Host {host} rate-limited repeatedly; switching to other sources.")
                                rate_limited_hosts.add(host)
                            else:
                                time.sleep(2.0)
                            continue
                        if not resp.ok:
                            continue
                        host_429_counts[host] = 0
                        content_type = resp.headers.get("content-type", "").lower()
                        if "image/" not in content_type and "octet-stream" not in content_type:
                            continue
                        raw_bytes = resp.body()
                        ok, rgb, _reason = validate_image_bytes(raw_bytes)
                        if ok and rgb is not None:
                            downloaded_rgb = rgb
                            winning_url = dl_url
                            break
                    except Exception:
                        continue

                if downloaded_rgb is None:
                    rejected += 1
                    continue

                pixel_sha = hashlib.sha256(downloaded_rgb.tobytes()).hexdigest()
                dhash_val = compute_dhash(downloaded_rgb)
                if pixel_sha in seen_sha256 or is_near_duplicate(dhash_val, seen_dhashes):
                    rejected += 1
                    continue

                next_index += 1
                out_path = raw_dir / f"image_{next_index:03d}.jpg"
                downloaded_rgb.save(out_path, format="JPEG", quality=95)

                manifest[out_path.name] = {
                    "source_url": winning_url or direct_url or "unknown",
                    "landing_url": file_page or "unknown",
                    "source_website": item.get("source_website")
                    or (urlparse(winning_url).netloc.lower() if winning_url else "unknown"),
                    "license_name": resolved_meta.get("license_name")
                    or item.get("license_name")
                    or "unknown",
                    "license_url": resolved_meta.get("license_url")
                    or item.get("license_url")
                    or "unknown",
                    "creator": resolved_meta.get("creator")
                    or item.get("creator")
                    or "unknown",
                }
                save_metadata_manifest(manifest, raw_dir / "metadata.json")

                seen_sha256.add(pixel_sha)
                seen_dhashes.append(dhash_val)
                valid_paths.append(out_path)

                if len(valid_paths) % 10 == 0 or len(valid_paths) == target_count:
                    print(
                        f"[Collector] Saved {len(valid_paths)}/{target_count} valid unique images "
                        f"(attempted={attempted}, skipped/rejected={rejected})"
                    )
                time.sleep(0.15)

        for query in SEARCH_QUERIES:
            if len(valid_paths) >= target_count:
                break
            try:
                bing_candidates = gather_bing_image_candidates(page, query)
                process_candidates(bing_candidates)
            except Exception as exc:
                print(f"[Collector] Bing query '{query}' encountered an error: {exc}")

            if len(valid_paths) >= target_count:
                break
            try:
                ov_candidates = gather_openverse_candidates(page, query)
                process_candidates(ov_candidates)
            except Exception as exc:
                print(f"[Collector] Openverse query '{query}' encountered an error: {exc}")

            if len(valid_paths) >= target_count:
                break
            if "live.staticflickr.com" not in rate_limited_hosts:
                try:
                    fl_candidates = gather_flickr_candidates(page, query)
                    process_candidates(fl_candidates)
                except Exception as exc:
                    print(f"[Collector] Flickr query '{query}' encountered an error: {exc}")

        if len(valid_paths) < target_count:
            for cat_url in CATEGORY_PAGES:
                if len(valid_paths) >= target_count:
                    break
                try:
                    candidates = gather_category_candidates(page, cat_url)
                    process_candidates(candidates)
                except Exception as exc:
                    print(f"[Collector] Category '{cat_url}' encountered an error: {exc}")

        browser.close()

    final_paths = reindex_raw_images(raw_dir, manifest)
    # Final strict disk verification
    _, _, _, verified_paths = scan_existing_raw_images(raw_dir)
    verified_paths = reindex_raw_images(raw_dir, manifest)
    save_metadata_manifest(manifest, raw_dir / "metadata.json")
    print(
        f"[Collector] Finished. Verified valid unique images on disk: {len(verified_paths)}"
    )
    if len(verified_paths) < min_required:
        raise RuntimeError(
            f"Collection failed minimum requirement: found {len(verified_paths)} valid images, "
            f"need at least {min_required}."
        )
    return verified_paths


# ---------------------------------------------------------------------------
# Zero-Shot Automatic Annotation (Grounding DINO + SAM)
# ---------------------------------------------------------------------------
def compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1, y1, x2, y2] box and an array of [N, 4] boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def nms_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
) -> list[int]:
    """Pure-NumPy Non-Maximum Suppression returning kept indices."""
    if len(boxes_xyxy) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)
        if len(order) == 1:
            break
        ious = compute_iou(boxes_xyxy[idx], boxes_xyxy[order[1:]])
        remaining = np.where(ious <= iou_threshold)[0]
        order = order[remaining + 1]
    return keep


def suppress_nested_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    min_containment: float = 0.75,
    min_area_ratio: float = 2.2,
) -> list[int]:
    """
    Suppress small sub-component boxes (e.g., mounted ICs, USB ports, connectors)
    that lie largely inside a larger whole-PCB detection while preserving distinct
    adjacent boards.
    """
    n = len(boxes_xyxy)
    if n <= 1:
        return list(range(n))

    areas = np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * np.maximum(
        0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    )
    suppressed = [False] * n
    for i in range(n):
        if suppressed[i]:
            continue
        for j in range(n):
            if i == j or suppressed[j]:
                continue
            if areas[i] < min_area_ratio * max(areas[j], 1.0):
                continue
            # Only let a strong whole-board box suppress an inner sub-component
            if scores[i] < 0.35 or scores[i] < scores[j] - 0.08:
                continue
            ix1 = max(boxes_xyxy[i, 0], boxes_xyxy[j, 0])
            iy1 = max(boxes_xyxy[i, 1], boxes_xyxy[j, 1])
            ix2 = min(boxes_xyxy[i, 2], boxes_xyxy[j, 2])
            iy2 = min(boxes_xyxy[i, 3], boxes_xyxy[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            containment = inter / max(float(areas[j]), 1e-6)
            if containment >= min_containment:
                suppressed[j] = True

    return [idx for idx in range(n) if not suppressed[idx]]


def load_annotation_overrides(path: Path = ANNOTATION_OVERRIDES_PATH) -> dict[str, Any]:
    """Load documented per-image exclusions for known zero-shot false positives."""
    if not path.exists():
        return {"exclude_boxes": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("exclude_boxes", []), list):
        raise ValueError(f"Invalid annotation override format: {path}")
    return data


def is_manually_excluded_box(
    file_name: str,
    box_xyxy: list[float] | np.ndarray,
    overrides: dict[str, Any],
    iou_threshold: float = 0.75,
) -> bool:
    """Match a detector box to a documented exclusion by filename and IoU."""
    box = np.asarray(box_xyxy, dtype=np.float32).reshape(1, 4)
    for exclusion in overrides.get("exclude_boxes", []):
        if exclusion.get("file_name") != file_name:
            continue
        x, y, width, height = (float(v) for v in exclusion["bbox_xywh"])
        reference = np.asarray([x, y, x + width, y + height], dtype=np.float32)
        if float(compute_iou(reference, box)[0]) >= iou_threshold:
            return True
    return False


def mask_to_coco_polygons(mask: np.ndarray, min_area: float = 25.0) -> list[list[float]]:
    """Convert a binary 2D mask (H, W) into COCO polygon segmentation lists."""
    uint8_mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(uint8_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        epsilon = 0.002 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if approx.shape[0] < 3:
            approx = contour
        flat = approx.reshape(-1).astype(float).tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])
    return polygons


def draw_annotations_overlay(
    image_bgr: np.ndarray,
    annotations: list[dict[str, Any]],
    masks: list[np.ndarray | None],
    scores: list[float],
) -> np.ndarray:
    """Render bounding boxes, segmentation masks, and confidence scores for visual audit."""
    canvas = image_bgr.copy()
    overlay = canvas.copy()
    h_img, w_img = canvas.shape[:2]
    max_dim = max(h_img, w_img)
    thickness = max(2, int(round(max_dim / 450.0)))
    font_scale = max(0.55, max_dim / 1400.0)
    font_thickness = max(1, int(round(max_dim / 700.0)))

    for idx, ann in enumerate(annotations):
        x, y, w, h = ann["bbox"]
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + w)), int(round(y + h))
        color = (0, 220, 80)

        mask = masks[idx] if idx < len(masks) else None
        if mask is not None:
            overlay[mask > 0] = (0, 200, 100)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        score = scores[idx] if idx < len(scores) else 0.0
        label = f"circuit_board {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        pad = max(4, thickness * 2)
        ty = max(y1 - pad, th + pad * 2)
        cv2.rectangle(canvas, (x1, ty - th - pad * 2), (x1 + tw + pad * 2, ty + pad), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + pad, ty - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            font_thickness,
            cv2.LINE_AA,
        )

    blended = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0)
    return blended


def annotate_dataset(
    raw_dir: Path = RAW_IMAGES_DIR,
    annotated_dir: Path = ANNOTATED_IMAGES_DIR,
    coco_path: Path = COCO_JSON_PATH,
    box_threshold: float = DEFAULT_BOX_THRESHOLD,
    text_threshold: float = DEFAULT_TEXT_THRESHOLD,
    use_sam: bool = False,
    max_images: int | None = None,
) -> dict[str, Any]:
    """
    Run zero-shot object detection (Grounding DINO) and optional mask generation (SAM)
    on all images in `raw_dir`, export strict COCO JSON, and save visual previews.
    """
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    annotated_dir.mkdir(parents=True, exist_ok=True)
    coco_path.parent.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(raw_dir.glob("image_*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise RuntimeError(f"No images found in {raw_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    print(f"[Annotator] Loading Grounding DINO ({GROUNDING_DINO_MODEL_ID}) on {device}...")
    try:
        gd_processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID, local_files_only=True)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            GROUNDING_DINO_MODEL_ID, local_files_only=True
        ).to(device)
    except Exception:
        gd_processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_MODEL_ID).to(device)
    gd_model.eval()

    sam_processor = None
    sam_model = None
    if use_sam:
        from transformers import SamModel, SamProcessor

        print(f"[Annotator] Loading SAM ({SAM_MODEL_ID}) on {device}...")
        try:
            sam_processor = SamProcessor.from_pretrained(SAM_MODEL_ID, local_files_only=True)
            sam_model = SamModel.from_pretrained(SAM_MODEL_ID, local_files_only=True).to(device)
        except Exception:
            sam_processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
            sam_model = SamModel.from_pretrained(SAM_MODEL_ID).to(device)
        sam_model.eval()

    manifest = load_metadata_manifest(raw_dir / "metadata.json")
    annotation_overrides = load_annotation_overrides()
    license_registry: dict[tuple[str, str], int] = {("unknown", "unknown"): 1}
    licenses_list: list[dict[str, Any]] = [
        {
            "id": 1,
            "name": "unknown",
            "url": "unknown",
        }
    ]

    def get_or_register_license_id(lic_name: str, lic_url: str) -> int:
        norm_name = (lic_name or "unknown").strip() or "unknown"
        norm_url = (lic_url or "unknown").strip() or "unknown"
        key = (norm_name, norm_url)
        if key not in license_registry:
            new_id = len(licenses_list) + 1
            license_registry[key] = new_id
            licenses_list.append({"id": new_id, "name": norm_name, "url": norm_url})
        return license_registry[key]

    coco_data: dict[str, Any] = {
        "info": {
            "description": "Automated Circuit Board (PCB) Zero-Shot Dataset - Phase 1",
            "version": "1.1",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(),
            "models": {
                "detector": GROUNDING_DINO_MODEL_ID,
                "segmenter": SAM_MODEL_ID if use_sam else None,
            },
            "prompts": PCB_TEXT_PROMPTS,
            "thresholds": {
                "box_threshold": box_threshold,
                "text_threshold": text_threshold,
                "nms_iou_threshold": DEFAULT_NMS_IOU_THRESHOLD,
            },
            "manual_overrides_file": ANNOTATION_OVERRIDES_PATH.name
            if ANNOTATION_OVERRIDES_PATH.exists()
            else None,
        },
        "licenses": licenses_list,
        "categories": [
            {
                "id": 1,
                "name": "circuit_board",
                "supercategory": "electronics",
            }
        ],
        "images": [],
        "annotations": [],
    }

    annotation_id = 1
    images_with_detections = 0
    images_without_detections = 0

    for image_id, img_path in enumerate(image_paths, start=1):
        try:
            with Image.open(img_path) as pil_probe:
                pil_img = pil_probe.convert("RGB")
        except Exception as exc:
            print(f"[Annotator] Skipping unreadable image {img_path.name}: {exc}")
            continue

        width, height = pil_img.size
        img_meta = manifest.get(img_path.name, {})
        lic_name = img_meta.get("license_name", "unknown") or "unknown"
        lic_url = img_meta.get("license_url", "unknown") or "unknown"
        lic_id = get_or_register_license_id(lic_name, lic_url)

        coco_image_record = {
            "id": image_id,
            "file_name": img_path.name,
            "width": width,
            "height": height,
            "license": lic_id,
            "source_url": img_meta.get("source_url", "unknown") or "unknown",
            "landing_url": img_meta.get("landing_url", "unknown") or "unknown",
            "source_website": img_meta.get("source_website", "unknown") or "unknown",
            "license_name": lic_name,
            "license_url": lic_url,
            "creator": img_meta.get("creator", "unknown") or "unknown",
        }
        for optional_meta_key in ("license_evidence_url", "attribution_note"):
            if img_meta.get(optional_meta_key):
                coco_image_record[optional_meta_key] = img_meta[optional_meta_key]
        coco_data["images"].append(coco_image_record)

        # Grounding DINO expects nested list of text queries in transformers >= 4.50 / 5.x
        inputs = gd_processor(
            images=pil_img,
            text=[PCB_TEXT_PROMPTS],
            size={"shortest_edge": 512, "longest_edge": 800},
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = gd_model(**inputs)

        results = gd_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
        )

        res = results[0]
        raw_boxes = res["boxes"].detach().cpu().numpy()
        raw_scores = res["scores"].detach().cpu().numpy()

        # Filter out degenerate/micro-component boxes, run IoU NMS, then suppress nested sub-components
        valid_indices: list[int] = []
        clamped_boxes: list[list[float]] = []
        filtered_scores: list[float] = []
        img_area = float(width * height)

        for box, score in zip(raw_boxes, raw_scores):
            x1 = float(np.clip(box[0], 0.0, float(width)))
            y1 = float(np.clip(box[1], 0.0, float(height)))
            x2 = float(np.clip(box[2], 0.0, float(width)))
            y2 = float(np.clip(box[3], 0.0, float(height)))
            bw = x2 - x1
            bh = y2 - y1
            area_ratio = (bw * bh) / max(img_area, 1.0)
            if bw >= 16.0 and bh >= 16.0 and (area_ratio >= MIN_BOX_AREA_RATIO or float(score) >= 0.50):
                clamped_boxes.append([x1, y1, x2, y2])
                filtered_scores.append(float(score))

        if clamped_boxes:
            boxes_arr = np.array(clamped_boxes, dtype=np.float32)
            scores_arr = np.array(filtered_scores, dtype=np.float32)
            nms_indices = nms_boxes(boxes_arr, scores_arr, iou_threshold=DEFAULT_NMS_IOU_THRESHOLD)
            nms_boxes_arr = boxes_arr[nms_indices]
            nms_scores_arr = scores_arr[nms_indices]
            kept_rel = suppress_nested_boxes(nms_boxes_arr, nms_scores_arr)
            valid_indices = [nms_indices[k] for k in kept_rel]
        else:
            boxes_arr = np.zeros((0, 4), dtype=np.float32)
            scores_arr = np.zeros((0,), dtype=np.float32)

        retained_indices = [
            i
            for i in valid_indices
            if not is_manually_excluded_box(img_path.name, boxes_arr[i], annotation_overrides)
        ]
        excluded_count = len(valid_indices) - len(retained_indices)
        if excluded_count:
            print(f"[Annotator] Applied {excluded_count} manual exclusion(s) to {img_path.name}.")
        kept_boxes = [boxes_arr[i].tolist() for i in retained_indices]
        kept_scores = [float(scores_arr[i]) for i in retained_indices]

        # Generate SAM masks for kept boxes
        kept_masks: list[np.ndarray | None] = [None] * len(kept_boxes)
        if use_sam and sam_processor is not None and sam_model is not None and kept_boxes:
            try:
                sam_inputs = sam_processor(
                    pil_img,
                    input_boxes=[kept_boxes],
                    return_tensors="pt",
                ).to(device)
                with torch.no_grad():
                    sam_outputs = sam_model(**sam_inputs)
                post_masks = sam_processor.image_processor.post_process_masks(
                    sam_outputs.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )
                # post_masks[0] shape: (num_boxes, 3, H, W)
                iou_scores = sam_outputs.iou_scores.cpu().numpy()[0]  # (num_boxes, 3)
                masks_tensor = post_masks[0].numpy()
                for b_idx in range(len(kept_boxes)):
                    best_mask_idx = int(np.argmax(iou_scores[b_idx]))
                    kept_masks[b_idx] = masks_tensor[b_idx, best_mask_idx].astype(np.uint8)
            except Exception as exc:
                print(f"[Annotator] SAM mask generation warning on {img_path.name}: {exc}")

        image_annotations: list[dict[str, Any]] = []
        for b_idx, (box_xyxy, score) in enumerate(zip(kept_boxes, kept_scores)):
            x1, y1, x2, y2 = box_xyxy
            bw = round(x2 - x1, 2)
            bh = round(y2 - y1, 2)
            bx = round(x1, 2)
            by = round(y1, 2)
            if bw <= 0 or bh <= 0:
                continue

            ann_record: dict[str, Any] = {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [bx, by, bw, bh],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            }

            mask = kept_masks[b_idx]
            if mask is not None:
                polygons = mask_to_coco_polygons(mask)
                if polygons:
                    ann_record["segmentation"] = polygons
                    mask_area = float(np.sum(mask > 0))
                    if mask_area > 0:
                        ann_record["area"] = round(mask_area, 2)

            coco_data["annotations"].append(ann_record)
            image_annotations.append(ann_record)
            annotation_id += 1

        if image_annotations:
            images_with_detections += 1
        else:
            images_without_detections += 1

        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        vis_bgr = draw_annotations_overlay(img_bgr, image_annotations, kept_masks, kept_scores)
        cv2.imwrite(str(annotated_dir / img_path.name), vis_bgr)

        if image_id % 10 == 0 or image_id == len(image_paths):
            print(
                f"[Annotator] Processed {image_id}/{len(image_paths)} images | "
                f"total annotations={len(coco_data['annotations'])} | "
                f"with_det={images_with_detections} | no_det={images_without_detections}"
            )

    with open(coco_path, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2)

    print(f"[Annotator] Saved COCO JSON to {coco_path}")
    return coco_data


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Playwright PCB Image Collection & Zero-Shot COCO Annotation"
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Run only Playwright image collection and validation.",
    )
    parser.add_argument(
        "--annotate-only",
        action="store_true",
        help="Run only zero-shot annotation on existing raw_images/.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=DEFAULT_TARGET_IMAGES,
        help=f"Number of valid unique images to collect (minimum {MIN_REQUIRED_IMAGES}).",
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=DEFAULT_BOX_THRESHOLD,
        help="Grounding DINO box confidence threshold.",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=DEFAULT_TEXT_THRESHOLD,
        help="Grounding DINO text confidence threshold.",
    )
    parser.add_argument(
        "--with-sam",
        action="store_true",
        help="Also run SAM segmentation mask generation (recommended on GPU; slow on CPU).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit on number of images to annotate (for quick smoke testing).",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run Playwright browser in visible (non-headless) mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.annotate_only:
        collected = collect_images(
            raw_dir=RAW_IMAGES_DIR,
            target_count=args.target_count,
            min_required=MIN_REQUIRED_IMAGES,
            headless=not args.headed,
        )
        print(f"[Pipeline] Collection verified: {len(collected)} valid unique images.")

    if not args.collect_only:
        annotate_dataset(
            raw_dir=RAW_IMAGES_DIR,
            annotated_dir=ANNOTATED_IMAGES_DIR,
            coco_path=COCO_JSON_PATH,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            use_sam=args.with_sam,
            max_images=args.max_images,
        )


if __name__ == "__main__":
    main()
