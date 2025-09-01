#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hugging Face Model SVG Path Crawler

- Fetches the full model list from Hugging Face Hub.
- For each model, if it has downloads > 0, visits the model page and extracts
  the SVG path `d` attribute from the second <path> inside `.model-graph`.
- Saves results in batches of 1000 to ./models_3_12/models_info_batch_{N}.txt
  (JSON, UTF-8), and writes failed IDs to failed_get_svg_3_12.txt.

Usage:
    python crawl_model_svg.py --start 0 --end 5000
"""

import argparse
import json
import logging
import os
import time
from typing import List, Optional, Dict, Any
import requests
from bs4 import BeautifulSoup
from huggingface_hub import list_models
from tqdm import tqdm

# ----------------------------- Config ---------------------------------

OUTPUT_DIR = "./models_3_12"
FAILED_LIST_PATH = "failed_get_svg_3_12.txt"
BATCH_SIZE = 1000
REQUEST_TIMEOUT = 30  # seconds
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; HF-Model-Graph-Crawler/1.0; +https://huggingface.co)"
}

# ----------------------------- Logging --------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("crawler")

# ----------------------------- Helpers --------------------------------


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_batch(info_list: List[Dict[str, Any]], batch_number: int) -> None:
    """Save a batch of model info records to disk as pretty JSON."""
    ensure_dir(OUTPUT_DIR)
    out_path = os.path.join(OUTPUT_DIR, f"models_info_batch_{batch_number}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info_list, f, ensure_ascii=False, indent=4)
    logger.info("Saved batch #%d with %d records -> %s", batch_number, len(info_list), out_path)


def save_failed_list(failed_ids: List[str]) -> None:
    """Write failed model IDs to a text file, one per line."""
    if not failed_ids:
        logger.info("No failed IDs to save.")
        return
    with open(FAILED_LIST_PATH, "w", encoding="utf-8") as f:
        for mid in failed_ids:
            f.write(f"{mid}\n")
    logger.info("Saved %d failed IDs -> %s", len(failed_ids), FAILED_LIST_PATH)


def extract_model_svg_path(model_id: str, session: requests.Session, max_retries: int = 2) -> Optional[str]:
    """
    Visit a Hugging Face model page and extract the second <path> 'd' attribute
    inside the '.model-graph' div. Returns None if not found or on failure.
    """
    url = f"https://huggingface.co/{model_id}"
    retries_left = max_retries

    while retries_left > 0:
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                logger.warning("HTTP 429 Too Many Requests for %s; sleeping 60s then retrying...", model_id)
                time.sleep(60)
                retries_left -= 1
                continue
            if resp.status_code >= 500:
                logger.warning("Server error %s for %s; sleeping 30s then retrying...", resp.status_code, model_id)
                time.sleep(30)
                retries_left -= 1
                continue
            if resp.status_code != 200:
                logger.error("Unexpected status %s for %s", resp.status_code, model_id)
                return None

            soup = BeautifulSoup(resp.content, "html.parser")
            graph = soup.find("div", class_="model-graph")
            if not graph:
                return None

            paths = graph.find_all("path")
            if len(paths) > 1 and paths[1].has_attr("d"):
                return paths[1]["d"]

            # second path not found
            return None

        except requests.RequestException as e:
            logger.warning("Request error for %s: %s (retries left: %d)", model_id, e, retries_left - 1)
            time.sleep(10)
            retries_left -= 1

    return None


# ------------------------------ Main ----------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crawl Hugging Face models and extract SVG path data from their pages."
    )
    parser.add_argument("--start", type=int, default=0, help="Start index in the model list (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="End index in the model list (exclusive).")
    args = parser.parse_args()

    logger.info("Fetching models from Hugging Face Hub (full list)...")
    models = list(list_models(full="full"))
    total = len(models)
    logger.info("Total models available: %d", total)

    start_idx = max(0, args.start)
    end_idx = total if args.end is None or args.end > total else args.end
    if start_idx >= end_idx:
        logger.error("Invalid range: start=%d, end=%d, total=%d", start_idx, end_idx, total)
        return

    info_batch: List[Dict[str, Any]] = []
    batch_number = (start_idx // BATCH_SIZE) + 1
    failed_ids: List[str] = []

    with requests.Session() as session:
        session.headers.update(HEADERS)

        with tqdm(total=end_idx - start_idx, desc="Processing Models", unit="model") as pbar:
            for idx in range(start_idx, end_idx):
                model = models[idx]
                model_id = model.id

                # Skip models we already know failed in this run (not usually populated until later)
                if model_id in failed_ids:
                    pbar.update(1)
                    continue

                downloads = getattr(model, "downloads", None)
                svg_path = None

                # Only fetch the page if the model has at least one download
                if downloads and downloads > 0:
                    svg_path = extract_model_svg_path(model_id, session=session)

                if svg_path is not None:
                    info_batch.append({model_id: [downloads, svg_path]})
                else:
                    # Keep behavior aligned with original: record even if svg_path is None,
                    # unless it explicitly failed due to retries logic.
                    info_batch.append({model_id: [downloads, None]})
                    if downloads and downloads > 0:
                        failed_ids.append(model_id)

                # Flush every BATCH_SIZE records
                if len(info_batch) % BATCH_SIZE == 0:
                    save_batch(info_batch, batch_number)
                    info_batch.clear()
                    batch_number += 1

                pbar.update(1)

    # Save any remaining records and the failed list
    if info_batch:
        save_batch(info_batch, batch_number)
    save_failed_list(failed_ids)

    logger.info("Done. Processed indices [%d, %d).", start_idx, end_idx)


if __name__ == "__main__":
    main()


### please add it into your code to process the SVG data
def process_data(downloads, data_string):
    if downloads is None or data_string is None:
        return downloads, []

    # Extract numbers from the string
    numbers_before_C = re.findall(r'([\d\.]+)C', data_string)
    numbers_before_L = re.findall(r'([\d\.]+) L', data_string)
    new_list = numbers_before_C + [numbers_before_L[1]]
    new_list_float = [float(item) for item in new_list]

    # Calculate daily downloads
    downloads_list_new = [100 - item for item in new_list_float]
    sum_downloads = sum(downloads_list_new)
    downloads_list_daily = [round(downloads * (item/sum_downloads)) for item in downloads_list_new]

    return downloads, downloads_list_daily
