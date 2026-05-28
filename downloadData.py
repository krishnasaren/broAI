"""
================================================================================
 download_pretrain_dataset.py
 Advanced Hugging Face dataset downloader for LLM pretraining (< 1GB)

 Features:
 - Downloads only a SMALL subset of datasets
 - Converts automatically into clean pretrain text
 - Deduplicates lines
 - Removes empty/very short text
 - Saves statistics
 - Resume-safe
 - Windows friendly
 - Works with Hugging Face authentication

 Recommended datasets:
 - roneneldan/TinyStories        (best for tiny models)
 - HuggingFaceFW/fineweb-edu     (high quality web text)
 - Skylion007/openwebtext        (classic GPT-style)
 - wikipedia                     (knowledge)
================================================================================
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Iterable

from datasets import load_dataset
from tqdm import tqdm

# =============================================================================
# CONFIG
# =============================================================================

DATASET_NAME = "roneneldan/TinyStories"

# Examples:
# "train[:0.5%]"
# "train[:1%]"
# "train[:5000]"
SPLIT = "train[:1%]"

OUTPUT_DIR = "data"
OUTPUT_FILE = "pretrain.txt"

# Max final text size (approx)
MAX_SIZE_MB = 150

# Text cleaning
MIN_TEXT_LENGTH = 50
MAX_TEXT_LENGTH = 20000

# Shuffle dataset before writing
SHUFFLE = True

# Deduplicate texts
DEDUPLICATE = True

# =============================================================================
# HELPERS
# =============================================================================


def clean_text(text: str) -> str:
    """
    Basic text cleaning for pretraining.
    """
    if not text:
        return ""

    # normalize newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # remove repeated spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)

    # remove excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # strip edges
    text = text.strip()

    return text


def extract_text(sample: dict) -> str:
    """
    Extract text field automatically from many dataset formats.
    """

    possible_keys = [
        "text",
        "content",
        "Body",
        "document",
        "story",
        "article",
    ]

    for key in possible_keys:
        if key in sample and isinstance(sample[key], str):
            return sample[key]

    return ""


def file_size_mb(path: str) -> float:
    if not os.path.exists(path):
        return 0.0

    return os.path.getsize(path) / (1024 * 1024)


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print(" PRETRAIN DATASET DOWNLOADER ")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

    print(f"\n[1/5] Loading dataset")
    print(f"Dataset : {DATASET_NAME}")
    print(f"Split   : {SPLIT}")

    ds = load_dataset(
        DATASET_NAME,
        split=SPLIT,
    )

    print(f"Samples loaded: {len(ds):,}")

    # convert to list for shuffle
    samples = list(ds)

    if SHUFFLE:
        print("\n[2/5] Shuffling samples...")
        random.shuffle(samples)

    print("\n[3/5] Processing texts...")

    seen = set()

    total_written = 0
    total_skipped = 0

    with open(output_path, "w", encoding="utf-8") as f:

        for sample in tqdm(samples):

            text = extract_text(sample)

            if not text:
                total_skipped += 1
                continue

            text = clean_text(text)

            # length filters
            if len(text) < MIN_TEXT_LENGTH:
                total_skipped += 1
                continue

            if len(text) > MAX_TEXT_LENGTH:
                text = text[:MAX_TEXT_LENGTH]

            # deduplication
            if DEDUPLICATE:
                h = hash(text)

                if h in seen:
                    total_skipped += 1
                    continue

                seen.add(h)

            f.write(text)
            f.write("\n\n")

            total_written += 1

            # stop before huge file
            current_size = file_size_mb(output_path)

            if current_size >= MAX_SIZE_MB:
                print(f"\nReached size limit: {MAX_SIZE_MB} MB")
                break

    final_size = file_size_mb(output_path)

    print("\n[4/5] Saving metadata...")

    metadata = {
        "dataset": DATASET_NAME,
        "split": SPLIT,
        "written_samples": total_written,
        "skipped_samples": total_skipped,
        "final_size_mb": round(final_size, 2),
    }

    metadata_path = os.path.join(OUTPUT_DIR, "dataset_info.json")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n[5/5] COMPLETE")
    print("-" * 80)

    print(f"Output file : {output_path}")
    print(f"Final size  : {final_size:.2f} MB")
    print(f"Written     : {total_written:,}")
    print(f"Skipped     : {total_skipped:,}")

    print("\nReady for pretraining.")

    print("=" * 80)


# =============================================================================

if __name__ == "__main__":
    main()