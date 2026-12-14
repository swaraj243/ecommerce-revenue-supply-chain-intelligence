"""
Review Root Cause Classifier using Google Gemini GenAI.

This script connects to the local SQLite database `olist_ecommerce.db`,
fetches 50 negative reviews (review_score <= 2 and review_comment_message IS NOT NULL),
uses the Google Generative AI (Gemini) API to classify each review into root cause categories,
saves the classified reviews to `data/ai_classified_reviews.csv`, and displays category counts.
"""

import json
import logging
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import google.generativeai as genai
import pandas as pd
from dotenv import load_dotenv
from google.api_core.exceptions import GoogleAPIError, NotFound

load_dotenv()

# Set up logging and paths
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "olist_ecommerce.db"
OUTPUT_CSV_PATH = BASE_DIR / "data" / "ai_classified_reviews.csv"

# Configuration
API_KEY = os.getenv("GEMINI_API_KEY")
PRIMARY_MODEL = "gemini-1.5-flash"
FALLBACK_MODEL = "gemini-3.1-flash-lite"

VALID_CATEGORIES = [
    "Late Delivery",
    "Damaged Product",
    "Wrong Item",
    "Customer Service",
    "Other",
]


def clean_category(cat: str) -> str:
    """Normalize and match string to one of the exact valid categories."""
    if not isinstance(cat, str):
        return "Other"
    clean = re.sub(r"[*_`]", "", cat).strip()
    if clean in VALID_CATEGORIES:
        return clean
    for valid in VALID_CATEGORIES:
        if valid.lower() in clean.lower():
            return valid
    return "Other"


def fetch_negative_reviews(db_path: Path, limit: int = 50) -> pd.DataFrame:
    """Fetch negative reviews from SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")

    logger.info("Connecting to database: %s", db_path)
    conn = sqlite3.connect(str(db_path))
    query = f"""
        SELECT *
        FROM olist_order_reviews_dataset
        WHERE review_score <= 2
          AND review_comment_message IS NOT NULL
        LIMIT {limit}
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    logger.info("Fetched %d negative reviews.", len(df))
    return df


def initialize_gemini():
    """Configure genai with API key from environment and select active model."""
    api_key = os.getenv("GEMINI_API_KEY") or API_KEY
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set. "
            "Copy .env.example to .env and add your Google Gemini API key."
        )
    logger.info("Configuring google.generativeai from GEMINI_API_KEY...")
    genai.configure(api_key=api_key, transport="rest")

    # Test primary model requested (gemini-1.5-flash)
    logger.info("Initializing primary model: %s", PRIMARY_MODEL)
    try:
        model = genai.GenerativeModel(PRIMARY_MODEL)
        # Probe model to verify availability
        model.generate_content("ping")
        logger.info("Successfully connected to %s", PRIMARY_MODEL)
        return model, PRIMARY_MODEL
    except (NotFound, GoogleAPIError) as e:
        logger.warning(
            "Primary model '%s' unavailable (%s). Switching to fallback model '%s'.",
            PRIMARY_MODEL,
            e,
            FALLBACK_MODEL,
        )
        model = genai.GenerativeModel(FALLBACK_MODEL)
        logger.info("Successfully initialized fallback model: %s", FALLBACK_MODEL)
        return model, FALLBACK_MODEL


def classify_batch(model, reviews_batch: list[tuple[int, str]]) -> dict[int, str]:
    """Classify a batch of reviews using Gemini structured JSON prompt."""
    reviews_text = "\n".join(
        [f'{idx + 1}. [Review ID: {r_id}] "{msg}"' for idx, r_id, msg in reviews_batch]
    )
    prompt = f"""You are an expert e-commerce customer support classifier.
Analyze each customer review and classify its root cause into EXACTLY ONE of the following categories:
['Late Delivery', 'Damaged Product', 'Wrong Item', 'Customer Service', 'Other']

Guidelines:
- 'Late Delivery': Delay, order not arrived, late shipping, delayed delivery time.
- 'Damaged Product': Broken, defective, scratched, poor physical condition upon arrival.
- 'Wrong Item': Different product received, wrong size/color/specification ("comprou gato por lebre", etc.).
- 'Customer Service': Unhelpful support, no response, cancellation problems, rude treatment.
- 'Other': General dissatisfaction, price complaint, ambiguous or generic negative review (e.g. "Péssimo").

Respond ONLY with a valid JSON array of objects.
Each object must have:
- "index": integer matching the review number (1, 2, ...)
- "category": EXACT category name from the allowed list above.

Reviews to classify:
{reviews_text}
"""
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()

        data = json.loads(text)
        results = {}
        for item in data:
            item_idx = int(item["index"]) - 1
            results[item_idx] = clean_category(item.get("category", "Other"))
        return results
    except Exception as e:
        logger.warning("Batch classification failed with error: %s. Falling back to single-item classification.", e)
        return {}


def classify_single(model, review_text: str) -> str:
    """Classify a single review text as fallback."""
    prompt = f"""Classify the customer review into EXACTLY ONE category from this list:
['Late Delivery', 'Damaged Product', 'Wrong Item', 'Customer Service', 'Other'].
Respond with ONLY the exact category name and nothing else.

Review: {review_text}
Category:"""
    for attempt in range(3):
        try:
            response = model.generate_content(prompt)
            return clean_category(response.text.strip())
        except Exception as e:
            time.sleep(1.0 * (attempt + 1))
    return "Other"


def classify_reviews(df: pd.DataFrame, model, batch_size: int = 25) -> pd.DataFrame:
    """Iterate through reviews, prompt Gemini, and populate ai_root_cause column."""
    logger.info("Beginning classification of %d reviews (batch size: %d)...", len(df), batch_size)
    results = {}

    total_batches = (len(df) + batch_size - 1) // batch_size
    for b_idx in range(total_batches):
        start = b_idx * batch_size
        end = min(start + batch_size, len(df))
        batch_slice = df.iloc[start:end]

        batch_items = [
            (start + i, row["review_id"], row["review_comment_message"])
            for i, (_, row) in enumerate(batch_slice.iterrows())
        ]

        logger.info("Processing Batch %d/%d (reviews %d to %d)...", b_idx + 1, total_batches, start + 1, end)
        batch_results = classify_batch(model, batch_items)

        # Verify all reviews in the batch were classified; fill missing individually
        for global_idx, _, comment in batch_items:
            if global_idx in batch_results:
                results[global_idx] = batch_results[global_idx]
            else:
                logger.info("Classifying review #%d individually...", global_idx + 1)
                results[global_idx] = classify_single(model, comment)

    df["ai_root_cause"] = [results.get(i, "Other") for i in range(len(df))]
    return df


def main():
    print("=" * 70)
    print("Step 4: AI Review Root Cause Classification")
    print("=" * 70)

    # 1. Fetch negative reviews
    df = fetch_negative_reviews(DB_PATH, limit=50)

    # 2. Configure GenAI model
    model, active_model_name = initialize_gemini()
    print(f"Active GenAI Model: {active_model_name}\n")

    # 3. Classify reviews
    classified_df = classify_reviews(df, model, batch_size=25)

    # 4. Save to CSV
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    classified_df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")
    print(f"\n[SUCCESS] Saved classified reviews to: {OUTPUT_CSV_PATH}")

    # 5. Output category value counts
    print("\n" + "=" * 40)
    print("AI ROOT CAUSE CATEGORY VALUE COUNTS")
    print("=" * 40)
    counts = classified_df["ai_root_cause"].value_counts()
    print(counts.to_string())
    print("=" * 40)
    print(f"Total reviews classified: {len(classified_df)}\n")


if __name__ == "__main__":
    main()
