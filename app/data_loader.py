"""
Data loading and preprocessing for the 20 Newsgroups dataset.

Design decisions on cleaning (justified inline):
- We use sklearn's built-in fetcher rather than the UCI download because it's
  more reliable, well-tested, and provides the same underlying data with
  convenient metadata access.
- The dataset is noisy — raw Usenet posts contain email headers, quoted replies,
  signatures, and boilerplate that harm embedding quality. Our cleaning pipeline
  strips these systematically.
"""
import re
import logging
from typing import List, Tuple

from sklearn.datasets import fetch_20newsgroups

from app.config import MIN_POST_LENGTH

logger = logging.getLogger(__name__)


def load_dataset() -> Tuple[List[str], List[str], List[int]]:
    """
    Load and preprocess the 20 Newsgroups dataset.

    Returns:
        Tuple of (cleaned_texts, newsgroup_labels, original_indices)
        where newsgroup_labels are the string category names.
    """
    logger.info("Fetching 20 Newsgroups dataset (all subsets)...")

    # Fetch both train and test splits to get the full ~20k corpus.
    # remove=() keeps headers/footers so we can strip them ourselves —
    # sklearn's built-in removal is too aggressive and sometimes strips
    # useful first lines of actual content.
    dataset = fetch_20newsgroups(
        subset="all",
        remove=(),
        shuffle=False,
    )

    raw_texts = dataset.data
    target_indices = dataset.target
    target_names = dataset.target_names

    logger.info(f"Loaded {len(raw_texts)} raw documents across {len(target_names)} categories")

    cleaned_texts = []
    labels = []
    original_indices = []

    for i, (text, target_idx) in enumerate(zip(raw_texts, target_indices)):
        cleaned = _clean_post(text)

        # Discard posts that are too short after cleaning.
        # These are typically empty posts, posts that were entirely headers,
        # or one-line replies like "Me too!" that carry no semantic value.
        if len(cleaned) < MIN_POST_LENGTH:
            continue

        cleaned_texts.append(cleaned)
        labels.append(target_names[target_idx])
        original_indices.append(i)

    logger.info(
        f"After cleaning: {len(cleaned_texts)} documents retained "
        f"({len(raw_texts) - len(cleaned_texts)} discarded)"
    )

    return cleaned_texts, labels, original_indices


def _clean_post(text: str) -> str:
    """
    Clean a single Usenet post.

    Cleaning rationale (each step justified):
    1. Strip email headers — these contain sender info, dates, and routing
       metadata that are not semantically relevant to the post content.
    2. Remove quoted text — lines starting with > or | are copies of previous
       posts in the thread. Including them would double-count content and
       bias embeddings toward popular/quoted passages.
    3. Remove email addresses — personally identifiable, not semantic content.
    4. Remove URLs — mostly broken 1990s links, add noise to embeddings.
    5. Remove signature blocks — boilerplate after "-- " delimiter.
    6. Collapse whitespace — normalise for consistent embedding input.
    """
    # Step 1: Strip email headers.
    # Headers end at the first blank line. Everything before is metadata
    # (From:, Subject:, Organization:, Lines:, NNTP-Posting-Host:, etc.)
    header_end = text.find("\n\n")
    if header_end != -1:
        text = text[header_end + 2:]

    # Step 2: Remove quoted reply lines.
    # Usenet convention: lines starting with > or | are quoted from the
    # parent post. These are duplicates and would bias our embeddings.
    lines = text.split("\n")
    lines = [
        line for line in lines
        if not line.strip().startswith(">")
        and not line.strip().startswith("|")
        and not line.strip().startswith(":")  # Some clients use : for quotes
    ]
    text = "\n".join(lines)

    # Step 3: Remove signature blocks.
    # Standard Usenet signature delimiter is "-- " on its own line.
    # Everything after it is personal boilerplate (name, org, witty quote).
    sig_marker = "\n-- \n"
    sig_idx = text.find(sig_marker)
    if sig_idx != -1:
        text = text[:sig_idx]

    # Step 4: Remove email addresses.
    # Pattern covers standard addr@domain.tld and (...) enclosed addresses.
    text = re.sub(r"\S+@\S+\.\S+", "", text)

    # Step 5: Remove URLs.
    # Covers http://, https://, ftp://, and common www. prefixed URLs.
    text = re.sub(r"https?://\S+|ftp://\S+|www\.\S+", "", text)

    # Step 6: Collapse excessive whitespace.
    # Multiple blank lines, leading/trailing spaces — normalise to single
    # spaces and newlines for cleaner embedding input.
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = text.strip()

    return text
