
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer

from src.amor.data.acquisition.config import DATASET_SOURCES
from src.amor.data.acquisition.loader import stream_dataset


# =============================================================
# CONFIGURATION
# =============================================================

TARGET_TOKENS = 50_000_000

TOKENIZER_PATH = Path(
    "data/tokenizer/amor_tokenizer.json"
)

OUTPUT_DIR = Path(
    "data/raw/amor_50m"
)

OUTPUT_PATH = OUTPUT_DIR / "corpus.jsonl"

MANIFEST_PATH = OUTPUT_DIR / "manifest.json"


# =============================================================
# TOKEN BUDGET ALLOCATION
# =============================================================

def allocate_budgets(
    sources,
    total_tokens: int,
) -> dict[str, int]:

    if total_tokens <= 0:
        raise ValueError(
            "total_tokens must be greater than zero."
        )

    configured_total = sum(
        source.target_tokens
        for source in sources
    )

    if configured_total <= 0:
        raise ValueError(
            "Configured dataset targets must be positive."
        )

    raw_allocations = {
        source.name: (
            total_tokens
            * source.target_tokens
            / configured_total
        )
        for source in sources
    }

    budgets = {
        name: int(value)
        for name, value in raw_allocations.items()
    }

    remainder = (
        total_tokens - sum(budgets.values())
    )

    fractions = sorted(
        raw_allocations.items(),
        key=lambda item: (
            item[1] - int(item[1])
        ),
        reverse=True,
    )

    for index in range(remainder):
        budgets[fractions[index][0]] += 1

    return budgets


# =============================================================
# TOKEN COUNTING
# =============================================================

def count_tokens(
    tokenizer: Tokenizer,
    text: str,
) -> int:

    return len(
        tokenizer.encode(text).ids
    )


# =============================================================
# STREAM SOURCE DOCUMENTS
# =============================================================

def acquire_source(
    source,
    tokenizer: Tokenizer,
    target_tokens: int,
) -> Iterator[tuple[dict, int]]:

    actual_tokens = 0

    max_documents = max(
        1000,
        target_tokens // 10,
    )

    for record in stream_dataset(
        source,
        max_documents=max_documents,
    ):

        if not isinstance(record, dict):
            continue

        text = record.get("text")

        if not isinstance(text, str):
            continue

        text = text.strip()

        if not text:
            continue

        token_count = count_tokens(
            tokenizer,
            text,
        )

        if token_count <= 0:
            continue

        # Never exceed the source budget.
        if actual_tokens + token_count > target_tokens:
            continue

        record = dict(record)

        record["text"] = text
        record["token_count"] = token_count

        actual_tokens += token_count

        yield record, actual_tokens

        if actual_tokens >= target_tokens:
            break


# =============================================================
# MAIN ACQUISITION PIPELINE
# =============================================================

def main() -> None:

    print("=" * 65)
    print("AMOR 50M CORPUS ACQUISITION")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Validate tokenizer
    # ---------------------------------------------------------

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    vocab_size = tokenizer.get_vocab_size()

    print(f"Tokenizer vocabulary: {vocab_size:,}")
    print(f"Target tokens: {TARGET_TOKENS:,}")
    print()

    # ---------------------------------------------------------
    # 2. Allocate source budgets
    # ---------------------------------------------------------

    budgets = allocate_budgets(
        DATASET_SOURCES,
        TARGET_TOKENS,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_stats = []

    total_tokens = 0
    total_documents = 0

    # ---------------------------------------------------------
    # 3. Stream and write corpus
    # ---------------------------------------------------------

    print("[1/3] Acquiring datasets...")
    print()

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        for source in DATASET_SOURCES:

            target = budgets[source.name]

            source_tokens = 0
            source_documents = 0

            print(f"Acquiring: {source.name}")
            print(f"Target: {target:,} tokens")

            for record, running_tokens in acquire_source(
                source,
                tokenizer,
                target,
            ):

                output_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                source_tokens = running_tokens
                source_documents += 1

            total_tokens += source_tokens
            total_documents += source_documents

            source_stats.append(
                {
                    "dataset_name": source.name,
                    "dataset_id": source.dataset_id,
                    "config": source.config,
                    "split": source.split,
                    "target_tokens": target,
                    "actual_tokens": source_tokens,
                    "documents": source_documents,
                }
            )

            print(
                f"Documents acquired: {source_documents:,}"
            )

            print(
                f"Actual tokens: {source_tokens:,}"
            )

            print()

    # ---------------------------------------------------------
    # 4. Validate output
    # ---------------------------------------------------------

    print("[2/3] Validating corpus...")

    if not OUTPUT_PATH.exists():
        raise RuntimeError(
            "Corpus file was not created."
        )

    if total_documents == 0 or total_tokens == 0:
        raise RuntimeError(
            "Corpus acquisition produced no usable documents."
        )

    actual_file_documents = 0

    with OUTPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            if not isinstance(record.get("text"), str):
                raise ValueError(
                    f"Invalid text at line {line_number}"
                )

            actual_file_documents += 1

    if actual_file_documents != total_documents:
        raise RuntimeError(
            "Document count mismatch during validation."
        )

    # ---------------------------------------------------------
    # 5. Save manifest
    # ---------------------------------------------------------

    manifest = {
        "corpus_name": "AMOR-50M-corpus",
        "target_tokens": TARGET_TOKENS,
        "actual_tokens": total_tokens,
        "documents": total_documents,
        "tokenizer": {
            "path": str(TOKENIZER_PATH),
            "vocab_size": vocab_size,
        },
        "acquisition": {
            "streaming": True,
            "incremental_writing": True,
            "proportional_allocation": True,
        },
        "sources": source_stats,
    }

    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------

    print("[3/3] Acquisition complete!")
    print()

    print("=" * 65)
    print("AMOR 50M CORPUS SUMMARY")
    print("=" * 65)

    print(f"Target tokens:  {TARGET_TOKENS:,}")
    print(f"Actual tokens:  {total_tokens:,}")
    print(f"Documents:      {total_documents:,}")

    print(f"Corpus:         {OUTPUT_PATH}")
    print(f"Manifest:       {MANIFEST_PATH}")

    print("=" * 65)

    if total_tokens < TARGET_TOKENS * 0.95:
        print(
            "WARNING: Corpus is below 95% of target. "
            "Inspect source availability."
        )
    else:
        print("AMOR 50M CORPUS ACQUISITION PASSED")


if __name__ == "__main__":
    main()
