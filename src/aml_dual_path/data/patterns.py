"""Parser and 9-bucket reconciler for IBM AMLworld *_Patterns.txt files."""

from __future__ import annotations

from pathlib import Path
import polars as pl

CANONICAL_PATTERNS: tuple[str, ...] = (
    "FAN-IN",
    "FAN-OUT",
    "CYCLE",
    "SCATTER-GATHER",
    "GATHER-SCATTER",
    "RANDOM",
    "BIPARTITE",
    "STACK",
)
UNASSIGNED_BUCKET = "UNASSIGNED"
BENIGN_BUCKET = "BENIGN"
NINE_LAUNDERING_BUCKETS: tuple[str, ...] = CANONICAL_PATTERNS + (UNASSIGNED_BUCKET,)

PATTERN_SCHEMA = {
    "attempt_id": pl.Int32,
    "pattern_type": pl.Utf8,
    "attempt_detail": pl.Utf8,
    "timestamp_str": pl.Utf8,
    "from_bank": pl.Utf8,
    "from_account": pl.Utf8,
    "to_bank": pl.Utf8,
    "to_account": pl.Utf8,
    "amount_received": pl.Float64,
    "amount_received_cents": pl.Int64,
    "receiving_currency": pl.Utf8,
    "amount_paid": pl.Float64,
    "amount_paid_cents": pl.Int64,
    "payment_currency": pl.Utf8,
    "payment_format": pl.Utf8,
    "is_laundering": pl.Int8,
}

JOIN_KEYS: list[str] = [
    "timestamp_str",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received_cents",
    "receiving_currency",
    "amount_paid_cents",
    "payment_currency",
    "payment_format",
]


def _to_cents(val: str) -> int:
    return int(round(float(val) * 100.0))


def parse_patterns_file(path: str | Path) -> pl.DataFrame:
    """Parse an IBM AMLworld *_Patterns.txt file into a structured Polars DataFrame.

    Raises:
        ValueError: If an unknown laundering pattern header or malformed block is encountered.
    """
    path = Path(path)
    rows: list[dict] = []
    current_type: str | None = None
    current_detail = ""
    attempt_id = -1

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("BEGIN LAUNDERING ATTEMPT - "):
                if current_type is not None:
                    raise ValueError(
                        f"Nested BEGIN block at {path}:{line_no} while inside {current_type}"
                    )
                rest = line[len("BEGIN LAUNDERING ATTEMPT - ") :]
                if ":" in rest:
                    p_type, detail = rest.split(":", 1)
                    p_type = p_type.strip()
                    detail = detail.strip()
                else:
                    p_type = rest.strip()
                    detail = ""

                if p_type not in CANONICAL_PATTERNS:
                    raise ValueError(
                        f"Unknown pattern type '{p_type}' at {path}:{line_no}. "
                        f"Expected one of {CANONICAL_PATTERNS}"
                    )
                attempt_id += 1
                current_type = p_type
                current_detail = detail
                continue

            if line.startswith("END LAUNDERING ATTEMPT"):
                current_type = None
                current_detail = ""
                continue

            if current_type is None:
                raise ValueError(
                    f"Unexpected transaction line outside laundering block at {path}:{line_no}"
                )

            parts = line.split(",")
            if len(parts) != 11:
                raise ValueError(
                    f"Expected 11 comma-separated fields at {path}:{line_no}, got {len(parts)}"
                )

            amt_recv = float(parts[5])
            amt_paid = float(parts[7])
            rows.append(
                {
                    "attempt_id": attempt_id,
                    "pattern_type": current_type,
                    "attempt_detail": current_detail,
                    "timestamp_str": parts[0],
                    "from_bank": parts[1],
                    "from_account": parts[2],
                    "to_bank": parts[3],
                    "to_account": parts[4],
                    "amount_received": amt_recv,
                    "amount_received_cents": _to_cents(parts[5]),
                    "receiving_currency": parts[6],
                    "amount_paid": amt_paid,
                    "amount_paid_cents": _to_cents(parts[7]),
                    "payment_currency": parts[8],
                    "payment_format": parts[9],
                    "is_laundering": int(parts[10]),
                }
            )

    if current_type is not None:
        raise ValueError(f"Unclosed BEGIN block for '{current_type}' at EOF in {path}")

    if not rows:
        return pl.DataFrame(schema=PATTERN_SCHEMA)

    return pl.DataFrame(rows, schema=PATTERN_SCHEMA)


def attach_pattern_buckets(
    tx_df: pl.DataFrame,
    patterns_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach canonical 9-bucket laundering labels (+ BENIGN) to a transaction DataFrame."""
    prepared = tx_df.with_columns(
        (pl.col("amount_received") * 100.0).round(0).cast(pl.Int64).alias("amount_received_cents"),
        (pl.col("amount_paid") * 100.0).round(0).cast(pl.Int64).alias("amount_paid_cents"),
    )

    dedup_patterns = (
        patterns_df.select(JOIN_KEYS + ["pattern_type", "attempt_id"])
        .unique(subset=JOIN_KEYS, keep="first")
    )

    joined = prepared.join(dedup_patterns, on=JOIN_KEYS, how="left")

    labeled = joined.with_columns(
        pl.when(pl.col("is_laundering") == 0)
        .then(pl.lit(BENIGN_BUCKET))
        .when(pl.col("pattern_type").is_not_null())
        .then(pl.col("pattern_type"))
        .otherwise(pl.lit(UNASSIGNED_BUCKET))
        .alias("pattern_bucket"),
        pl.when(pl.col("is_laundering") == 1)
        .then(pl.col("attempt_id").fill_null(-1))
        .otherwise(pl.lit(-1, dtype=pl.Int32))
        .alias("attempt_id"),
    ).drop(["amount_received_cents", "amount_paid_cents", "pattern_type"])

    return labeled


def reconcile_pattern_counts(df: pl.DataFrame) -> dict[str, int]:
    """Count illicit transactions across all 9 buckets and verify exact reconciliation."""
    illicit_df = df.filter(pl.col("is_laundering") == 1)
    benign_leaks = df.filter(
        (pl.col("is_laundering") == 0) & (pl.col("pattern_bucket") != BENIGN_BUCKET)
    ).height
    if benign_leaks > 0:
        raise ValueError(f"Found {benign_leaks} benign rows with non-BENIGN pattern_bucket")

    illicit_benign = illicit_df.filter(pl.col("pattern_bucket") == BENIGN_BUCKET).height
    if illicit_benign > 0:
        raise ValueError(f"Found {illicit_benign} illicit rows labeled BENIGN")

    grouped = (
        illicit_df.group_by("pattern_bucket")
        .len()
        .to_dict(as_series=False)
    )
    raw_counts = dict(zip(grouped["pattern_bucket"], grouped["len"]))

    unknown_buckets = set(raw_counts.keys()) - set(NINE_LAUNDERING_BUCKETS)
    if unknown_buckets:
        raise ValueError(f"Unexpected pattern buckets found: {unknown_buckets}")

    counts = {bucket: int(raw_counts.get(bucket, 0)) for bucket in NINE_LAUNDERING_BUCKETS}
    total_illicit = illicit_df.height
    if sum(counts.values()) != total_illicit:
        raise ValueError(
            f"Reconciliation failure: sum(buckets)={sum(counts.values())} != total_illicit={total_illicit}"
        )
    return counts
