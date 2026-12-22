"""Out-of-core DuckDB/Polars ingestion, leakage sanitization, and chronological 60/20/20 splitting."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import duckdb
import polars as pl

from aml_dual_path.data.patterns import (
    BENIGN_BUCKET,
    JOIN_KEYS,
    NINE_LAUNDERING_BUCKETS,
    UNASSIGNED_BUCKET,
    parse_patterns_file,
)

# Primary simulation window end timestamps (inclusive) per IBM AMLworld specification.
# Transactions occurring after these dates belong to the post-simulation laundering tail.
DATASET_CUTOFFS: dict[str, str] = {
    "HI-Small": "2022-09-10 23:59:59",
    "HI-Medium": "2022-09-16 23:59:59",
    "LI-Medium": "2022-09-16 23:59:59",
}


def validate_split_chronology(
    train: pl.DataFrame,
    val: pl.DataFrame,
    test: pl.DataFrame,
    ts_col: str = "timestamp_epoch",
) -> None:
    """Assert strict non-decreasing chronological ordering across train, val, and test splits."""
    if train.height == 0 or val.height == 0 or test.height == 0:
        raise ValueError("All splits (train, val, test) must be non-empty")

    train_max = int(train[ts_col].max())
    val_min = int(val[ts_col].min())
    val_max = int(val[ts_col].max())
    test_min = int(test[ts_col].min())

    if train_max > val_min:
        raise ValueError(
            f"Temporal leakage between train and val: max(train)={train_max} > min(val)={val_min}"
        )
    if val_max > test_min:
        raise ValueError(
            f"Temporal leakage between val and test: max(val)={val_max} > min(test)={test_min}"
        )


def validate_temporal_neighbor_cutoff(
    target_timestamps: Sequence[int],
    neighbor_timestamps: Sequence[Sequence[int]],
    delta_t_seconds: int = 0,
) -> None:
    """Verify batch-level temporal neighbor sampling invariant: nb_ts <= target_ts + delta_t."""
    if len(target_timestamps) != len(neighbor_timestamps):
        raise ValueError(
            f"Length mismatch: {len(target_timestamps)} targets vs {len(neighbor_timestamps)} neighbor lists"
        )
    if delta_t_seconds < 0:
        raise ValueError(f"delta_t_seconds must be non-negative, got {delta_t_seconds}")

    for idx, (t_ts, nbs) in enumerate(zip(target_timestamps, neighbor_timestamps, strict=False)):
        allowed_cutoff = int(t_ts) + int(delta_t_seconds)
        for nb_ts in nbs:
            if int(nb_ts) > allowed_cutoff:
                raise ValueError(
                    f"Temporal neighbor leakage at batch index {idx}: neighbor timestamp {nb_ts} "
                    f"exceeds allowed cutoff {allowed_cutoff} (target={t_ts}, delta_t={delta_t_seconds})"
                )


def build_sanitized_splits(
    dataset_name: str,
    csv_path: str | Path,
    patterns_path: str | Path,
    output_dir: str | Path,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    memory_limit: str = "10GB",
) -> dict:
    """Ingest raw IBM AML CSV + Patterns.txt, remove post-primary-window leakage, and write 60/20/20 Parquets.

    Uses DuckDB out-of-core execution so 32M-row datasets fit comfortably within 15 GB RAM.
    """
    if dataset_name not in DATASET_CUTOFFS:
        raise ValueError(
            f"Unknown dataset_name '{dataset_name}'. Expected one of {list(DATASET_CUTOFFS.keys())}"
        )
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError(f"Invalid split fractions: train_frac={train_frac}, val_frac={val_frac}")

    t0 = time.perf_counter()
    csv_path = Path(csv_path).resolve()
    patterns_path = Path(patterns_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cutoff_ts = DATASET_CUTOFFS[dataset_name]
    patterns_df = parse_patterns_file(patterns_path)
    patterns_dedup = patterns_df.select([*JOIN_KEYS, "pattern_type", "attempt_id"]).unique(
        subset=JOIN_KEYS, keep="first"
    )

    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
        con.execute("SET preserve_insertion_order=false")
        con.register("patterns_tbl", patterns_dedup.to_arrow())

        # Read raw CSV with explicit column mapping to handle duplicate 'Account' header
        # and preserve leading zeros on From Bank / To Bank.
        con.execute(
            f"""
            CREATE VIEW raw_tx AS
            SELECT
                column00 AS timestamp_str,
                strptime(column00, '%Y/%m/%d %H:%M') AS ts,
                CAST(epoch(strptime(column00, '%Y/%m/%d %H:%M')) AS BIGINT) AS timestamp_epoch,
                column01 AS from_bank,
                column02 AS from_account,
                column03 AS to_bank,
                column04 AS to_account,
                CAST(column05 AS DOUBLE) AS amount_received,
                CAST(ROUND(CAST(column05 AS DOUBLE) * 100.0) AS BIGINT) AS amount_received_cents,
                column06 AS receiving_currency,
                CAST(column07 AS DOUBLE) AS amount_paid,
                CAST(ROUND(CAST(column07 AS DOUBLE) * 100.0) AS BIGINT) AS amount_paid_cents,
                column08 AS payment_currency,
                column09 AS payment_format,
                CAST(column10 AS TINYINT) AS is_laundering
            FROM read_csv(
                '{csv_path.as_posix()}',
                header=false,
                skip=1,
                delim=',',
                all_varchar=true
            )
            """
        )

        # Pre-sanitization audit (raw counts + dropped post-window stats)
        raw_rows, raw_illicit, dropped_rows, dropped_illicit = con.execute(
            f"""
            SELECT
                COUNT(*)::BIGINT AS raw_rows,
                COALESCE(SUM(is_laundering), 0)::BIGINT AS raw_illicit,
                COALESCE(SUM(CASE WHEN ts > TIMESTAMP '{cutoff_ts}' THEN 1 ELSE 0 END), 0)::BIGINT AS dropped_rows,
                COALESCE(SUM(CASE WHEN ts > TIMESTAMP '{cutoff_ts}' THEN is_laundering ELSE 0 END), 0)::BIGINT AS dropped_illicit
            FROM raw_tx
            """
        ).fetchone()

        daily_raw = con.execute(
            """
            SELECT
                strftime(ts, '%Y-%m-%d') AS day,
                COUNT(*)::BIGINT AS total_tx,
                COALESCE(SUM(is_laundering), 0)::BIGINT AS illicit_tx
            FROM raw_tx
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()

        # Materialize leakage-sanitized, pattern-attached, strictly chronologically ordered table
        sanitized_parquet = output_dir / "_sanitized_sorted.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    ROW_NUMBER() OVER (
                        ORDER BY
                            r.timestamp_epoch ASC,
                            r.from_bank ASC,
                            r.from_account ASC,
                            r.to_bank ASC,
                            r.to_account ASC,
                            r.amount_received_cents ASC
                    ) - 1 AS tx_id,
                    r.timestamp_str,
                    r.timestamp_epoch,
                    r.from_bank,
                    r.from_account,
                    r.to_bank,
                    r.to_account,
                    r.amount_received,
                    r.receiving_currency,
                    r.amount_paid,
                    r.payment_currency,
                    r.payment_format,
                    r.is_laundering,
                    CASE
                        WHEN r.is_laundering = 0 THEN '{BENIGN_BUCKET}'
                        WHEN p.pattern_type IS NOT NULL THEN p.pattern_type
                        ELSE '{UNASSIGNED_BUCKET}'
                    END AS pattern_bucket,
                    CASE
                        WHEN r.is_laundering = 1 AND p.attempt_id IS NOT NULL THEN p.attempt_id
                        ELSE CAST(-1 AS INTEGER)
                    END AS attempt_id
                FROM raw_tx r
                LEFT JOIN patterns_tbl p
                  ON r.is_laundering = 1
                 AND r.timestamp_str = p.timestamp_str
                 AND r.from_bank = p.from_bank
                 AND r.from_account = p.from_account
                 AND r.to_bank = p.to_bank
                 AND r.to_account = p.to_account
                 AND r.amount_received_cents = p.amount_received_cents
                 AND r.receiving_currency = p.receiving_currency
                 AND r.amount_paid_cents = p.amount_paid_cents
                 AND r.payment_currency = p.payment_currency
                 AND r.payment_format = p.payment_format
                WHERE r.ts <= TIMESTAMP '{cutoff_ts}'
            ) TO '{sanitized_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        sanitized_rows, sanitized_illicit = con.execute(
            f"""
            SELECT COUNT(*)::BIGINT, COALESCE(SUM(is_laundering), 0)::BIGINT
            FROM read_parquet('{sanitized_parquet.as_posix()}')
            """
        ).fetchone()

        train_end = int(sanitized_rows * train_frac)
        val_end = int(sanitized_rows * (train_frac + val_frac))

        split_ranges = {
            "train": (0, train_end),
            "val": (train_end, val_end),
            "test": (val_end, sanitized_rows),
        }

        split_stats: dict[str, dict] = {}
        for split_name, (lo, hi) in split_ranges.items():
            split_path = output_dir / f"{split_name}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT *
                    FROM read_parquet('{sanitized_parquet.as_posix()}')
                    WHERE tx_id >= {lo} AND tx_id < {hi}
                ) TO '{split_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            n_rows, n_illicit, min_ts, max_ts, min_str, max_str = con.execute(
                f"""
                SELECT
                    COUNT(*)::BIGINT,
                    COALESCE(SUM(is_laundering), 0)::BIGINT,
                    MIN(timestamp_epoch)::BIGINT,
                    MAX(timestamp_epoch)::BIGINT,
                    MIN(timestamp_str),
                    MAX(timestamp_str)
                FROM read_parquet('{split_path.as_posix()}')
                """
            ).fetchone()

            bucket_rows = con.execute(
                f"""
                SELECT pattern_bucket, COUNT(*)::BIGINT
                FROM read_parquet('{split_path.as_posix()}')
                WHERE is_laundering = 1
                GROUP BY 1
                """
            ).fetchall()
            bucket_map = {b: 0 for b in NINE_LAUNDERING_BUCKETS}
            for b, cnt in bucket_rows:
                if b not in bucket_map:
                    raise ValueError(f"Unexpected pattern_bucket '{b}' in {split_name}")
                bucket_map[b] = int(cnt)
            if sum(bucket_map.values()) != int(n_illicit):
                raise ValueError(
                    f"Pattern reconciliation failed in {split_name}: "
                    f"{sum(bucket_map.values())} != {n_illicit}"
                )

            split_stats[split_name] = {
                "rows": int(n_rows),
                "illicit": int(n_illicit),
                "illicit_rate": float(n_illicit / n_rows) if n_rows > 0 else 0.0,
                "min_timestamp_epoch": int(min_ts),
                "max_timestamp_epoch": int(max_ts),
                "min_timestamp_str": min_str,
                "max_timestamp_str": max_str,
                "pattern_buckets": bucket_map,
            }

        # Verify strict chronological ordering across written splits
        if split_stats["train"]["max_timestamp_epoch"] > split_stats["val"]["min_timestamp_epoch"]:
            raise ValueError("Temporal leakage detected between train and val splits")
        if split_stats["val"]["max_timestamp_epoch"] > split_stats["test"]["min_timestamp_epoch"]:
            raise ValueError("Temporal leakage detected between val and test splits")

        # Audit Payment Format breakdown on sanitized dataset
        payment_format_rows = con.execute(
            f"""
            SELECT
                payment_format,
                COUNT(*)::BIGINT AS total_tx,
                COALESCE(SUM(is_laundering), 0)::BIGINT AS illicit_tx
            FROM read_parquet('{sanitized_parquet.as_posix()}')
            GROUP BY 1
            ORDER BY illicit_tx DESC, total_tx DESC
            """
        ).fetchall()

        unique_accounts = con.execute(
            f"""
            SELECT COUNT(DISTINCT acct)::BIGINT
            FROM (
                SELECT from_bank || ':' || from_account AS acct FROM read_parquet('{sanitized_parquet.as_posix()}')
                UNION
                SELECT to_bank || ':' || to_account AS acct FROM read_parquet('{sanitized_parquet.as_posix()}')
            )
            """
        ).fetchone()[0]

        # Clean up temporary combined parquet & duckdb spill dir
        sanitized_parquet.unlink(missing_ok=True)
    finally:
        con.close()
        if tmp_dir.exists():
            for f in tmp_dir.iterdir():
                f.unlink(missing_ok=True)
            tmp_dir.rmdir()

    overall_buckets = {
        b: sum(split_stats[s]["pattern_buckets"][b] for s in ("train", "val", "test"))
        for b in NINE_LAUNDERING_BUCKETS
    }
    if sum(overall_buckets.values()) != int(sanitized_illicit):
        raise ValueError("Overall 9-bucket reconciliation failed")

    elapsed = time.perf_counter() - t0
    report = {
        "dataset_name": dataset_name,
        "primary_window_cutoff": cutoff_ts,
        "raw_rows": int(raw_rows),
        "raw_illicit": int(raw_illicit),
        "dropped_post_window_rows": int(dropped_rows),
        "dropped_post_window_illicit": int(dropped_illicit),
        "dropped_post_window_illicit_rate": (
            float(dropped_illicit / dropped_rows) if dropped_rows > 0 else 0.0
        ),
        "sanitized_rows": int(sanitized_rows),
        "sanitized_illicit": int(sanitized_illicit),
        "sanitized_illicit_rate": (
            float(sanitized_illicit / sanitized_rows) if sanitized_rows > 0 else 0.0
        ),
        "unique_accounts_sanitized": int(unique_accounts),
        "pattern_file_total_edges": int(patterns_df.height),
        "pattern_file_unique_edges": int(patterns_dedup.height),
        "pattern_file_attempts": int(patterns_df["attempt_id"].n_unique())
        if patterns_df.height
        else 0,
        "overall_pattern_buckets": overall_buckets,
        "payment_format_audit": [
            {
                "payment_format": pf,
                "total_tx": int(tot),
                "illicit_tx": int(ill),
                "illicit_rate": float(ill / tot) if tot > 0 else 0.0,
                "share_of_illicit": float(ill / sanitized_illicit)
                if sanitized_illicit > 0
                else 0.0,
            }
            for pf, tot, ill in payment_format_rows
        ],
        "daily_raw_audit": [
            {
                "day": d,
                "total_tx": int(tot),
                "illicit_tx": int(ill),
                "illicit_rate": float(ill / tot) if tot > 0 else 0.0,
            }
            for d, tot, ill in daily_raw
        ],
        "splits": split_stats,
        "elapsed_seconds": round(elapsed, 2),
    }

    (output_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
