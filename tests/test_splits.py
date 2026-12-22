from pathlib import Path

import polars as pl
import pytest

from aml_dual_path.data.splits import (
    DATASET_CUTOFFS,
    build_sanitized_splits,
    validate_split_chronology,
    validate_temporal_neighbor_cutoff,
)


def _write_mock_csv(path: Path, rows: list[str]) -> None:
    header = (
        "Timestamp,From Bank,Account,To Bank,Account,"
        "Amount Received,Receiving Currency,Amount Paid,Payment Currency,"
        "Payment Format,Is Laundering\n"
    )
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


def test_build_sanitized_splits_filters_post_window_and_splits_60_20_20(tmp_path: Path):
    csv_path = tmp_path / "HI-Small_Trans.csv"
    patterns_path = tmp_path / "HI-Small_Patterns.txt"
    out_dir = tmp_path / "out"

    # 10 rows inside primary window (<= 2022/09/10) + 2 rows after primary window (2022/09/11)
    # Deliberately unsorted in CSV to verify chronological sorting before 60/20/20 split!
    rows = [
        "2022/09/11 08:00,010,A99,011,B99,999.00,US Dollar,999.00,US Dollar,ACH,1",
        "2022/09/10 23:59,010,A10,011,B10,100.00,US Dollar,100.00,US Dollar,ACH,1",
        "2022/09/01 00:01,001,A01,002,B01,10.00,US Dollar,10.00,US Dollar,Cheque,0",
        "2022/09/02 01:00,001,A02,002,B02,20.00,US Dollar,20.00,US Dollar,Cheque,0",
        "2022/09/03 02:00,001,A03,002,B03,30.00,US Dollar,30.00,US Dollar,ACH,1",
        "2022/09/04 03:00,001,A04,002,B04,40.00,US Dollar,40.00,US Dollar,Credit Card,0",
        "2022/09/05 04:00,001,A05,002,B05,50.00,US Dollar,50.00,US Dollar,Cash,0",
        "2022/09/06 05:00,001,A06,002,B06,60.00,US Dollar,60.00,US Dollar,Wire,0",
        "2022/09/07 06:00,001,A07,002,B07,70.00,US Dollar,70.00,US Dollar,ACH,1",
        "2022/09/08 07:00,001,A08,002,B08,80.00,US Dollar,80.00,US Dollar,Cheque,0",
        "2022/09/09 08:00,001,A09,002,B09,90.00,US Dollar,90.00,US Dollar,Cheque,0",
        "2022/09/12 12:00,010,A98,011,B98,888.00,US Dollar,888.00,US Dollar,ACH,1",
    ]
    _write_mock_csv(csv_path, rows)

    patterns_path.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-IN\n"
        "2022/09/03 02:00,001,A03,002,B03,30.00,US Dollar,30.00,US Dollar,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-IN\n",
        encoding="utf-8",
    )

    report = build_sanitized_splits(
        dataset_name="HI-Small",
        csv_path=csv_path,
        patterns_path=patterns_path,
        output_dir=out_dir,
    )

    assert DATASET_CUTOFFS["HI-Small"] == "2022-09-10 23:59:59"
    assert DATASET_CUTOFFS["HI-Medium"] == "2022-09-16 23:59:59"
    assert DATASET_CUTOFFS["LI-Medium"] == "2022-09-16 23:59:59"

    assert report["raw_rows"] == 12
    assert report["dropped_post_window_rows"] == 2
    assert report["sanitized_rows"] == 10

    train = pl.read_parquet(out_dir / "train.parquet")
    val = pl.read_parquet(out_dir / "val.parquet")
    test = pl.read_parquet(out_dir / "test.parquet")

    assert len(train) == 6
    assert len(val) == 2
    assert len(test) == 2
    # Leading zeros preserved on duplicate-named Account/Bank columns
    assert train["from_bank"][0] == "001"
    assert train["from_account"][0] == "A01"
    assert train["to_account"][0] == "B01"
    # Pattern bucket attached and reconciled
    assert train.filter(pl.col("is_laundering") == 1)["pattern_bucket"].to_list() == ["FAN-IN"]
    assert test.filter(pl.col("is_laundering") == 1)["pattern_bucket"].to_list() == ["UNASSIGNED"]

    # Strict chronological ordering verified
    validate_split_chronology(train, val, test)


def test_validate_split_chronology_catches_leakage():
    train = pl.DataFrame({"timestamp_epoch": [100, 200, 500]})
    val = pl.DataFrame({"timestamp_epoch": [400, 600]})
    test = pl.DataFrame({"timestamp_epoch": [700, 800]})

    with pytest.raises(ValueError, match="Temporal leakage"):
        validate_split_chronology(train, val, test)


def test_validate_temporal_neighbor_cutoff_enforces_delta_t():
    # Causal Δt=0: neighbor timestamps must be <= target timestamp
    validate_temporal_neighbor_cutoff(
        target_timestamps=[1000, 2000],
        neighbor_timestamps=[[900, 1000], [1500, 2000]],
        delta_t_seconds=0,
    )

    # Future edge leaks under Δt=0
    with pytest.raises(ValueError, match="exceeds allowed cutoff"):
        validate_temporal_neighbor_cutoff(
            target_timestamps=[1000],
            neighbor_timestamps=[[900, 1001]],
            delta_t_seconds=0,
        )

    # Allowed under Δt=3600 (1h delayed retrospective window), rejected if > t + 3600
    validate_temporal_neighbor_cutoff(
        target_timestamps=[1000],
        neighbor_timestamps=[[900, 4600]],
        delta_t_seconds=3600,
    )
    with pytest.raises(ValueError, match="exceeds allowed cutoff"):
        validate_temporal_neighbor_cutoff(
            target_timestamps=[1000],
            neighbor_timestamps=[[900, 4601]],
            delta_t_seconds=3600,
        )
