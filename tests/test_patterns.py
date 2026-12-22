from pathlib import Path
import polars as pl
import pytest

from aml_dual_path.data.patterns import (
    CANONICAL_PATTERNS,
    NINE_LAUNDERING_BUCKETS,
    attach_pattern_buckets,
    parse_patterns_file,
    reconcile_pattern_counts,
)


SAMPLE_PATTERNS = """\
BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
2022/09/01 04:33,021174,800737690,020,80020C5B0,8630.40,Euro,8630.40,Euro,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - STACK
2022/09/02 12:36,0223,8000DD890,0040312,80F52D550,14153.46,Swiss Franc,14153.46,Swiss Franc,ACH,1
END LAUNDERING ATTEMPT - STACK

BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops
2022/09/03 10:20,0024856,8090E8EB0,0071,804ABCE90,637.10,US Dollar,637.10,US Dollar,ACH,1
END LAUNDERING ATTEMPT - CYCLE
"""


def test_parse_patterns_extracts_canonical_types_and_preserves_leading_zeros(tmp_path: Path):
    pfile = tmp_path / "sample_Patterns.txt"
    pfile.write_text(SAMPLE_PATTERNS, encoding="utf-8")

    df = parse_patterns_file(pfile)

    assert len(df) == 4
    assert set(df["pattern_type"].to_list()) == {"FAN-OUT", "STACK", "CYCLE"}
    assert df.filter(pl.col("pattern_type") == "FAN-OUT")["from_bank"].to_list() == [
        "021174",
        "021174",
    ]
    assert df.filter(pl.col("pattern_type") == "CYCLE")["to_bank"].to_list() == ["0071"]
    assert df["attempt_id"].n_unique() == 3


def test_parse_patterns_rejects_unknown_pattern_type(tmp_path: Path):
    pfile = tmp_path / "bad_Patterns.txt"
    pfile.write_text(
        "BEGIN LAUNDERING ATTEMPT - UNKNOWN-MOTIF\n"
        "2022/09/01 00:06,010,8001,012,8002,10.00,Euro,10.00,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - UNKNOWN-MOTIF\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown pattern type"):
        parse_patterns_file(pfile)


def test_attach_pattern_buckets_assigns_unassigned_and_reconciles(tmp_path: Path):
    pfile = tmp_path / "sample_Patterns.txt"
    pfile.write_text(SAMPLE_PATTERNS, encoding="utf-8")
    patterns_df = parse_patterns_file(pfile)

    tx_df = pl.DataFrame(
        {
            "timestamp_str": [
                "2022/09/01 00:06",  # FAN-OUT
                "2022/09/02 12:36",  # STACK
                "2022/09/04 11:00",  # illicit but not in patterns -> UNASSIGNED
                "2022/09/01 00:20",  # benign -> BENIGN
            ],
            "from_bank": ["021174", "0223", "010", "010"],
            "from_account": ["800737690", "8000DD890", "80000001", "8000EBD30"],
            "to_bank": ["012", "0040312", "011", "010"],
            "to_account": ["80011F990", "80F52D550", "80000002", "8000EBD30"],
            "amount_received": [2848.96, 14153.46, 500.00, 3697.34],
            "receiving_currency": ["Euro", "Swiss Franc", "US Dollar", "US Dollar"],
            "amount_paid": [2848.96, 14153.46, 500.00, 3697.34],
            "payment_currency": ["Euro", "Swiss Franc", "US Dollar", "US Dollar"],
            "payment_format": ["ACH", "ACH", "Cheque", "Reinvestment"],
            "is_laundering": [1, 1, 1, 0],
        }
    )

    labeled = attach_pattern_buckets(tx_df, patterns_df)

    assert labeled["pattern_bucket"].to_list() == ["FAN-OUT", "STACK", "UNASSIGNED", "BENIGN"]

    counts = reconcile_pattern_counts(labeled)
    assert set(counts.keys()) == set(NINE_LAUNDERING_BUCKETS)
    assert len(CANONICAL_PATTERNS) == 8
    assert len(NINE_LAUNDERING_BUCKETS) == 9
    assert sum(counts.values()) == 3
    assert counts["FAN-OUT"] == 1
    assert counts["STACK"] == 1
    assert counts["UNASSIGNED"] == 1
    assert counts["CYCLE"] == 0
