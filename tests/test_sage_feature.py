"""Tests for the sage2feature command."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from quantmsrescore.rescoring import cli

TESTS_DIR = Path(__file__).parent
IDPARQUET = (
    TESTS_DIR
    / "test_data"
    / "TMT_Erwinia_1uLSike_Top10HCD_isol2_45stepped_60min_01_comet.idparquet"
)
FEATURE_FILE = (
    TESTS_DIR
    / "test_data"
    / "tmt_erwinia_1ulsike_top10hcd_isol2_45stepped_60min_01_sage_ms2rescore.idxml.feature_names.tsv"
)

# from the feature file: one name per generator, plus one that must not be added
MS2PIP_FEATURE = "ionb_min_abs_diff_norm"
DEEPLC_FEATURE = "predicted_retention_time_best"
PSM_FILE_FEATURE = "SAGE:longest_y"


def extra_features(idparquet_dir):
    search_params = pd.read_parquet(Path(idparquet_dir) / "search_params.parquet")
    metavalues = search_params.iloc[0]["sp_metavalues"]
    for metavalue in metavalues:
        if metavalue["name"] == "extra_features":
            return set(str(metavalue["value"]).split(","))
    return set()


@pytest.mark.skipif(not IDPARQUET.exists(), reason="test data not present")
def test_add_sage_feature_merges_feature_names(tmp_path):
    """Regression test: reading extra_features used to raise IndexError.

    sp_metavalues is a list of metavalue dicts, but the command indexed it with a
    string, so every run died with `IndexError: only integers, slices ... are
    valid indices` before writing anything.
    """
    output_dir = tmp_path / "sage.idparquet"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "sage2feature",
            "--idparquet",
            str(IDPARQUET),
            "--output_dir",
            str(output_dir),
            "--feat_file",
            str(FEATURE_FILE),
        ],
    )

    assert result.exit_code == 0, result.output

    # all four tables are copied, not just the rewritten search parameters
    for table in ("psms", "proteins", "protein_groups", "search_params"):
        assert (output_dir / f"{table}.parquet").exists()

    features = extra_features(output_dir)
    assert MS2PIP_FEATURE in features
    assert DEEPLC_FEATURE in features
    # the file also lists features that come from the PSM file itself, which the
    # command must skip
    assert PSM_FILE_FEATURE not in features
    # names that were already there survive
    assert "COMET:IonFrac" in features


@pytest.mark.skipif(not IDPARQUET.exists(), reason="test data not present")
def test_add_sage_feature_is_idempotent(tmp_path):
    """A second pass over its own output must not duplicate or drop names."""
    first = tmp_path / "first.idparquet"
    second = tmp_path / "second.idparquet"

    runner = CliRunner()
    for source, target in ((IDPARQUET, first), (first, second)):
        result = runner.invoke(
            cli,
            [
                "sage2feature",
                "--idparquet",
                str(source),
                "--output_dir",
                str(target),
                "--feat_file",
                str(FEATURE_FILE),
            ],
        )
        assert result.exit_code == 0, result.output

    assert extra_features(first) == extra_features(second)


def test_add_sage_feature_rejects_missing_search_params(tmp_path):
    """A bundle without search_params.parquet is reported, not crashed on."""
    bundle = tmp_path / "broken.idparquet"
    bundle.mkdir()
    pq.write_table(pq.read_table(IDPARQUET / "psms.parquet"), bundle / "psms.parquet")

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "sage2feature",
            "--idparquet",
            str(bundle),
            "--output_dir",
            str(tmp_path / "out.idparquet"),
            "--feat_file",
            str(FEATURE_FILE),
        ],
    )

    assert result.exit_code != 0
    assert "search_params.parquet not found" in result.output
