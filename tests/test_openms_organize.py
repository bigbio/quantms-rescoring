"""Tests for organize_psms_by_spectrum_id."""

from psm_utils import PSM, PSMList

from quantmsrescore.openms import organize_psms_by_spectrum_id


class FakePSM:
    """Only the attribute the helper reads."""

    def __init__(self, spectrum_id):
        self.spectrum_id = spectrum_id


def indices_for(result, spectrum_id):
    return [index for index, _ in result[spectrum_id]]


def test_plain_list_of_psms():
    """Regression test: a plain list used to raise AttributeError.

    ms2_fine_tune passes its calibration set as a list, and the helper read the
    index from `enumerated_psm_list.psm_list`, which only exists on a PSMList:
    `AttributeError: 'list' object has no attribute 'psm_list'`. Every
    --transfer_learning run died there.
    """
    psms = [FakePSM("a"), FakePSM("b"), FakePSM("a")]

    result = organize_psms_by_spectrum_id(psms)

    assert sorted(result) == ["a", "b"]
    assert indices_for(result, "a") == [0, 2]
    assert indices_for(result, "b") == [1]


def test_enumerated_tuples_keep_their_indices():
    """The other supported input: indices come from the tuples, not the position."""
    psms = [FakePSM("a"), FakePSM("b")]

    result = organize_psms_by_spectrum_id([(7, psms[0]), (9, psms[1])])

    assert indices_for(result, "a") == [7]
    assert indices_for(result, "b") == [9]


def test_psm_list_gives_positions():
    psms = PSMList(
        psm_list=[
            PSM(peptidoform="PEPTIDE", spectrum_id="s1", run="r", is_decoy=False, score=1.0),
            PSM(peptidoform="PEPTIDEK", spectrum_id="s2", run="r", is_decoy=False, score=1.0),
        ]
    )

    result = organize_psms_by_spectrum_id(psms)

    assert indices_for(result, "s1") == [0]
    assert indices_for(result, "s2") == [1]


def test_equal_psms_get_distinct_indices():
    """Two identical PSMs used to collapse onto the first index."""
    psms = [FakePSM("a"), FakePSM("a")]

    result = organize_psms_by_spectrum_id(psms)

    assert indices_for(result, "a") == [0, 1]
