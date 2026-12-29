"""Regression tests for terminal modification name resolution in idparquet_reader.

OpenMS parquet modification positions carry only the site label (``N-term.0``,
``Protein N-term.0``, ``C-term.-1``, ...), not the residue. Some alphabase
modifications exist only in residue-specific terminal form
(``Gln->pyro-Glu@Q^Any_N-term``, ``Ammonia-loss@C^Any_N-term``), so dropping
the residue while building the ``mods`` column used to raise KeyError in
``MSRESCORE_FINE_TUNING`` while looking up modification masses.
"""

import numpy as np
import pytest

from alphabase.constants.modification import MOD_MASS
from quantmsrescore import idparquet_reader
from quantmsrescore.idparquet_reader import ParquetRescoringReader


def _mods(*entries):
    """Build the OpenMS parquet modification structure from (name, position) pairs."""
    return [
        {"name": name, "positions": [{"position": position, "scores": None}]}
        for name, position in entries
    ]


@pytest.fixture(autouse=True)
def _reset_warning_cache():
    idparquet_reader._WARNED_UNRESOLVED_TERMINAL_MODS.clear()
    yield


class TestResidueSpecificTerminalMods:
    def test_gln_pyro_glu_at_n_term_keeps_residue(self):
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods(("Gln->pyro-Glu", "N-term.0")), "QSTSQ"
        )
        assert mods == "Gln->pyro-Glu@Q^Any_N-term"
        assert sites == "0"
        assert mods in MOD_MASS

    @pytest.mark.parametrize(
        "mod_name,position,sequence,expected",
        [
            ("Ammonia-loss", "N-term.0", "CPEPTIDE", "Ammonia-loss@C^Any_N-term"),
            ("Glu->pyro-Glu", "N-term.0", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            (
                "Ammonia-loss",
                "Protein N-term.0",
                "SPEPTIDE",
                "Ammonia-loss@S^Protein_N-term",
            ),
            ("Met-loss", "Protein N-term.0", "MPEPTIDE", "Met-loss@M^Protein_N-term"),
            ("Met->Hse", "C-term.-1", "PEPTIDEM", "Met->Hse@M^Any_C-term"),
            (
                "Dehydrated",
                "Protein C-term.-1",
                "PEPTIDEQ",
                "Dehydrated@Q^Protein_C-term",
            ),
        ],
    )
    def test_residue_specific_key_is_resolved(self, mod_name, position, sequence, expected):
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods((mod_name, position)), sequence
        )
        assert mods == expected
        assert expected in MOD_MASS
        assert sites == ("0" if "N-term" in position else "-1")

    def test_residue_specific_any_key_is_fallback_for_protein_term(self):
        # Gln->pyro-Glu only exists as @Q^Any_N-term, but OpenMS may report a
        # protein N-term position for the same site.
        mods, _ = ParquetRescoringReader._extract_modifications(
            _mods(("Gln->pyro-Glu", "Protein N-term.0")), "QPEPTIDE"
        )
        assert mods == "Gln->pyro-Glu@Q^Any_N-term"

    def test_residue_specific_any_c_term_key_is_fallback_for_protein_term(self):
        mods, _ = ParquetRescoringReader._extract_modifications(
            _mods(("Met->Hse", "Protein C-term.-1")), "PEPTIDEM"
        )
        assert mods == "Met->Hse@M^Any_C-term"


class TestGenericTerminalMods:
    def test_any_n_term(self):
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods(("Acetyl", "N-term.0")), "MPEPTIDE"
        )
        assert mods == "Acetyl@Any_N-term"
        assert sites == "0"

    def test_protein_n_term_distinction_is_kept(self):
        mods, _ = ParquetRescoringReader._extract_modifications(
            _mods(("Acetyl", "Protein N-term.0")), "MPEPTIDE"
        )
        assert mods == "Acetyl@Protein_N-term"

    def test_any_c_term(self):
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods(("Amidated", "C-term.-1")), "PEPTIDEK"
        )
        assert mods == "Amidated@Any_C-term"
        assert sites == "-1"

    def test_protein_c_term_distinction_is_kept(self):
        mods, _ = ParquetRescoringReader._extract_modifications(
            _mods(("Amidated", "Protein C-term.-1")), "PEPTIDEK"
        )
        assert mods == "Amidated@Protein_C-term"


class TestNonTerminalAndMixedMods:
    def test_residue_modification_is_unchanged(self):
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods(("Oxidation", "M.3")), "PEMTIDE"
        )
        assert mods == "Oxidation@M"
        assert sites == "3"

    def test_multiple_modifications_and_sites(self):
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods(
                ("Gln->pyro-Glu", "N-term.0"),
                ("Oxidation", "M.4"),
                ("TMT6plex", "K.5"),
            ),
            "QSTMK",
        )
        assert mods == "Gln->pyro-Glu@Q^Any_N-term;Oxidation@M;TMT6plex@K"
        assert sites == "0;4;5"

    def test_pyarrow_ndarray_input(self):
        positions = np.empty(1, dtype=object)
        positions[0] = {"position": "N-term.0", "scores": None}
        modification = {"name": "Ammonia-loss", "positions": positions}
        modifications = np.empty(1, dtype=object)
        modifications[0] = modification

        mods, sites = ParquetRescoringReader._extract_modifications(
            modifications, "CPEPTIDE"
        )
        assert mods == "Ammonia-loss@C^Any_N-term"
        assert sites == "0"


class TestUnresolvedTerminalModifications:
    def test_missing_sequence_falls_back_to_generic_key_and_warns(self, caplog):
        with caplog.at_level("WARNING"):
            mods, sites = ParquetRescoringReader._extract_modifications(
                _mods(("Gln->pyro-Glu", "N-term.0"))
            )
        assert mods == "Gln->pyro-Glu@Any_N-term"
        assert sites == "0"
        assert "Gln->pyro-Glu" in caplog.text

    def test_unknown_protein_terminal_mod_falls_back_and_warns_only_once(self, caplog):
        modification = _mods(("NotAMod", "Protein N-term.0"))
        with caplog.at_level("WARNING"):
            first, _ = ParquetRescoringReader._extract_modifications(
                modification, "MPEPTIDE"
            )
            second, _ = ParquetRescoringReader._extract_modifications(
                modification, "APEPTIDE"
            )
        assert first == second == "NotAMod@Protein_N-term"
        warnings = [r for r in caplog.records if "NotAMod" in r.getMessage()]
        assert len(warnings) == 1

    def test_alphabase_unavailable_keeps_legacy_generic_names(self, monkeypatch):
        # Slim containers (DeepLC/MS2PIP) drop PeptDeep and therefore alphabase.
        monkeypatch.setattr(idparquet_reader, "_MOD_MASS", None)
        monkeypatch.setattr(idparquet_reader, "_MOD_MASS_IMPORT_FAILED", True)
        mods, sites = ParquetRescoringReader._extract_modifications(
            _mods(("TMT6plex", "N-term.0"), ("TMT6plex", "Protein N-term.0")),
            "SPEPTIDE",
        )
        assert mods == "TMT6plex@Any_N-term;TMT6plex@Any_N-term"
        assert sites == "0;0"


class TestExtractSequence:
    @pytest.mark.parametrize(
        "peptidoform,expected",
        [
            ("[UNIMOD:737]-PEPTIDE", "PEPTIDE"),
            ("PEPTIDE-[UNIMOD:35]", "PEPTIDE"),
            (".[Acetyl]PEPTIDE", "PEPTIDE"),
            ("[Gln->pyro-Glu]-PEPTIDE", "PEPTIDE"),
            ("(Acetyl)PEPTIDE", "PEPTIDE"),
            (None, None),
        ],
    )
    def test_extract_sequence(self, peptidoform, expected):
        assert ParquetRescoringReader._extract_sequence(peptidoform) == expected
