import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from quantmsrescore import predictors


class TestPredictorAvailability(TestCase):
    def test_deeplc_and_ms2pip_image(self):
        available = {"deeplc", "tensorflow", "ms2rescore", "ms2pip"}
        with patch.object(predictors, "find_spec", side_effect=lambda name: name if name in available else None):
            predictors.require_predictors("deeplc", "ms2pip")
            with self.assertRaisesRegex(predictors.PredictorUnavailable, "alphapeptdeep is not available"):
                predictors.require_predictors("ms2pip", "alphapeptdeep")

    def test_alphapeptdeep_image(self):
        available = {"peptdeep", "torch", "ms2pip"}
        with patch.object(predictors, "find_spec", side_effect=lambda name: name if name in available else None):
            predictors.require_predictors("alphapeptdeep")
            with self.assertRaisesRegex(predictors.PredictorUnavailable, "ms2pip is not available"):
                predictors.require_predictors("ms2pip")

    def test_explicit_cuda_request_never_falls_back(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.object(predictors, "find_spec", side_effect=lambda name: name), patch.dict(
            sys.modules, {"torch": torch}
        ):
            predictors.require_cuda("cpu")
            with self.assertRaisesRegex(predictors.PredictorUnavailable, "CUDA was requested"):
                predictors.require_cuda("cuda")
