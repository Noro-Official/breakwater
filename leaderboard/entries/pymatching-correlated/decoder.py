"""PyMatching's correlated matching with the background noise: the baseline to beat."""

import pymatching


class Correlated:
    def __init__(self, circuit):
        self.matching = pymatching.Matching.from_detector_error_model(
            circuit.detector_error_model(decompose_errors=True), enable_correlations=True
        )

    def decode_batch(self, events):
        return self.matching.decode_batch(events, enable_correlations=True)


def make_decoder(circuit):
    return Correlated(circuit)
