"""Minimum-weight matching with the background noise."""

import pymatching


def make_decoder(circuit):
    return pymatching.Matching.from_stim_circuit(circuit)
