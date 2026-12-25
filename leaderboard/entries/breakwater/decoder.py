"""Breakwater with no settings: it is not told what the bursts are like."""

import breakwater_qec as bw


def make_decoder(circuit):
    return bw.BurstAwareDecoder(circuit)
