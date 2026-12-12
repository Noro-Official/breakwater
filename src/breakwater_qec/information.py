"""What a decoder knows, as a type, and what it would take to run it on hardware.

Every result in Breakwater carries the information set of the decoder that produced it. A result from an
oracle decoder (one that is handed the realised impact event) can never be labelled deployable, whatever
the analysis code does with it afterwards.

Two questions are kept apart:

1. Is the information obtainable on a device at all? `deployable` (kept under that name, because frozen
   results use it) means exactly this: the decoder uses no oracle information.
2. Can it run where it would be used? `deployment` says when the decoder works: `SIMULATION_ONLY` (oracles),
   `END_OF_SHOT` (all of a shot's syndrome is available, as in offline or batch decoding), or `STREAMING`
   (round by round, as a live decoder must). `requires` lists what deployment needs beyond the syndrome:
   a witness sensor, its record arriving before the decoding deadline, or a burst template chosen at
   design time. Breakwater measures neither latency nor throughput of these decoders on real control
   hardware; an `END_OF_SHOT` decoder is not shown to meet a real-time budget.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class InformationSet(enum.Enum):
    """The four levels of decoder information, from least to most."""

    BACKGROUND = "background"  # syndrome + the burst-free noise model
    ESTIMATED_EVENT = "estimated_event"  # syndrome + an event estimated from the syndrome itself
    WITNESS = "witness"  # syndrome + a physical witness record, available after a latency
    ORACLE = "oracle"  # syndrome + the realised event (a simulation-only interface)

    @property
    def deployable(self) -> bool:
        return self is not InformationSet.ORACLE


class Deployment(enum.Enum):
    SIMULATION_ONLY = "simulation_only"  # needs the realised event: never runs on hardware
    END_OF_SHOT = "end_of_shot"  # needs the whole shot's syndrome (offline, batch or post-selected use)
    STREAMING = "streaming"  # works round by round; real-time if fast enough (not measured here)


WITNESS_REQUIRES = (
    "a witness sensor that records impacts",
    "the witness record available before the decoding deadline (sensor and link latency)",
)


@dataclass(frozen=True)
class DecoderSpec:
    """A decoder's identity: its name, its information set and whether it uses correlated matching."""

    name: str
    information: InformationSet
    correlated: bool
    description: str = ""
    timing: Deployment = Deployment.END_OF_SHOT
    requires: tuple[str, ...] = ()

    @property
    def deployable(self) -> bool:
        """Uses no oracle information (obtainable on a device). Not a claim about latency: see deployment."""
        return self.information.deployable

    @property
    def deployment(self) -> Deployment:
        return Deployment.SIMULATION_ONLY if not self.deployable else self.timing

    @property
    def requirements(self) -> tuple[str, ...]:
        extra = WITNESS_REQUIRES if self.information is InformationSet.WITNESS else ()
        return tuple(dict.fromkeys(self.requires + extra))

    @property
    def label(self) -> str:
        """Name with an oracle marker, for tables and plots."""
        return self.name if self.deployable else f"{self.name} [oracle]"


# The four decoders of PACER's frozen simulation core (`p1core.py`, 29 October 2026).
PACER_DECODERS: dict[str, DecoderSpec] = {
    "D0": DecoderSpec("D0", InformationSet.BACKGROUND, False, "background-only MWPM"),
    "D0C": DecoderSpec("D0C", InformationSet.BACKGROUND, True, "background-only correlated MWPM"),
    "F": DecoderSpec("F", InformationSet.ORACLE, False, "MWPM weighted by the realised event"),
    "FC": DecoderSpec("FC", InformationSet.ORACLE, True, "correlated MWPM weighted by the realised event"),
    # d = 13 population decoder study (v1.1, 14 November 2026): FC on the event DEM after complementing
    # probabilities >= 1/2 and clipping at 1/2 - 1e-6, so that correlated reweighting stays well defined.
    "FC_comp": DecoderSpec(
        "FC_comp",
        InformationSet.ORACLE,
        True,
        "correlated MWPM on the complemented, clipped realised-event DEM",
    ),
}


# Open-model decoders (breakwater_qec.open_model.decoders).
OPEN_MODEL_DECODERS: dict[str, DecoderSpec] = {
    "E": DecoderSpec(
        "E",
        InformationSet.ESTIMATED_EVENT,
        False,
        "MWPM weighted by a burst estimated from the syndrome (likelihood ratio over a candidate grid)",
        timing=Deployment.END_OF_SHOT,
        requires=(
            "a burst template chosen or fitted at design time",
            "the whole shot's syndrome before decoding (a streaming version would need the "
            "round-by-round detector of burst_fit.StreamingBurstDetector)",
        ),
    ),
    # Same decoder as E (same candidates, scores and threshold); Fusion Blossom does the matching with the
    # chosen burst's weights sent alongside the syndrome (breakwater_qec.fusion_decoding).
    "E_fusion": DecoderSpec(
        "E_fusion",
        InformationSet.ESTIMATED_EVENT,
        False,
        "decoder E with Fusion Blossom matching on per-shot dynamic weights",
        timing=Deployment.END_OF_SHOT,
        requires=(
            "a burst template chosen or fitted at design time",
            "the whole shot's syndrome before decoding",
            "the fusion-blossom package",
        ),
    ),
}


def decoder(name: str) -> DecoderSpec:
    """Looks up a registered decoder; unknown names are an error, never silently deployable."""
    try:
        return PACER_DECODERS[name] if name in PACER_DECODERS else OPEN_MODEL_DECODERS[name]
    except KeyError:
        raise KeyError(f"unregistered decoder {name!r}; register it with its information set first") from None
