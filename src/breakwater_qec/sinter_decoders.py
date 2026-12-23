"""Breakwater's burst-aware decoder as a sinter decoder.

The short way, in Python or from sinter's command line:

    sinter.collect(tasks=tasks, decoders=["breakwater-burst-aware"], num_workers=4, max_shots=10_000,
                   custom_decoders=sinter_decoders.decoders())

    sinter collect --custom_decoders_module_function "breakwater_qec.sinter_decoders:decoders" \\
        --decoders breakwater-burst-aware ...

A task's error model should be the burst-free one: `sinter.Task(circuit=noisy, detector_error_model=quiet)`.
Left out, sinter passes the noisy circuit's own model, which tells every decoder about the burst.

sinter runs a decoder by name over many tasks and worker processes. This module wraps
`burst_decode.BurstAwareDecoder` (decoder E: it estimates the burst from each shot's syndrome, then matches
with it) as a `sinter.Decoder`, so it can sit next to "pymatching" in `sinter.collect`.

The accurate way, given the circuits and the kind of burst:

    import sinter
    from breakwater_qec import sinter_decoders
    from breakwater_qec.stim_burst import Burst, sinter_tasks

    template = Burst(x=0, y=0, onset=0, length=2.5, tau=10, p_depol=0.08)   # or burst_presets.to_burst(...)
    tasks = sinter_tasks(circuit, bursts, decoders=("D0", "E", "F"))
    stats = sinter.collect(
        tasks=tasks,
        decoders=["pymatching-correlated"],                              # D0 and F tasks
        custom_decoders=sinter_decoders.decoders(template, [circuit]),   # E tasks
        num_workers=4,
        max_shots=10_000,
    )

What E is given: the burst-free circuit and a burst template (decay time, footprint, strength). It is never
told where or when a burst happened, so it is deployable (`information.ESTIMATED_EVENT`). sinter hands a
decoder only a detector error model, so the decoder is told the burst-free circuits it may meet when it is
made, and recognises each task's circuit by the task's burst-free error model (which `sinter_tasks` passes
for E, as it does for D0). With a single circuit the error model is not needed.

Building E calibrates a switching threshold on simulated quiet shots and maps burst locations to
error-model edges, so the first task on each circuit in each worker takes seconds to minutes. Workers keep
the built decoder for later tasks on the same circuit.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .stim_burst import Burst

NAME = "breakwater-burst-aware"


def _key(dem) -> str:
    return hashlib.sha256(str(dem).encode()).hexdigest()


def quiet_dem(circuit):
    """The burst-free detector error model that `sinter_tasks` gives D0 and E tasks."""
    return circuit.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)


class CompiledBurstAware:
    """A built decoder E, in sinter's compiled-decoder interface (bit-packed in, bit-packed out)."""

    def __init__(self, decoder, num_detectors: int, num_observables: int):
        self.decoder = decoder
        self.num_detectors = num_detectors
        self.num_observables = num_observables

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        det = np.unpackbits(bit_packed_detection_event_data, axis=1, bitorder="little")[
            :, : self.num_detectors
        ]
        pred = np.asarray(self.decoder.decode_batch(det.astype(np.uint8)), dtype=np.uint8)
        return np.packbits(pred.reshape(len(det), self.num_observables), axis=1, bitorder="little")


class BurstAwareSinterDecoder:
    """Decoder E for sinter. `circuits` are the burst-free circuits of the tasks it will decode.

    Keyword options go to `BurstAwareDecoder` (for example `quiet_switch_rate`, `calibration_shots`,
    `onset_step`, `spacing`, `seed`, `correlated`, `decoder`). Correlated matching is the default, so
    compare it with sinter's "pymatching-correlated". The object holds circuits as text, so it pickles into sinter's worker
    processes.
    """

    def __init__(self, template: Burst | None = None, circuits: list | None = None, **options: Any):
        circuits = circuits or []
        self.template = template
        self.options = options
        self._texts = [str(c) for c in circuits]
        self._keys: dict[str, int] | None = None
        self._built: dict[int, Any] = {}
        self._from_dem: dict[str, Any] = {}

    def __getstate__(self):
        return {"template": self.template, "options": self.options, "_texts": self._texts}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._keys, self._built, self._from_dem = None, {}, {}

    def _circuit(self, i: int):
        import stim

        return stim.Circuit(self._texts[i])

    def _index(self, dem) -> int:
        if len(self._texts) == 1:
            return 0
        if self._keys is None:
            self._keys = {_key(quiet_dem(self._circuit(i))): i for i in range(len(self._texts))}
        k = _key(dem)
        if k not in self._keys:
            raise ValueError(
                f"{NAME}: the task's error model is not the burst-free model of any circuit this decoder "
                "was given; build E tasks with stim_burst.sinter_tasks(..., decoders=('E',)), which passes "
                "the burst-free model, and give the decoder those circuits"
            )
        return self._keys[k]

    def build(self, i: int):
        """The BurstAwareDecoder for circuit i (built once per process)."""
        if i not in self._built:
            from .drop_in import BurstAwareDecoder as Easy

            self._built[i] = Easy(self._circuit(i), burst=self.template, **self.options)
        return self._built[i]

    def compile_decoder_for_dem(self, *, dem) -> CompiledBurstAware:
        if not self._texts:  # no circuits given: work from the task's error model
            key = _key(dem)
            if key not in self._from_dem:
                from .drop_in import BurstAwareDecoder

                self._from_dem[key] = BurstAwareDecoder(dem, burst=self.template, **self.options)
            return CompiledBurstAware(self._from_dem[key], dem.num_detectors, dem.num_observables)
        i = self._index(dem)
        return CompiledBurstAware(self.build(i), dem.num_detectors, dem.num_observables)

    def decode_via_files(self, **kwargs):  # sinter's legacy interface; compile_decoder_for_dem is used
        raise NotImplementedError(f"{NAME} is used through compile_decoder_for_dem")


def decoders(
    template: Burst | None = None, circuits: list | None = None, name: str = NAME, **options: Any
) -> dict:
    """`custom_decoders` for sinter.collect, under the name "breakwater-burst-aware".

    With no arguments it needs no setup: it searches a range of bursts and works from each task's error
    model. Giving the kind of burst (`template`) and the burst-free `circuits` is more accurate."""
    return {name: BurstAwareSinterDecoder(template, circuits, **options)}
