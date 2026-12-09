"""Add an impact burst to a Stim surface-code circuit and see what it does to the logical error rate.

    python examples/01_bursts_in_any_circuit.py

Needs: pip install "breakwater-qec[open]"
"""

import stim

from breakwater_qec.stim_burst import Burst, failure_rates

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_x",
    distance=5,
    rounds=20,
    after_clifford_depolarization=1e-3,
    before_measure_flip_probability=1e-3,
)

# A burst centred on the patch, 5 rounds in, decaying over 10 rounds and 2.5 coordinate units.
burst = Burst(x=5, y=5, onset=5, length=2.5, tau=10, p_depol=0.08, p_phase=0.08)
print("logical failure rate per shot:")
for name, rate in failure_rates(circuit, burst, shots=4000).items():
    print(f"  {name:>5}: {rate:.4f}")

# Hardening every qubit (protection_factor 0.1) removes the relaxation part but not the phase part.
hardened = Burst(**{**burst.__dict__, "protected": frozenset(circuit.get_final_qubit_coordinates())})
print(
    "with every qubit hardened:", {k: round(v, 4) for k, v in failure_rates(circuit, hardened, 4000).items()}
)

# A burst like those measured on strongly gap-engineered qubits: phase errors from a 2 MHz shift lasting
# about 1 ms. Stim's coordinates put neighbouring qubits 2 units apart; at a 1.15 mm pitch that is 0.575 mm
# per unit. The 50 ns idle time is an assumption about this circuit's schedule.
from breakwater_qec.burst_presets import to_burst

phase_burst = to_burst(
    "gap_engineered_phase_2025", cycle_time_s=1e-6, mm_per_unit=0.575, x=5, y=5, onset=2, idle_time_s=50e-9
)
print(
    "gap-engineered phase burst:",
    {k: round(v, 4) for k, v in failure_rates(circuit, phase_burst, 4000).items()},
)
