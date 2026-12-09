# %% [markdown]
# # Breakwater quickstart
#
# Install with `pip install breakwater-qec` (add `[open]` for the Stim tasks at the end). Everything up to
# the last section runs without Stim, in a few seconds.
#
# Breakwater answers questions about burst errors (correlated errors from particle impacts and similar
# events) in quantum error correction. You give it a device and a noise model, ask a question, and get one
# result back: a table, a report that states its assumptions, a figure, and a bundle you can share and
# re-check.

# %%
import breakwater_qec as bw

# %% [markdown]
# ## 1. Which burst sizes can a layout survive?
#
# A distance-5 surface code at a 1.15 mm qubit pitch. A burst is modelled as erasing every qubit within a
# radius of its impact. `exposure` reports what share of impact points leave an uncorrectable erasure, and
# with `protect` which data qubits are worth hardening first.

# %%
device = bw.Device.surface_code(5)
result = bw.exposure(device, radius_mm=[2.0, 4.0, 6.0], protect=3)
print(result.to_csv())
print("harden first:", result.summary["protect_order"])

# %% [markdown]
# ## 2. What does that mean for a real computation?
#
# Google's 2024 repetition-code data show about six bursts in 5.5 hours. Suppose simulations found that one
# burst fails a computation 45 times in 100 on one layout and 20 times in 100 on another. `reliability`
# turns that into the chance that a one-hour computation survives, with intervals from those counts.

# %%
noise = bw.NoiseModel.preset("willow_repetition_2024")
rel = bw.reliability(
    noise,
    cycle_time_us=1.1,
    duration="1h",
    designs={"layout A": "45/100", "layout B": "20/100"},
    background=1e-10,
)
for row in rel.rows:
    print(
        f"{row['design']}: P(success) {row['p_success']:.2f} "
        f"({row['p_success_lo']:.2f} to {row['p_success_hi']:.2f})"
    )

# %% [markdown]
# ## 3. How much data would settle it?
#
# Shots per arm needed to resolve a failure-rate ratio of 2.2 between two layouts, at 80% power.

# %%
p = bw.plan(question="ratio", p_a=0.02, p_b=0.009)
print(p.rows[0]["shots_per_arm"], "shots per arm")

# %% [markdown]
# ## 4. Keep it, share it, check it
#
# `save` writes a bundle: the experiment file that reproduces the run, the table, a report with the
# assumptions and the Python to re-run it, provenance, and a certificate. `breakwater check DIR --recompute`
# re-runs the experiment and confirms the result is unchanged. The same experiment file runs from the
# command line with `breakwater run quickstart_reliability/experiment.json`.

# %%
out = rel.save("quickstart_reliability")
from breakwater_qec import certify  # noqa: E402

print(sorted(f.name for f in out.iterdir()))
print("certificate valid:", certify.verify(out, recompute=True)["valid"])
print(rel.python())

# %% [markdown]
# ## 5. With Stim: from a circuit to a failure probability
#
# `burst_failure` puts one burst on a Stim circuit and decodes each shot two ways: as if nothing happened
# (D0), and with the true burst's error model (F, a reference decoder; a better decoder can beat it). The
# extra failure one burst causes comes with its interval, and the result can be passed straight to
# `reliability` as a design. Skipped if Stim is not installed.

# %%
try:
    import stim
except ImportError:
    stim = None
if stim is not None:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=20,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    burst = bw.NoiseModel.custom(
        decay_time_s=10e-6, footprint_mm=1.5, rate_per_s=6 / (5.5 * 3600), p_depol=0.08
    )
    bf = bw.burst_failure(bw.Device.from_stim(circuit), burst, cycle_time_us=1.0, pitch_mm=1.15, shots=2000)
    row = bf.rows[0]
    print(
        f"one burst adds {row['net_failure']:.3f} ({row['net_lo']:.3f} to {row['net_hi']:.3f}) "
        "to the failure probability per shot"
    )
    print(bw.reliability(burst, cycle_time_us=1.0, duration="1h", designs={"this circuit": bf}).rows[0])

# %% [markdown]
# ## 6. Improve the layout
#
# `optimize` hardens the data qubits that most reduce the share of uncorrectable impacts, and can also
# rearrange qubit positions within a wiring limit. It optimizes a geometric score, so check the result
# with `burst_failure` before relying on it.

# %%
opt = bw.optimize(bw.Device.surface_code(5), radius_mm=4.0, budget=3)
print(
    f"uncorrectable area {opt.summary['area_before_mm2']:.1f} -> {opt.summary['area_after_mm2']:.1f} mm²,"
    f" hardening {opt.summary['harden']}"
)
