"""Offline experiments that do not import sglang.

Three layers, each usable on its own:

* ``calibration`` predicts and then measures the cost of one memory operation
  (state bytes, KV bytes, HBM<->CPU transfer, prefill recompute);
* ``characterization`` asks whether private memory actually produces a
  different hidden state, layer by layer;
* ``simulator`` replays a real trace against a capacity model with pluggable
  eviction policies, so a fairness question can be answered without a GPU.

Nothing here reaches into the engine: the simulator's cost constants come from
``calibration``, which can be replaced by measurements on the serving hardware
without touching the simulation code.
"""

__all__ = ["calibration", "characterization", "simulator"]
