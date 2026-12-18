"""Cost calibration for one session of MemT state and one token of KV cache.

Two sources of truth, never mixed silently:

* ``geometry`` derives bytes from ``config.json`` -- exact, free, and only as
  good as the assumption that the engine allocates what the config implies;
* ``migration_profiler`` / ``prefill_profiler`` measure milliseconds on the
  serving GPU -- expensive, and the only source allowed to populate a cost
  model that a decision depends on.

``cost_model`` refuses to fit when the two disagree beyond a documented
tolerance, so a stale reference table cannot masquerade as a measurement.
"""
