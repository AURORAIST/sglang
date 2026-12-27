"""Session-scoped matrix memory, hosted natively by SGLang.

There is one server and one session lifecycle: SGLang's ``SessionController``.
It decides *when* memory state is created, addressed, invalidated and released
(session open/close, request admission, publish). The packages beside this one
supply the state machinery that lifecycle drives:

* ``runtime``   — state pool, published/candidate slots, transactions, worker
  sessions, receipts and fences;
* ``protocol``  — the request/response envelope shared by server and client;
* ``metrics``   — the Prometheus instruments the layers above emit through, a
  leaf that imports nothing;
* ``client``    — a protocol client for tests and tools;
* ``_vendor``   — the Flash memory kernels the model adapters use.

The resource and scheduling layers are ordered bottom-up, and each one only
imports the layers below it:

* ``ledger``  — what a decision costs: action prices, the transfer price and the
  per-session, per-tenant account;
* ``kv``      — the native session's KV rows and pressure reclaim;
* ``mem``     — tiered published state: GPU residency, DRAM copies, transfers;
* ``memkv``   — joint mem+KV scheduling facts: tenant service and victim ranking;
* ``scheduler`` — the algorithms: LRU, economic, and VDQ (order / admit /
  decode-versus-prefill);
* ``params``, ``adapters``, ``system`` — unified hyperparameters, the only
  SGLang-shaped reads, and the file that wires the whole flow together.

``sglang.srt.models.memt`` holds the model implementations. Starting
``sglang.cli.launch_server`` on a memory model is the whole deployment: there is no
separate memory service to launch and no ``memt_sglang`` package to install.
"""
