"""Session-scoped matrix memory, hosted natively by SGLang.

There is one server and one session lifecycle: SGLang's ``SessionController``.
It decides *when* memory state is created, addressed, invalidated and released
(session open/close, request admission, publish). The packages beside this one
supply the state machinery that lifecycle drives:

* ``runtime``   — state pool, published/candidate slots, transactions, worker
  sessions, receipts and fences;
* ``protocol``  — the request/response envelope shared by server and client;
* ``client``    — a protocol client for tests and tools;
* ``_vendor``   — the Flash memory kernels the model adapters use.

``sglang.srt.models.memt`` holds the model implementations. Starting
``sglang.cli.launch_server`` on a memory model is the whole deployment: there is no
separate memory service to launch and no ``memt_sglang`` package to install.
"""
