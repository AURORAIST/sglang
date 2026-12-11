"""Session-scoped matrix memory hosted natively by SGLang.

SGLang owns *when* memory state is created, addressed, invalidated and
released (session open/close, request admission, publish). MemT owns the state
itself: the pool, published/candidate slots, transactions and receipts.

The dependency is one-way and read-only. Importing this package never imports
MemT; ``allocation`` and ``control`` do it lazily, and only through the public
entry points listed in DESIGN_V3_SGLANG_NATIVE.md section 8.
"""
