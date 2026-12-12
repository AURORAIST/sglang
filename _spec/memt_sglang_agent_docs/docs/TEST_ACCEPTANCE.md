# 测试验收

## SGLang
- waiting streaming abort releases `_inflight`；
- pre-abort preserves existing slot；
- mid-abort no KV/Mamba leak；
- deferred close frees resources；
- lazy ping-pong buffer sentinel safe；
- radix disabled still supports StreamingSession；
- repeated release idempotent；
- normal non-streaming behavior unchanged。

## MemT
- create allocates Published；
- begin copies Published to Candidate；
- Query reads Published；
- Commit writes Candidate；
- same-session active request guard；
- advance only for complete successful Commit；
- failed Forward does not APPLIED；
- fence retires PreparedRequest；
- publish rejects active/incomplete transaction；
- abort preserves Published；
- reset/close idempotent；
- no slot reuse while GPU access pending。

## Integration
- retain_kv=False creates Memory but no StreamingSession；
- retain_kv=True creates Memory and native StreamingSession；
- retained Query continues native KV；
- Commit does not enter StreamingSession；
- native reset preserves MemT Memory；
- native reset failure blocks Publish；
- close releases Memory and native resources；
- abort/retract/retry semantics correct；
- real pinned SGLang tests, not only mocks。

## Plugin
- GDN numerical equivalence；
- fake Read/Update/Fusion can be selected through runtime config；
- replacing strategy does not change WorkerSessions/SGLang；
- incompatible schema rejected at startup；
- fused kernel remains fused。

## End-to-end
HF Checkpoint -> all Backbone weights -> all Memory weights -> ModelRunner/StatePool -> HTTP Ready -> Client Session -> Query -> Commit -> Publish -> Query observes new Memory.

No GPU means mark GPU tests NOT RUN. Never label mocks as GPU integration.
