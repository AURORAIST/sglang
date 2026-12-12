# Memory Plugin Spec

## 目标
替换 Read/Update/Fusion 不修改 SGLang SessionController、Req、Scheduler、ForwardBatch，也不修改 MemT WorkerSessions Transaction 生命周期。

## 职责
- Model Adapter：模型特定层位置、Projection、shape/dtype、输出注入、依赖声明。
- State Schema：allocation spec、copy、clear、export/import。
- Read Strategy：读取算法。
- Update Strategy：更新算法。
- Fusion Strategy：融合方式。
- Fused Strategy：允许融合 Kernel。
- MemoryRuntime：Forward 调度。
- WorkerSessions：事务所有权。
- StatePool：物理存储。

## 建议接口
```python
class MemoryStateSchema:
    def allocation_spec(self, config): ...
    def copy_state(self, src, dst): ...
    def clear_state(self, state): ...
    def export_state(self, state): ...
    def import_state(self, state, snapshot): ...

class MemoryReadStrategy:
    def prepare(self, context, projected_inputs): ...
    def execute(self, context, state, metadata): ...

class MemoryUpdateStrategy:
    def prepare(self, context, projected_inputs): ...
    def execute(self, context, state, metadata): ...

class MemoryFusionStrategy:
    def fuse(self, hidden, memory_output, context): ...

class MemoryModelAdapter:
    def bind_layers(self, model): ...
    def project_inputs(self, layer, hidden): ...
    def inject_output(self, layer, hidden, memory_output): ...
    def memory_state_dependencies(self): ...
```

允许 Fused Strategy 保留 `packed()` 等优化，不得为了接口整洁增加不必要的 kernel launch。

## 配置
配置示意：
```yaml
memory:
  method: gdn2
  state_schema: gdn_recurrent
  read: gdn2_read
  update: gdn2_update
  fusion: residual_add
  model_adapter: qwen_gdn
```
启动时校验 dtype/shape/device/layer binding、query-slot、checkpoint、chunk update、CUDA Graph 能力。

## 约束
插件不得创建/关闭 Session、分配/释放 Transaction Slot、publish/abort、决定 Receipt APPLIED。当前 GDN 为默认实现；Read/Update/Fusion 独立替换必须有兼容性校验。
