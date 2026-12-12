# Patch / Fork / Submodule / Commit

## 推荐
维护独立 SGLang Fork：
1. 从上游固定基线 `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1` 创建分支；
2. 直接修改 SGLang 源码和测试；
3. 提交 SGLang Commit；
4. MemT 固定依赖该 Fork Commit；
5. 分别提交 SGLang 和 MemT。

## 当前问题
MemT 中 `docx/patches/sglang-memt-integration.patch` 只是补丁文本。`.gitmodules` 的 submodule gitlink 指向原版上游 Commit 时，补丁不会自动进入 submodule 工作树。

## 若暂时用 Patch
- 放入正式 `inference/patches/`；
- 加入 manifest 和 SHA256；
- apply 脚本验证 base commit；
- CI 在应用 Patch 后运行 SGLang tests；
- 启动时检查 API/patch version；
- 不要同时维护互相不一致的 Fork 和 Patch 两个真相来源。

## 提交
SGLang Commit：原生代码 + 原生测试。
MemT Commit：依赖 SHA 更新 + 适配 + 插件 + MemT 测试 + 文档。
两个 Commit SHA 必须在最终报告中互相记录。
