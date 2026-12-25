# SCOPE 项目约定

- 本项目使用 Conda 环境 `/personal_fast_storage/miniconda3/envs/scope`。运行 Python 前使用 `conda activate /personal_fast_storage/miniconda3/envs/scope`，或直接调用该目录下的 `bin/python`。
- 二维追逃环境以 `SCOPE_二维追逃环境设计.md` 为准。训练、评估和可视化共用根目录的 `config.yaml`。遇到问题或设计未明确的事项，记录到 `Problem.md`。
- 无需进行 smoke 测试。其他必要检查不保存测试产物。建议设置 `PYTHONDONTWRITEBYTECODE=1`，临时输出使用自动清理的临时目录。
- 每轮修改结束后清理本轮产生的无用中间文件、缓存和测试产物，保留用户已有的文件、模型和实验记录。
