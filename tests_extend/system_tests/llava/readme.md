# 背景

作为一种能够处理和理解多种模态数据（如文本、图像、声音等）的人工智能模型，LLAVA系列多模态大模型具有强大的表现力和广泛的应用前景。Megatron官方仓早在060版本便发布llava大模型入口pretrain_vlm.py文件，Mindspeed也需不断做出适配。

## 操作步骤

按[安装指南](../../../docs/zh/user-guide/install_guide.md)准备 018 环境，将 `MindSpeed` 和 `Megatron-LM` 放在同一父目录。在 `Megatron-LM/pretrain_vlm.py` 的 `import torch` 之后、导入 Megatron 模块之前添加 `import megatron_adaptor`。然后从两个仓库的父目录执行：

```bash
cd Megatron-LM/
bash ../MindSpeed/tests_extend/system_tests/llava/pretrain_llava.sh
```
