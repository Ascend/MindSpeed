# 版本说明

## 关键特性

MindSpeed对HIF8、MXXFP832x32及MOEGrouped GEMM进行了调整。

## 版本配套说明

### 产品版本信息

<table>
  <tbody>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>产品名称</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>MindSpeed</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>产品版本</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>26.3.0</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>版本类型</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>Release版本</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>组件名称</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>MindSpeed Core</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>发布时间</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>2026年12月</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>维护周期</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>6个月</p></td>
    </tr>
  </tbody>
</table>

> [!NOTE]
>
> 有关MindSpeed的版本维护，具体请参见[分支维护策略](https://gitcode.com/Ascend/MindSpeed/tree/26.3.0_core_r0.18.0#%E5%88%86%E6%94%AF%E7%BB%B4%E6%8A%A4%E7%AD%96%E7%95%A5)。

### 相关产品版本配套说明

**表 1** MindSpeed Core软件版本配套表

|MindSpeed Core代码分支名称|CANN版本|TorchNPU版本|Python版本|PyTorch版本|MegatronAdaptor|TransformerEngineNPU|Triton-Ascend版本|
|--|--|--|--|--|--|--|--|
|26.3.0_core_r0.18.0|9.3.0|26.3.0|Python3.12|2.10.0|26.3.0_core_r0.18.0|26.3.0_release_v2.17|3.6.0.post3|
|26.2.0_core_r0.18.0|9.2.0|26.2.0|Python3.12|2.10.0|26.2.0_core_r0.18.0|26.2.0_release_v2.17|3.6.0|
|26.1.0_core_r0.12.1|9.1.0|26.1.0|Python3.10|2.7.1|/|/|/|
|26.0.0_core_r0.12.1|9.0.0|26.0.0|Python3.10|2.7.1|/|/|/|

> [!NOTE]
>
>- 用户可根据需要选择MindSpeed代码分支下载源码并进行安装。
>
>- Triton-Ascend版本与CANN版本强绑定，Triton-Ascend的使用应该与CANN版本一一对应，详见[Triton-Ascend兼容性](https://triton-ascend.readthedocs.io/zh-cn/latest/release_note.html#id13)。

## 版本兼容性说明

> [!NOTE]
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。

**表 2** MindSpeed Core与TorchNPU版本兼容

<table style="table-layout: fixed; width: 750px ; text-align:center">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">MindSpeed Core</th>
      <th colspan="5">TorchNPU版本</th>
    </tr>
    <tr>
      <th>7.3.0</th>
      <th>26.0.X</th>
      <th>26.1.X</th>
      <th>26.2.X</th>
      <th>26.3.X</th>      
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X_core_r0.12.1</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X_core_r0.12.1</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X_core_r0.18.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.X_core_r0.18.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

**表 3** MindSpeed Core与CANN版本兼容

<table style="table-layout: fixed; width: 750px ; text-align:center">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">MindSpeed Core</th>
      <th colspan="5">CANN版本</th>
    </tr>
    <tr>
      <th>8.5.0</th>
      <th>9.0.X</th>
      <th>9.1.X</th>
      <th>9.2.X</th>
      <th>9.3.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X_core_r0.12.1</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
        <tr>
      <td>26.1.X_core_r0.12.1</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X_core_r0.18.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.X_core_r0.18.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>

  </tbody>
</table>

## 版本使用注意事项

无

## 更新说明

### 新增特性

无

### 删除特性

无

### 接口变更说明

- HiF8延迟缩放，不再支持--fp8-recipe hif8_delayed。请将训练脚本中的旧参数替换为--fp8-format hif8 --fp8-recipe delayed。
- MXFP8 32×32 二维量化不再支持--fp8-recipe mxfp8-32x32，请使用 --fp8-recipe mxfp8 --mxfp8-2d-quantization启用。
- MoE Grouped GEMM的权重布局与梯度累加融合独立配置。开启 --gmm-gradient-accumulation-fusion 不再自动启用打包权重，如需使用打包权重，请配置--te-gmm-mode performance。

### 已解决问题

- 修复get_batch阶段重复解析config导致性能下降的问题

### 遗留问题

无

## 升级影响

### 升级过程中对现行系统的影响

- 对业务的影响

    软件版本升级过程中会导致业务中断。

- 对网络通信的影响

    对通信无影响。

### 升级后对现行系统的影响

无

## 配套文档

|文档名称|内容简介|更新说明|
|--|--|--|
|《[MindSpeed快速入门](../zh/user-guide/quickstart.md)》|介绍基于MindSpeed实现Megatron-LM在昇腾设备上的高效运行。|-|
|《[MindSpeed软件安装](../zh/user-guide/install_guide.md)》|指导用户在NPU上基于PyTorch框架完成MindSpeed的安装，内容涵盖硬件与操作系统兼容性说明、驱动固件及CANN基础软件安装的完整安装流程，帮助用户快速搭建大模型分布式训练环境。|-|

## 病毒扫描及漏洞修补列表

### 病毒扫描结果

|防病毒软件名称|防病毒软件版本|病毒库版本|扫描时间|扫描结果|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-12-17 08:00:00.0|2026-12-18|无病毒，无恶意|
|Kaspersky|12.0.0.6672|2026-12-18 10:05:00|2026-12-18|无病毒，无恶意|
|Bitdefender|7.5.1.200224|7.101721|2026-12-18|无病毒，无恶意|

### 漏洞修补列表

无

## 修订记录

|文档版本|发布日期|修改说明|
|--|--|--|
|01|2026-12-30|第一次正式发布|
