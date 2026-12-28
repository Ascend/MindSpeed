# How to Run an Operator

## Prerequisites

+ CANN
+ CANN-NNAL (Ascend Transformer Boost)
+ TorchNPU

## Compilation and Installation

### Environment Variable Settings

```shell
# Default path. Change it if necessary.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

#### Ascend Transformer Boost Usage

```shell
# Default path. Change it if necessary.
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### Header Files

+ Latest TorchNPU version
+ Latest CANN version

### Installation Scripts

```shell
python3 setup.py build
python3 setup.py bdist_wheel
pip3 install dist/*.whl --force-reinstall
```
