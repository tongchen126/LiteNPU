# Unit U0 Demo: Self-Contained MNIST INT8 QDQ ONNX Generator

This directory provides a zero-external-download 28x28 digit classifier trainer and static **INT8 QDQ ONNX** exporter so `LiteXNN` compiler, RTL simulation, and FPGA targets can be tested immediately without hunting for external models or datasets.

## Supported Demo Architectures

1. **`mlp`**: `Input[1,1,28,28] -> Flatten -> Gemm(784->64) -> Relu -> Gemm(64->10)`
2. **`cnn`**: `Input[1,1,28,28] -> Conv(1->8, 3x3) -> BatchNorm -> Relu -> MaxPool(2x2) -> Conv(8->16, 3x3) -> BatchNorm -> Relu -> MaxPool(2x2) -> Flatten -> Gemm(784->32) -> Relu -> Gemm(32->10)`

## Quick Run

```sh
# Generate CNN FP32 + Conv-BN-fused + INT8 QDQ ONNX + Golden .npz (writes to /tmp/opencode)
/root/conda_envs/litexR1/bin/python3 examples/mnist_int8/train_export.py \
  --arch cnn --output-dir /tmp/opencode/litexnn/mnist_cnn

# Generate MLP FP32 + INT8 QDQ ONNX + Golden .npz
/root/conda_envs/litexR1/bin/python3 examples/mnist_int8/train_export.py \
  --arch mlp --output-dir /tmp/opencode/litexnn/mnist_mlp

# Optional: Train on standard LeCun IDX MNIST files if present locally
/root/conda_envs/litexR1/bin/python3 examples/mnist_int8/train_export.py \
  --arch cnn --mnist-dir /path/to/mnist --output-dir /tmp/opencode/litexnn/mnist_idx
```

## Exported Files

- `mnist_<arch>_raw_fp32.onnx`: Raw trained FP32 ONNX graph (includes unfused `BatchNormalization` in `cnn`).
- `mnist_<arch>_fp32.onnx`: Pre-processed FP32 ONNX graph (`Conv+BN` fused, shapes inferred).
- `mnist_<arch>_int8_qdq.onnx`: Static PTQ INT8 QDQ ONNX graph (`QuantizeLinear` / `DequantizeLinear`, symmetric per-channel `INT8` weights).
- `mnist_<arch>_golden.npz`: Golden `inputs_fp32`, `labels_i64`, `logits_fp32`, `logits_qdq`, and `preds_qdq_u8`.
- `mnist_<arch>_report.json`: Accuracy, quantization drop, and top-1 agreement summary.
