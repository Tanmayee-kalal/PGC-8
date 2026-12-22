# Experiment 8: Mixed Precision Training using FP32 and AMP

**Course:** Parallel and GPU Computing

## 1. Project Overview

This experiment explores mixed precision training on NVIDIA GPUs using PyTorch and CUDA.

It compares standard 32-bit floating-point (FP32) training with Automatic Mixed Precision (AMP), which uses lower-precision FP16 computations for suitable operations while maintaining numerical stability.

The experiment evaluates training time, GPU memory consumption, test accuracy and performance across different batch sizes.

## 2. Objectives

- Understand FP32 and FP16 precision formats.
- Implement standard FP32 neural network training.
- Implement Automatic Mixed Precision using PyTorch.
- Understand the use of `torch.autocast()` and `GradScaler`.
- Analyze GPU memory consumption.
- Compare training performance across different batch sizes.
- Measure speedup and memory savings.
- Evaluate numerical accuracy under mixed precision training.

## 3. Technologies Used

- **Python:** Programming language.
- **PyTorch:** Deep learning framework.
- **CUDA:** GPU acceleration.
- **FP32 and FP16:** Floating-point precision formats.
- **Automatic Mixed Precision (AMP):** Mixed precision computation.
- **NVIDIA GeForce RTX 5060 Ti:** GPU hardware.
- **Matplotlib:** Performance visualization.
- **Pandas / CSV:** Experimental results management.

## 4. Implementation Details

### A. GPU Environment Verification

The experiment verifies CUDA availability, GPU specifications, available VRAM and Tensor Core support.

### B. FP32 Training

Implements a convolutional neural network using standard 32-bit floating-point computations.

The model is trained on the CIFAR-10 dataset and evaluated based on execution time, GPU memory usage and test accuracy.

### C. Automatic Mixed Precision (AMP)

Uses PyTorch AMP to perform suitable operations in FP16 while retaining FP32 model weights.

The implementation uses:

- `torch.autocast()` for automatic precision selection.
- `torch.amp.GradScaler()` for gradient scaling.
- CUDA acceleration for neural network training.

### D. Batch Size Sweep

Both FP32 and AMP implementations are evaluated using batch sizes:

32, 64, 128, 256, 512, 1024, 2048 and 4096.

The experiment compares training time, GPU memory consumption and test accuracy for each configuration.

### E. Performance Comparison

The final comparison evaluates:

- Average epoch training time.
- Total training time.
- Peak GPU memory usage.
- Final test accuracy.
- AMP speedup.
- GPU memory savings.

## 5. Experimental Setup

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| CUDA Architecture | sm_120 |
| Dataset | CIFAR-10 |
| Training Samples | 50,000 |
| Testing Samples | 10,000 |
| Model | Convolutional Neural Network |
| Training Epochs | 5 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Precision Modes | FP32 and AMP |
| Batch Sizes | 32–4096 |

## 6. Performance Results

### A. FP32 vs AMP at Batch Size 128

| Metric | FP32 | AMP |
|---|---:|---:|
| Average Epoch Time | 6.25 s | 3.57 s |
| Total Training Time | 48.80 s | 32.39 s |
| Test Accuracy | 63.97% | 66.45% |
| Peak GPU Memory | 4958 MB | 2159 MB |

**Key observations:**

- AMP achieved approximately 1.75× faster average epoch execution.
- GPU memory consumption decreased by approximately 56.45%.
- Test accuracy improved by 2.48 percentage points in this run.

### B. Batch Size Performance Comparison

| Batch Size | FP32 Time | AMP Time | Speedup |
|---|---:|---:|---:|
| 32 | 5.13 s | 6.05 s | 0.85× |
| 64 | 5.42 s | 3.88 s | 1.40× |
| 128 | 5.84 s | 3.57 s | 1.64× |
| 256 | 6.08 s | 3.62 s | 1.68× |
| 512 | 6.06 s | 3.58 s | 1.69× |
| 1024 | 6.07 s | 3.58 s | 1.70× |
| 2048 | 6.08 s | 3.54 s | 1.72× |
| 4096 | 41.01 s | 3.54 s | 11.58× |

### C. Memory Optimization

AMP significantly reduces GPU memory consumption compared to FP32.

At batch size 2048, AMP achieved approximately 54.55% memory savings.

At batch size 4096, AMP achieved approximately 27.91% memory savings.

## 7. Repository Structure

```text
Experiment_8/
│
├── src/
│   ├── lab_common.py
│   ├── step0_check.py
│   ├── step2_fp32.py
│   ├── step3_amp.py
│   ├── step3_see_autocast.py
│   ├── step4_batch_sweep.py
│   └── step5_compare.py
│
├── data/
│   └── results.csv
│
├── scripts/
│   └── generate_charts.py
│
├── images/
│   ├── 01_lab_common_setup.png
│   ├── 02_step2_fp32_batch128.png
│   ├── 03_step3_see_autocast.png
│   ├── 04_step3_amp_batch128.png
│   ├── 05_step4_sweep_fp32_32_to_256.png
│   ├── 06_step4_sweep_amp_32_to_256.png
│   ├── 07_step4_sweep_512_to_2048.png
│   ├── 08_step4_sweep_4096.png
│   ├── 09_step4_sweep_8192_attempt.png
│   ├── 10_step5_compare_table.png
│   ├── 11_step5_compare_improvements.png
│   ├── comparison.jpg
│   ├── amp_speedup_and_memory_savings.png
│   ├── batch_scaling_time_and_memory.png
│   └── performance_comparison_dashboard.png
│
├── docs/
│   └── Experiment8_Mixed_Precision_Lab_Manual.pdf
│
├── .gitignore
└── README.md
```

## 8. Execution Procedure

### Step 1: Verify GPU Environment

```bash
python src/step0_check.py
```

### Step 2: Run FP32 Training

```bash
python src/step2_fp32.py
```

### Step 3: Verify Automatic Mixed Precision

```bash
python src/step3_see_autocast.py
```

### Step 4: Run AMP Training

```bash
python src/step3_amp.py
```

### Step 5: Perform Batch Size Sweep

```bash
python src/step4_batch_sweep.py
```

### Step 6: Compare Experimental Results

```bash
python src/step5_compare.py
```

### Step 7: Generate Performance Charts

```bash
python scripts/generate_charts.py
```

**Requirements:**
- Python 3.x
- PyTorch with CUDA support
- Torchvision
- NVIDIA GPU and compatible drivers
- Matplotlib

## 9. Performance Visualization

The experiment includes the following visualizations:

- FP32 and AMP execution comparison.
- Batch size scaling analysis.
- GPU memory savings.
- AMP speedup analysis.
- Training time comparison.
- Performance comparison dashboard.

These visualizations help understand the impact of mixed precision training on GPU performance.

## 10. Conclusion

This experiment demonstrates how Automatic Mixed Precision improves deep learning performance by combining FP32 and FP16 computations. The results show that AMP can significantly reduce GPU memory consumption and training time while maintaining comparable model accuracy. The experiment highlights the importance of mixed precision techniques for efficient GPU-accelerated deep learning.

---

**Experiment:** 08  
**Subject:** Parallel and GPU Computing
