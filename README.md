# Beyond Teacher Confidence: CRAD-KD Implementation

Modular PyTorch implementation for **Calibrated Reliability-Aware and Conflict-Free Decoupled Distillation (`CRAD-KD`)** using `ResNet-34` (Teacher) $\to$ `MobileNetV2` (Primary Student) and `ShuffleNetV2 1.0x` (Secondary Student).

Experiment results are pending. This snapshot includes the training and evaluation code.

## 1. Environment Setup (RTX 4090 PC)

```bash
cd CSE752-CRAD-KD
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify CUDA availability before launching sweeps:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Dataset Preparation & EDA (Step 2 & Step 3)

Place the dataset archives in `../Dataset/`:
- `CIFAR100.zip`
- `CIFAR-10-C.tar`
- `Tiny_ImageNet.zip`
- *(CIFAR-10 uses Option A: standard `cifar-10-python` with the official 10,000 labeled test set downloaded via `torchvision`, matching `CIFAR-10-C` 1-to-1.)*

Run preparation and dataset EDA:

```bash
python scripts/prepare_datasets.py
python scripts/run_eda.py --dataset cifar100 --ir 50
```

*(Pass `--skip-cifar-c` or `--skip-tiny-imagenet` if you want to prepare CIFAR-10/100 only first.)*

## 3. Train Teachers & Run Post-Teacher Calibration EDA (Step 5)

```bash
# Strong, Medium, Weak, and 20%-Noisy ResNet-34 teachers on CIFAR-100 (IR=1)
python scripts/train_teacher.py --dataset cifar100 --ir 1 --quality strong
python scripts/train_teacher.py --dataset cifar100 --ir 1 --quality medium
python scripts/train_teacher.py --dataset cifar100 --ir 1 --quality weak
python scripts/train_teacher.py --dataset cifar100 --ir 1 --quality noisy20

# Long-tail teachers
python scripts/train_teacher.py --dataset cifar100 --ir 10 --quality strong
python scripts/train_teacher.py --dataset cifar100 --ir 50 --quality strong
python scripts/train_teacher.py --dataset cifar100 --ir 100 --quality strong

# CIFAR-10 teachers
python scripts/train_teacher.py --dataset cifar10 --ir 1 --quality strong
python scripts/train_teacher.py --dataset cifar10 --ir 10 --quality strong
python scripts/train_teacher.py --dataset cifar10 --ir 50 --quality strong

# Post-teacher reliability & high-confidence error EDA
python scripts/run_eda.py --dataset cifar100 --ir 1 --teacher-ckpt outputs/checkpoints/teachers/cifar100_ir1/resnet34_strong_seed42/best.pt
```

## 4. Train Students: Baselines & CRAD-KD (Step 6 & Step 7)

Reliability default (`reliability_mode: auto`):
- Uses **Validation-Calibrated $r_c + m_c$** for balanced regimes (`IR = 1`).
- Uses **Training-Time EMA Prototype Alignment** (`ema_prototype`) for long-tail regimes (`IR > 1`), eliminating any external balanced validation leakage.

```bash
# Example: Run CRAD-KD on CIFAR-100 (IR=1 and IR=50) across 3 seeds
for SEED in 42 123 456; do
  python scripts/train_distill.py --dataset cifar100 --ir 1 --method crad_kd --seed $SEED
  python scripts/train_distill.py --dataset cifar100 --ir 50 --method crad_kd --seed $SEED
done

# Baselines: ce_scratch, vanilla_kd, cwtm_kd, entropy_kd, kd_ts, dkd, lskd, ltkd, sekb_single, rwkd_naive
python scripts/train_distill.py --dataset cifar100 --ir 50 --method dkd --seed 42
python scripts/train_distill.py --dataset cifar100 --ir 50 --method lskd --seed 42

# Secondary student generalization check
python scripts/train_distill.py --dataset cifar100 --ir 50 --method crad_kd --student-arch shufflenetv2 --seed 42
```

For final 5-seed publication runs, repeat with seeds `789` and `1024`.

## 5. Ablations, Stage 2 Benchmarks & Evaluation (Step 8–10)

```bash
# Run full CRAD-KD component & sensitivity ablation suite (3 seeds or --seeds 5)
python scripts/run_ablations.py --dataset cifar100 --ir 50 --seeds 3

# Evaluate saved CIFAR-10 student on clean test + Gaussian noise + CIFAR-10-C + FLOPs/Latency
python scripts/evaluate.py --dataset cifar10 --ir 1 \
  --ckpt outputs/checkpoints/students/cifar10_ir1_t-strong/mobilenetv2_crad_kd_resnet34_tseed42_seed42/best.pt \
  --teacher-ckpt outputs/checkpoints/teachers/cifar10_ir1/resnet34_strong_seed42/best.pt \
  --gaussian-noise --eval-cifar10c --profile-efficiency

# Stage 2: Tiny-ImageNet-200 scaling
python scripts/train_teacher.py --dataset tiny_imagenet --ir 1 --quality strong
python scripts/train_distill.py --dataset tiny_imagenet --ir 1 --method crad_kd --seed 42

# Aggregate all multi-seed results, paired significance tests, and LaTeX tables
python scripts/aggregate_results.py --baseline dkd
```

## Recovery and reporting in v1.1

Keep Dataset beside the project directory. Use Python 3.11 and install the CUDA builds of torch 2.7.1 and torchvision 0.22.1 before installing requirements. Run python CHECKS.py and python -m pytest tests -q before training. The lightweight checks simulate command generation, log export and seed matching.

Run from the project root. Resume interrupted training by repeating the same teacher or student command with --resume after at least one completed epoch. Only load trusted local checkpoints. The most recent resume.pt contains model, criterion, optimizer, scheduler, scaler and random states. CUDA nondeterminism can change results. No automatic overwrite of completed runs. Student folders include the teacher architecture and seed.

Use --tag smoke for student trials. The aggregator excludes that tag. Run python scripts/export_logs.py after training to export epoch metrics and selected summary fields to logs/. Raw files remain under outputs/. Review the exported files before committing. Trial runs are not benchmark results.

Prototype scores use the preceding state. With standardization enabled, calibration informs reliability and error mixing while raw logits are standardized for transfer. The no-standardization ablation now keeps the configured distillation temperature. The ltkd and sekb_single options are simplified comparisons, not reproductions of the full papers.
