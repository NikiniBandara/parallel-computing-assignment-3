# Monte Carlo Pi Estimation - Parallel Computing Assignment

**SE3082 - Parallel Computing**  
**Assignment 3 - Performance Analysis**

## Overview

This project implements Monte Carlo Pi estimation using four different parallel programming paradigms:
- **Serial:** Single-threaded baseline implementation
- **OpenMP:** Shared-memory parallelization using CPU threads
- **MPI:** Distributed-memory parallelization using multiple processes
- **CUDA:** GPU parallelization using thousands of threads

## Prerequisites

### System Requirements
- Linux-based operating system (Ubuntu/Debian recommended)
- GCC compiler with OpenMP support
- OpenMPI library
- NVIDIA GPU with CUDA support (for CUDA implementation)
- CUDA Toolkit

### Installation Commands

```bash
# Update package manager
sudo apt-get update

# Install GCC compiler
sudo apt-get install -y gcc

# Install OpenMPI
sudo apt-get install -y openmpi-bin openmpi-common libopenmpi-dev

# Install CUDA Toolkit (for GPU implementation)
sudo apt-get install -y nvidia-cuda-toolkit
```

## Compilation Instructions

### Method 1: Using Makefile (Recommended)

```bash
# Compile all implementations
make all

# Compile individual implementations
make serial    # Serial version
make openmp    # OpenMP version
make mpi       # MPI version
make cuda      # CUDA version

# Install dependencies
make install-deps

# Clean compiled files
make clean
```

### Method 2: Manual Compilation

```bash
# Serial Implementation
gcc -O3 -march=native -o serial_final serial.c -lm

# OpenMP Implementation
gcc -O3 -fopenmp -march=native -o openmp_final openmp.c -lm

# MPI Implementation
mpicc -O3 -march=native -o mpi_final mpi.c -lm

# CUDA Implementation
nvcc -O3 -arch=sm_61 -o cuda_final cuda.cu
```

## Execution Instructions


### Serial Implementation
```bash
./serial_final
```
**Output:** Displays pi estimation and execution time.

### OpenMP Implementation
```bash
./openmp_final
```
**Input Required:** Enter number of threads when prompted (e.g., 1, 2, 4, 8, 16)

**Example:**
```bash
./openmp_final
Enter number of threads: 4
```

### MPI Implementation
```bash
# Single process
mpirun --allow-run-as-root -np 1 ./mpi_final 12345

# Multiple processes
mpirun --allow-run-as-root --oversubscribe -np 2 ./mpi_final 12345
mpirun --allow-run-as-root --oversubscribe -np 4 ./mpi_final 12345
mpirun --allow-run-as-root --oversubscribe -np 8 ./mpi_final 12345
```
**Parameters:**
- `-np N`: Number of processes
- `12345`: Random seed (optional)

### CUDA Implementation
```bash
./cuda_final
```
**Input Required:** Enter number of blocks and threads per block when prompted

**Example:**
```bash
./cuda_final
Enter number of blocks: 256
Enter threads per block: 256
```

## Performance Testing

### Quick Test Run
```bash
# Run all implementations with default parameters
make run-all
```

### Comprehensive Performance Analysis
```bash
# Test OpenMP with different thread counts
for threads in 1 2 4 8 16; do
    echo "Testing OpenMP with $threads threads"
    echo "$threads" | ./openmp_final
done

# Test MPI with different process counts
for procs in 1 2 4 8 16; do
    echo "Testing MPI with $procs processes"
    mpirun --allow-run-as-root --oversubscribe -np $procs ./mpi_final 12345
done

# Test CUDA with different configurations
echo "Testing CUDA configurations..."
echo -e "64\n64" | ./cuda_final     # 64x64
echo -e "128\n128" | ./cuda_final   # 128x128
echo -e "256\n256" | ./cuda_final   # 256x256
echo -e "512\n512" | ./cuda_final   # 512x512
```


## Expected Results

- **Serial:** ~0.034 seconds (baseline)
- **OpenMP:** ~0.45-0.49 seconds (slower due to overhead)
- **MPI:** ~0.008-0.017 seconds (best performance)
- **CUDA:** ~0.015 seconds (good GPU utilization)

## Troubleshooting

### Common Issues

1. **CUDA compilation fails:**
   ```bash
   # Check CUDA installation
   nvcc --version
   # Update architecture flag if needed
   nvcc -O3 -arch=sm_75 -o cuda_final cuda.cu
   ```

2. **MPI permission denied:**
   ```bash
   # Use --allow-run-as-root flag
   mpirun --allow-run-as-root -np 4 ./mpi_final 12345
   ```

3. **OpenMP not working:**
   ```bash
   # Check OpenMP support
   gcc -fopenmp --version
   ```

### Performance Notes

- OpenMP shows poor performance for 1M points due to overhead
- MPI performs best due to process isolation
- CUDA performance limited by small problem size
- Increase points to 10M+ for better parallel scaling

