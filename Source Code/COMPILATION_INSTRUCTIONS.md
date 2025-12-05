# Compilation Instructions - Monte Carlo Pi Estimation

## Quick Start

### 1. Install Dependencies
```bash
sudo apt-get update
sudo apt-get install -y gcc openmpi-bin openmpi-common libopenmpi-dev
sudo apt-get install -y nvidia-cuda-toolkit  # For CUDA support
```

### 2. Compile All Implementations
```bash
make all
```

### 3. Run Performance Tests
```bash
make run-all
```

## Detailed Compilation Commands

### Serial Implementation
```bash
gcc -O3 -march=native -o serial_final serial.c -lm
```

### OpenMP Implementation
```bash
gcc -O3 -fopenmp -march=native -o openmp_final openmp.c -lm
```

### MPI Implementation
```bash
mpicc -O3 -march=native -o mpi_final mpi.c -lm
```

### CUDA Implementation
```bash
nvcc -O3 -arch=sm_61 -o cuda_final cuda.cu
```

## Execution Examples

### Serial
```bash
./serial_final
```

### OpenMP (Interactive)
```bash
./openmp_final
# Enter number of threads: 4
```

### MPI (Command Line)
```bash
mpirun --allow-run-as-root --oversubscribe -np 4 ./mpi_final 12345
```

### CUDA (Interactive)
```bash
./cuda_final
# Enter number of blocks: 256
# Enter threads per block: 256
```

## Compiler Flags Explained

- `-O3`: Maximum optimization level
- `-march=native`: Optimize for current CPU architecture
- `-fopenmp`: Enable OpenMP support
- `-lm`: Link math library
- `-arch=sm_61`: Target Tesla T4 GPU architecture
- `--allow-run-as-root`: Allow MPI to run as root user
- `--oversubscribe`: Allow more processes than CPU cores