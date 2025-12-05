import os
import subprocess
import re
import pandas as pd
import matplotlib.pyplot as plt
import time

# ------------------ CONFIGURATION ------------------
SEED = 12345
TOTAL_POINTS = 1_000_000_000  # 1 billion

OMP_THREADS = [1, 2, 4, 8, 16]
MPI_PROCS   = [1, 2, 4, 8, 16]
CUDA_CONFIGS = [(64,64), (128,128), (256,256), (256,512), (512,512)]

EXEC = {
    'serial': './serial_final',
    'openmp': './openmp_final',
    'mpi':    './mpi_final',
    'cuda':   './cuda_final'
}

os.makedirs("plots", exist_ok=True)
results = []

print("Compiling all programs...\n")

# Compile Serial
subprocess.run("gcc -O3 -march=native -o serial_final serial.c -lm", shell=True, check=True)

# Compile OpenMP
subprocess.run("gcc -O3 -fopenmp -march=native -o openmp_final openmp.c -lm", shell=True, check=True)

# Compile MPI
subprocess.run("mpicc -O3 -march=native -o mpi_final mpi.c -lm", shell=True, check=True)

# Compile CUDA
subprocess.run("nvcc -O3 -arch=sm_61 -o cuda_final cuda.cu", shell=True, check=True)

print("All programs compiled successfully!\n")
time.sleep(1)

# ------------------ TIME EXTRACTOR (WORKS FOR ALL) ------------------
def extract_time(output):
    match = re.search(r"Total time:\s*([0-9]+\.?[0-9]*)", output)
    if match:
        return float(match.group(1))
    return None

# ------------------ RUN SERIAL ------------------
print("Running Serial...")
proc = subprocess.run([EXEC['serial']], input=f"{SEED}\n", text=True, capture_output=True)
print(proc.stdout.strip())
serial_time = extract_time(proc.stdout)
if serial_time:
    results.append({'mode': 'serial', 'config': '1', 'time_s': serial_time})
    print(f"Serial time: {serial_time:.6f} s\n")
else:
    print("ERROR: Serial failed!\n")
    exit(1)

# ------------------ RUN OPENMP ------------------
print("Running OpenMP...")
for t in OMP_THREADS:
    inp = f"{SEED}\n{t}\n"
    proc = subprocess.run([EXEC['openmp']], input=inp, text=True, capture_output=True)
    time_s = extract_time(proc.stdout)
    if time_s:
        results.append({'mode': 'openmp', 'config': str(t), 'time_s': time_s})
        print(f"OpenMP {t:2d} threads → {time_s:.6f} s")
    else:
        print(f"OpenMP {t} → failed")
print()

# ------------------ RUN MPI ------------------
print("Running MPI...")
for p in MPI_PROCS:
    cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(p), EXEC['mpi'], str(SEED)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = proc.stdout + proc.stderr  # Capture both
    time_s = extract_time(output)
    if time_s:
        results.append({'mode': 'mpi', 'config': str(p), 'time_s': time_s})
        print(f"MPI {p:2d} processes → {time_s:.6f} s")
    else:
        print(f"MPI {p:2d} → no time found")
print()

# ------ RUN CUDA, SAVE RESULTS, and PLOTTING sections remain unchanged -------
print("Running CUDA...")
for blocks, threads in CUDA_CONFIGS:
    config_name = f"{blocks}x{threads}"
    inp = f"{SEED}\n{blocks}\n{threads}\n"
    proc = subprocess.run([EXEC['cuda']], input=inp, text=True, capture_output=True)
    time_s = extract_time(proc.stdout)
    if time_s:
        results.append({'mode': 'cuda', 'config': config_name, 'time_s': time_s})
        print(f"CUDA {config_name:12} → {time_s:.6f} s")
    else:
        print(f"CUDA {config_name} → failed")
print()


df = pd.DataFrame(results)
df.to_csv("monte_results_final.csv", index=False)
print("\nResults saved to monte_results_final.csv")
display(df) if 'display' in globals() else print(df)

serial_time = df[df['mode'] == 'serial']['time_s'].iloc[0]


plt.style.use('seaborn-v0_8')
plt.rcParams.update({'font.size': 12, 'figure.figsize': (10, 6)})

def plot_scaling(data, title, xlabel, color):
    if data.empty: return
    x = data['config'].astype(int) if data['config'].dtype == 'object' else data['config']
    plt.figure()
    plt.plot(x, data['time_s'], 'o-', color=color, linewidth=3, markersize=10)
    plt.xlabel(xlabel)
    plt.ylabel("Execution Time (s)")
    plt.title(f"{title} - Execution Time")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"plots/{title.lower().replace(' ', '_')}_time.png", dpi=300, bbox_inches='tight')
    plt.show()

    plt.figure()
    speedup = serial_time / data['time_s']
    plt.plot(x, speedup, 'o-', color='green', linewidth=3, markersize=10)
    max_x = max(x) if isinstance(x, (list, pd.Series)) else 16
    plt.plot([1, max_x], [1, max_x], '--', color='gray', linewidth=2, label="Ideal")
    plt.xlabel(xlabel)
    plt.ylabel("Speedup")
    plt.title(f"{title} - Speedup vs Serial")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"plots/{title.lower().replace(' ', '_')}_speedup.png", dpi=300, bbox_inches='tight')
    plt.show()

# Individual plots
omp_df = df[df['mode'] == 'openmp']
mpi_df = df[df['mode'] == 'mpi']
cuda_df = df[df['mode'] == 'cuda']

plot_scaling(omp_df, "OpenMP", "Number of Threads", "blue")
plot_scaling(mpi_df, "MPI", "Number of Processes", "red")

# CUDA plot
if not cuda_df.empty:
    plt.figure()
    plt.plot(cuda_df['config'], cuda_df['time_s'], 'o-', color='orange', linewidth=3, markersize=10)
    plt.xticks(rotation=45)
    plt.xlabel("CUDA Configuration (Blocks × Threads)")
    plt.ylabel("Time (s)")
    plt.title("CUDA - Execution Time")
    plt.grid(True, alpha=0.3)
    plt.savefig("plots/cuda_time.png", dpi=300, bbox_inches='tight')
    plt.show()

    plt.figure()
    speedup = serial_time / cuda_df['time_s']
    plt.plot(cuda_df['config'], speedup, 'o-', color='orange', linewidth=3, markersize=10)
    plt.xticks(rotation=45)
    plt.xlabel("CUDA Configuration")
    plt.ylabel("Speedup")
    plt.title("CUDA - Speedup")
    plt.grid(True, alpha=0.3)
    plt.savefig("plots/cuda_speedup.png", dpi=300, bbox_inches='tight')
    plt.show()

# Comparative plots
plt.figure()
plt.axhline(serial_time, color='black', linestyle='--', linewidth=2, label=f'Serial ({serial_time:.4f}s)')
if not omp_df.empty:
    plt.plot(omp_df['config'].astype(int), omp_df['time_s'], 'o-', label='OpenMP', markersize=10)
if not mpi_df.empty:
    plt.plot(mpi_df['config'].astype(int), mpi_df['time_s'], 's-', label='MPI', markersize=10)
plt.xlabel("Number of Units")
plt.ylabel("Execution Time (s)")
plt.title("Comparative Execution Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("plots/comparative_time.png", dpi=300, bbox_inches='tight')
plt.show()

plt.figure()
if not omp_df.empty:
    plt.plot(omp_df['config'].astype(int), serial_time/omp_df['time_s'], 'o-', label='OpenMP')
if not mpi_df.empty:
    plt.plot(mpi_df['config'].astype(int), serial_time/mpi_df['time_s'], 's-', label='MPI')
if not cuda_df.empty:
    x = list(range(1, len(cuda_df)+1))
    plt.plot(x, serial_time/cuda_df['time_s'], '^-', label='CUDA (best config)', markersize=12)
plt.plot([1,16], [1,16], '--', color='gray', label='Ideal')
plt.xlabel("Scaling Factor")
plt.ylabel("Speedup")
plt.title("Comparative Speedup")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("plots/comparative_speedup.png", dpi=300, bbox_inches='tight')
plt.show()


