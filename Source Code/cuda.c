%%writefile cuda.cu
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <curand_kernel.h>

__global__ void monte_carlo_pi_kernel(long long int points, unsigned int seed, unsigned long long *inside){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;


    curandState state;
    curand_init(seed, idx, 0, &state);

    // must be unsigned long long for atomicAdd
    unsigned long long local_inside = 0;
    float x, y;

    for (long long int i = idx; i < points; i += stride) {
        x = curand_uniform(&state); //generate x
        y = curand_uniform(&state); //generate y

        if (x * x + y * y <= 1.0f) {
            local_inside++;
        }
    }

    //atomic add to global counter
    atomicAdd(inside, local_inside);
}

int main(int argc, char *argv[]) {

    long long int num_points = 1000000;
    unsigned long long h_inside = 0;
    unsigned long long *d_inside;


    unsigned int seed;
    if (argc > 1) {
        seed = atoi(argv[1]);  //get seed from command line
        printf("user provided seed: %u\n", seed);
    } else {
        seed = time(NULL);
        printf("time based seed: %u\n", seed);
    }

    srand(seed);


    //get blocks and treads from user
    int blocks, threads;
    printf("Enter number of blocks: ");
    scanf("%d", &blocks);

    printf("Enter threads per block: ");
    scanf("%d", &threads);


    //allocate memory in device
    cudaMalloc(&d_inside, sizeof(unsigned long long));
    cudaMemcpy(d_inside, &h_inside, sizeof(unsigned long long), cudaMemcpyHostToDevice);


    //start timer
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start);


    //launch kernel
    monte_carlo_pi_kernel<<<blocks, threads>>>(num_points, seed, d_inside);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }
    cudaDeviceSynchronize();

    //stop timer
    float ms;
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&ms, start, end);

    //copy back to host
    cudaMemcpy(&h_inside, d_inside, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    //calculating pi
    double pi_estimate = 4.0 * (double)h_inside / num_points;
    printf("Estimated value of π = %.6f\n", pi_estimate);

    printf("Total time: %.6f seconds\n", ms / 1000.0);
    printf("Blocks: %d | Threads per block: %d\n", blocks, threads);

    cudaFree(d_inside);

    return 0;
}
