%%writefile serial.c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char *argv[]) {

    long long int num_points = 1000000;
    long long int inside_circle = 0;
    double x, y;


    unsigned int seed;

    if (argc > 1) {
        seed = atoi(argv[1]);
        printf("user provided seed: %u\n", seed);
    } else {
        seed = time(NULL);
        printf("time based seed: %u\n", seed);
    }

    srand(seed);

    struct timespec ts_start, ts_end;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    for (long long int i = 0; i < num_points; i++) {
        x = (double)rand() / RAND_MAX;
        y = (double)rand() / RAND_MAX;

        if (x * x + y * y <= 1.0) {
            inside_circle++;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_end);
    double elapsed = (ts_end.tv_sec - ts_start.tv_sec) + (ts_end.tv_nsec - ts_start.tv_nsec) / 1e9;


    double pi_estimate = 4.0 * (double)inside_circle / num_points;
    printf("Estimated value of π = %f\n", pi_estimate);
    printf("Total time: %.6f seconds\n", elapsed);

    return 0;
}
