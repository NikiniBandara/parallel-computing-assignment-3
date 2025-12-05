%%writefile openmp.c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

int main(int argc, char *argv[]) {

    long long num_points = 1000000;
    long long inside_circle = 0;


//.......................................
//1 Handle optional --seed input
    unsigned int seed;

    if (argc > 1) {
        seed = atoi(argv[1]);  //seed from command line
        printf("user provided seed: %u\n", seed);
    } else {
        seed = time(NULL);
        printf("time based seed: %u\n", seed);
    }

    srand(seed);  //Initialize random generator

    // get num_treads from user
    int threads;
    printf("Enter number of threads: ");
    scanf("%d", &threads);

    omp_set_num_threads(threads);

    //start timer
    double start_time = omp_get_wtime();

//.......................................
//2 Monte Carlo simulation

    #pragma omp parallel reduction(+:inside_circle)
    {
        unsigned int t_seed = seed + omp_get_thread_num();  //unique seed per thread
        unsigned int *ptr = &t_seed;
        double x, y;

        #pragma omp for
        for (long long i = 0; i < num_points; i++) {

            x = (double)rand_r(ptr)/RAND_MAX;
            y = (double)rand_r(ptr)/RAND_MAX;

            if (x * x + y * y <= 1.0) {
                inside_circle++; //safe with reduction
            }
        }
    }


    //stop timer
    double end_time = omp_get_wtime();
    double total_time = end_time - start_time; //calculate total time

    double pi_estimate = 4.0 * (double)inside_circle / num_points;
    printf("Estimated value of π = %f\n", pi_estimate);


    printf("Used: %d threads\n", threads);
    printf("Total time: %f seconds\n", total_time);

    return 0;
}
