%%writefile mpi.c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <mpi.h>

int main(int argc, char *argv[]) {

    long long int num_points = 1000000;
    long long int local_inside = 0;
    long long int global_inside = 0;
    double x, y;
    int rank, size;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    //start timer
    double start_time = MPI_Wtime();



    unsigned int seed;

    if (argc > 1) {
        seed = atoi(argv[1]);   //get seed from command line
        if (rank == 0)
            printf("user provided seed: %u\n", seed);
    } else {
        seed = time(NULL);
        if (rank == 0)
            printf("time based seed: %u\n", seed);
    }

    //diff random numbers to each rank
    seed = seed + rank;
    srand(seed);


    long long int local_points = num_points / size;

    unsigned int local_seed = seed;

    // ----------------------------------------
    //Monte carlo simulation (local)
    for (long long int i = 0; i < local_points; i++) {
        x = (double)rand_r(&local_seed)/RAND_MAX;
        y = (double)rand_r(&local_seed)/RAND_MAX;

        if (x*x + y*y <= 1.0) {
            local_inside++;
        }
    }


    //reduce result (to rank 0)
    MPI_Reduce(&local_inside, &global_inside, 1,
               MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);


    //calculate pi
    if (rank == 0) {
        double pi_estimate = 4.0 * (double)global_inside / (double)num_points;
        double end_time = MPI_Wtime();
        double total_time = end_time - start_time;
        

        printf("Estimated π = %.6f\n", pi_estimate);
        printf("Total time: %.6f seconds\n", total_time);
        printf("Processes used: %d\n", size);
        fflush(stdout); //forces output immediately
    }

    MPI_Finalize();
    return 0;
}
