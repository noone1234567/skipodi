#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <mpi.h>
#include <omp.h>

int nx, ny, width, left, right, down, up;
double hx, hy, cx, cy;
double halo_time = 0;
MPI_Comm cart;
MPI_Datatype column;

double fraction(double x, double y)
{
    double xl = x - hx / 2, xr = x + hx / 2;
    double yl = y - hy / 2, yr = y + hy / 2;
    double a, b, s;

    if (xl >= 0 && yl >= 0 && yr <= 3 && 3 * xr + yr <= 9)
        return 1;
    if (xr <= 0 || yr <= 0 || yl >= 3 || 3 * xl + yl >= 9)
        return 0;
    xl = fmax(xl, 0);
    xr = fmin(xr, 3);
    yl = fmax(yl, 0);
    yr = fmin(yr, 3);
    if (xl >= xr || yl >= yr)
        return 0;
    s = (xr - xl) * fmax(0, fmin(yr, 9 - 3 * xr) - yl);
    a = fmax(yl, 9 - 3 * xr);
    b = fmin(yr, 9 - 3 * xl);
    if (b > a)
        s += (b - a) * ((3 - a / 3 - xl) + (3 - b / 3 - xl)) / 2;
    return fmax(0, fmin(1, s / (hx * hy)));
}

int read_size(const char *s)
{
    char *end;
    long n = strtol(s, &end, 10);
    return *s && !*end && n >= 2 && n <= INT_MAX - 2 ? (int)n : 0;
}

void split(int n, int parts, int coord, int *first, int *count)
{
    int q = n / parts, r = n % parts;
    *count = q + (coord < r);
    *first = 1 + coord * q + (coord < r ? coord : r);
}

int process_grid(int M, int N, int procs, int dims[2])
{
    double best = 3;
    dims[0] = dims[1] = 0;
    for (int px = 1; px <= procs; px++) {
        if (procs % px)
            continue;
        int py = procs / px;
        int xmin = M / px, xmax = xmin + (M % px != 0);
        int ymin = N / py, ymax = ymin + (N % py != 0);
        if (!xmin || !ymin)
            continue;
        double ratio = fmax((double)xmax / ymin, (double)ymax / xmin);
        if (ratio <= 2 && ratio < best) {
            best = ratio;
            dims[0] = px;
            dims[1] = py;
        }
    }
    return dims[0] != 0;
}

void exchange(double *v)
{
    double stamp = MPI_Wtime();
    MPI_Sendrecv(v + width + 1, 1, column, left, 0,
                 v + width + nx + 1, 1, column, right, 0,
                 cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(v + width + nx, 1, column, right, 1,
                 v + width, 1, column, left, 1,
                 cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(v + width + 1, nx, MPI_DOUBLE, down, 2,
                 v + (size_t)(ny + 1) * width + 1, nx, MPI_DOUBLE, up, 2,
                 cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(v + (size_t)ny * width + 1, nx, MPI_DOUBLE, up, 3,
                 v + 1, nx, MPI_DOUBLE, down, 3,
                 cart, MPI_STATUS_IGNORE);
    halo_time += MPI_Wtime() - stamp;
}

double A(const double *v, const double *d, size_t k)
{
    return d[k] * v[k] - cx * (v[k - 1] + v[k + 1])
                          - cy * (v[k - width] + v[k + width]);
}

int save_solution(const char *name, const double *w, int M, int N,
                  int rank, int procs, const int dims[2])
{
    MPI_Datatype block;
    int error = 0;
    MPI_Type_vector(ny, nx, width, MPI_DOUBLE, &block);
    MPI_Type_commit(&block);

    if (rank != 0) {
        MPI_Send(w + width + 1, 1, block, 0, 10, cart);
    } else {
        size_t stride = (size_t)M + 1;
        double *all = calloc(stride * ((size_t)N + 1), sizeof(double));
        if (!all) {
            fprintf(stderr, "Not enough memory to save solution\n");
            MPI_Abort(cart, 1);
        }
        for (int q = 0; q < procs; q++) {
            int coords[2], x0, y0, sx, sy;
            MPI_Cart_coords(cart, q, 2, coords);
            split(M, dims[0], coords[0], &x0, &sx);
            split(N, dims[1], coords[1], &y0, &sy);
            if (q == 0) {
                for (int j = 0; j < sy; j++)
                    for (int i = 0; i < sx; i++)
                        all[(size_t)(y0 + j) * stride + x0 + i] =
                            w[(size_t)(j + 1) * width + i + 1];
            } else {
                MPI_Datatype target;
                MPI_Type_vector(sy, sx, M + 1, MPI_DOUBLE, &target);
                MPI_Type_commit(&target);
                MPI_Recv(all + (size_t)y0 * stride + x0, 1, target,
                         q, 10, cart, MPI_STATUS_IGNORE);
                MPI_Type_free(&target);
            }
        }
        FILE *file = fopen(name, "w");
        if (!file) {
            perror(name);
            error = 1;
        } else {
            fprintf(file, "# x y u inside_D\n");
            for (int j = 0; j <= N; j++) {
                double y = -1 + j * hy;
                for (int i = 0; i <= M; i++) {
                    double x = -1 + i * hx;
                    int inside = x >= -1e-12 && y >= -1e-12
                              && y <= 3 + 1e-12 && 3 * x + y <= 9 + 1e-12;
                    fprintf(file, "%.16g %.16g %.16g %d\n", x, y,
                            all[(size_t)j * stride + i] + sin(x + y), inside);
                }
                fprintf(file, "\n");
            }
            error = ferror(file) != 0;
            if (fclose(file) != 0)
                error = 1;
            if (error)
                fprintf(stderr, "Cannot write solution\n");
        }
        free(all);
    }
    MPI_Type_free(&block);
    MPI_Bcast(&error, 1, MPI_INT, 0, cart);
    return error;
}

int main(int argc, char **argv)
{
    int rank, procs, M, N, dims[2], coords[2], periods[2] = {0, 0};
    int x0, y0, ni, nj, converged = 0, error = 0;
    int provided, threads = 1;
    size_t size, limit, iter = 0;
    double delta, eps, start, elapsed;
    double total_start, stamp, total_time, finalize_time;
    double setup_time, init_time = 0, product_time = 0, trial_time = 0;
    double restart_time = 0, advance_time = 0, residual_time = 0;
    double collective_time = 0, io_time = 0, finish_time;
    double rho = 0, J = 0, norm = 0, residual = 0;
    double *d, *b, *w, *r, *p, *ap;
    char *end;

    total_start = omp_get_wtime();
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procs);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI_THREAD_FUNNELED is not available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (argc != 4 && argc != 5) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s M N delta [solution.dat]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    M = read_size(argv[1]);
    N = read_size(argv[2]);
    delta = strtod(argv[3], &end);
    if (!M || !N || !*argv[3] || *end || !isfinite(delta) || delta <= 0
        || (double)M * N > INT_MAX) {
        if (rank == 0)
            fprintf(stderr, "Require M,N >= 2; M*N <= INT_MAX; delta > 0\n");
        MPI_Finalize();
        return 1;
    }
    if (!process_grid(M, N, procs, dims)) {
        if (rank == 0)
            fprintf(stderr, "No balanced process grid with block ratio in [1/2,2]\n");
        MPI_Finalize();
        return 1;
    }

    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);
    split(M, dims[0], coords[0], &x0, &nx);
    split(N, dims[1], coords[1], &y0, &ny);

    ni = nx - (x0 + nx - 1 == M);
    nj = ny - (y0 + ny - 1 == N);
    width = nx + 2;
    size = (size_t)width * (ny + 2);
    limit = (size_t)(M - 1) * (N - 1);
    hx = 5.0 / M;
    hy = 5.0 / N;
    cx = 1 / (hx * hx);
    cy = 1 / (hy * hy);
    eps = fmax(hx, hy);
    eps *= eps;

    d = calloc(size, sizeof(double));
    b = calloc(size, sizeof(double));
    w = calloc(size, sizeof(double));
    r = calloc(size, sizeof(double));
    p = calloc(size, sizeof(double));
    ap = calloc(size, sizeof(double));
    if (!d || !b || !w || !r || !p || !ap) {
        fprintf(stderr, "Rank %d: not enough memory\n", rank);
        MPI_Abort(cart, 1);
    }
    MPI_Type_vector(ny, 1, width, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);
    omp_set_dynamic(0);
    #pragma omp parallel
    {
        #pragma omp master
        threads = omp_get_num_threads();
    }
    MPI_Barrier(cart);
    setup_time = omp_get_wtime() - total_start;
    start = MPI_Wtime();

    stamp = MPI_Wtime();
    #pragma omp parallel for schedule(static) reduction(+:rho)
    for (int j = 1; j <= nj; j++) {
        for (int i = 1; i <= ni; i++) {
            size_t k = (size_t)j * width + i;
            double x = -1 + (x0 + i - 1) * hx;
            double y = -1 + (y0 + j - 1) * hy;
            double s = fraction(x, y), t = x + y;
            d[k] = 2 * cx + 2 * cy + (1 - s) / (eps * eps);
            b[k] = s + cx * (sin(t - hx) - 2 * sin(t) + sin(t + hx))
                     + cy * (sin(t - hy) - 2 * sin(t) + sin(t + hy));
            r[k] = b[k];
            p[k] = r[k] / d[k];
            rho += r[k] * p[k];
        }
    }
    init_time += MPI_Wtime() - stamp;
    stamp = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, &rho, 1, MPI_DOUBLE, MPI_SUM, cart);
    collective_time += MPI_Wtime() - stamp;
    converged = (rho == 0);

    while (!converged && iter < limit) {
        double sums[2], pap = 0, pp = 0, rho_new = 0, Jnew = 0;
        double alpha, beta;
        iter++;
        exchange(p);
        stamp = MPI_Wtime();
        #pragma omp parallel for schedule(static) reduction(+:pap,pp)
        for (int j = 1; j <= nj; j++) {
            for (int i = 1; i <= ni; i++) {
                size_t k = (size_t)j * width + i;
                ap[k] = A(p, d, k);
                pap += p[k] * ap[k];
                pp += p[k] * p[k];
            }
        }
        product_time += MPI_Wtime() - stamp;
        sums[0] = pap;
        sums[1] = pp;
        stamp = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
        collective_time += MPI_Wtime() - stamp;
        pap = sums[0];
        pp = sums[1];
        if (!isfinite(rho) || !isfinite(pap) || rho <= 0 || pap <= 0)
            break;
        alpha = rho / pap;
        stamp = MPI_Wtime();
        #pragma omp parallel for schedule(static) reduction(+:rho_new,Jnew)
        for (int j = 1; j <= nj; j++) {
            for (int i = 1; i <= ni; i++) {
                size_t k = (size_t)j * width + i;
                double wn = w[k] + alpha * p[k];
                double rn = r[k] - alpha * ap[k];
                rho_new += rn * rn / d[k];
                Jnew -= 0.5 * (b[k] + rn) * wn;
            }
        }
        trial_time += MPI_Wtime() - stamp;
        sums[0] = rho_new;
        sums[1] = Jnew;
        stamp = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
        collective_time += MPI_Wtime() - stamp;
        rho_new = sums[0];
        Jnew = sums[1] * hx * hy;
        if (!isfinite(Jnew) || !isfinite(rho_new))
            break;

        if (Jnew > J + 1e-12 * fmax(1, fabs(J))) {
            exchange(w);
            rho = J = 0;
            stamp = MPI_Wtime();
            #pragma omp parallel for schedule(static) reduction(+:rho,J)
            for (int j = 1; j <= nj; j++) {
                for (int i = 1; i <= ni; i++) {
                    size_t k = (size_t)j * width + i;
                    r[k] = b[k] - A(w, d, k);
                    p[k] = r[k] / d[k];
                    rho += r[k] * p[k];
                    J -= 0.5 * (b[k] + r[k]) * w[k];
                }
            }
            restart_time += MPI_Wtime() - stamp;
            sums[0] = rho;
            sums[1] = J;
            stamp = MPI_Wtime();
            MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
            collective_time += MPI_Wtime() - stamp;
            rho = sums[0];
            J = sums[1] * hx * hy;
            converged = (rho == 0);
            if (converged)
                norm = 0;
            continue;
        }
        beta = rho_new / rho;
        norm = fabs(alpha) * sqrt(hx * hy * pp);
        stamp = MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= nj; j++) {
            for (int i = 1; i <= ni; i++) {
                size_t k = (size_t)j * width + i;
                w[k] += alpha * p[k];
                r[k] -= alpha * ap[k];
                p[k] = r[k] / d[k] + beta * p[k];
            }
        }
        advance_time += MPI_Wtime() - stamp;
        rho = rho_new;
        J = Jnew;
        converged = (norm < delta || rho == 0);
    }

    exchange(w);
    stamp = MPI_Wtime();
    #pragma omp parallel for schedule(static) reduction(max:residual)
    for (int j = 1; j <= nj; j++) {
        for (int i = 1; i <= ni; i++) {
            size_t k = (size_t)j * width + i;
            residual = fmax(residual, fabs(b[k] - A(w, d, k)));
        }
    }
    residual_time += MPI_Wtime() - stamp;
    stamp = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, &residual, 1, MPI_DOUBLE, MPI_MAX, cart);
    collective_time += MPI_Wtime() - stamp;
    elapsed = MPI_Wtime() - start;
    if (argc == 5 && converged) {
        stamp = MPI_Wtime();
        error = save_solution(argv[4], w, M, N, rank, procs, dims);
        io_time = MPI_Wtime() - stamp;
    }

    stamp = MPI_Wtime();
    free(d); free(b); free(w); free(r); free(p); free(ap);
    MPI_Type_free(&column);
    MPI_Comm_free(&cart);
    finish_time = MPI_Wtime() - stamp;

    double times[12] = {elapsed, setup_time, init_time, product_time, trial_time,
                       restart_time, advance_time, residual_time, halo_time,
                       collective_time, io_time, finish_time};
    double max_times[12];
    MPI_Reduce(times, max_times, 12, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    stamp = omp_get_wtime();
    MPI_Finalize();
    finalize_time = omp_get_wtime() - stamp;
    total_time = omp_get_wtime() - total_start;
    if (rank == 0) {
        printf("mode=hybrid M=%d N=%d procs=%d threads=%d px=%d py=%d iterations=%zu "
               "time_s=%.6f step_norm=%.6e residual_inf=%.6e "
               "setup_s=%.6f init_s=%.6f product_s=%.6f trial_s=%.6f "
               "restart_s=%.6f advance_s=%.6f residual_s=%.6f "
               "halo_s=%.6f collective_s=%.6f io_s=%.6f finish_s=%.6f "
               "finalize_rank0_s=%.6f total_s=%.6f converged=%d\n",
               M, N, procs, threads, dims[0], dims[1], iter, max_times[0], norm,
               residual, max_times[1], max_times[2], max_times[3],
               max_times[4], max_times[5], max_times[6], max_times[7], max_times[8],
               max_times[9], max_times[10], max_times[11], finalize_time, total_time, converged);
        if (!converged)
            fprintf(stderr, "Method did not converge\n");
    }
    return error || !converged;
}
