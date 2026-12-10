#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <omp.h>

size_t width;
double hx, hy, cx, cy;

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

double A(const double *v, const double *d, size_t k)
{
    return d[k] * v[k] - cx * (v[k - 1] + v[k + 1])
                          - cy * (v[k - width] + v[k + width]);
}

int read_size(const char *s)
{
    char *end;
    long n = strtol(s, &end, 10);
    return *s && !*end && n >= 2 && n <= INT_MAX - 2 ? (int)n : 0;
}

int main(int argc, char **argv)
{
    int M, N, converged = 0, threads = 1, error = 0;
    size_t size, limit, iter = 0;
    double delta, eps, start, elapsed;
    double total_start = omp_get_wtime(), stamp, setup_time, total_time;
    double init_time = 0, product_time = 0, trial_time = 0;
    double restart_time = 0, advance_time = 0, residual_time = 0;
    double io_time = 0, finish_time;
    double rho = 0, J = 0, norm = 0, residual = 0;
    double *d, *b, *w, *r, *p, *ap;
    FILE *file;
    char *end;

    if (argc != 4 && argc != 5) {
        fprintf(stderr, "Usage: %s M N delta [solution.dat]\n", argv[0]);
        return 1;
    }
    M = read_size(argv[1]);
    N = read_size(argv[2]);
    delta = strtod(argv[3], &end);
    if (!M || !N || !*argv[3] || *end || !isfinite(delta) || delta <= 0
        || (double)M * N > INT_MAX) {
        fprintf(stderr, "Require M,N >= 2; M*N <= INT_MAX; delta > 0\n");
        return 1;
    }
 
    width = (size_t) M + 1;
    size = width * ((size_t) N + 1);
    limit = (size_t) (M - 1) * (N - 1);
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
        fprintf(stderr, "Not enough memory\n");
        free(d); free(b); free(w); free(r); free(p); free(ap);
        return 1;
    }

    setup_time = omp_get_wtime() - total_start;
    start = omp_get_wtime();
    stamp = start;
    omp_set_dynamic(0);
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    #pragma omp parallel for schedule(static) reduction(+:rho)
    for (int j = 1; j < N; j++) {
        for (int i = 1; i < M; i++) {
            size_t k = j * width + i;
            double x = -1 + i * hx, y = -1 + j * hy;
            double s = fraction(x, y), t = x + y;
            d[k] = 2 * cx + 2 * cy + (1 - s) / (eps * eps);
            b[k] = s + cx * (sin(t - hx) - 2 * sin(t) + sin(t + hx))
                     + cy * (sin(t - hy) - 2 * sin(t) + sin(t + hy));
            r[k] = b[k];
            p[k] = r[k] / d[k];
            rho += r[k] * p[k];
        }
    }
    init_time = omp_get_wtime() - stamp;
    converged = (rho == 0);

    while (!converged && iter < limit) {
        double pap = 0, pp = 0, rho_new = 0, Jnew = 0;
        double alpha, beta;
        iter++;

        stamp = omp_get_wtime();
        #pragma omp parallel for schedule(static) reduction(+:pap,pp)
        for (int j = 1; j < N; j++) {
            for (int i = 1; i < M; i++) {
                size_t k = j * width + i;
                ap[k] = A(p, d, k);
                pap += p[k] * ap[k];
                pp += p[k] * p[k];
            }
        }
        product_time += omp_get_wtime() - stamp;
        if (!isfinite(rho) || !isfinite(pap) || rho <= 0 || pap <= 0)
            break;
        alpha = rho / pap;

        stamp = omp_get_wtime();
        #pragma omp parallel for schedule(static) reduction(+:rho_new,Jnew)
        for (int j = 1; j < N; j++) {
            for (int i = 1; i < M; i++) {
                size_t k = j * width + i;
                double wn = w[k] + alpha * p[k];
                double rn = r[k] - alpha * ap[k];
                rho_new += rn * rn / d[k];
                Jnew -= 0.5 * (b[k] + rn) * wn;
            }
        }
        trial_time += omp_get_wtime() - stamp;
        Jnew *= hx * hy;
        if (!isfinite(Jnew) || !isfinite(rho_new))
            break;

        if (Jnew > J + 1e-12 * fmax(1, fabs(J))) {
            rho = 0;
            J = 0;
            stamp = omp_get_wtime();
            #pragma omp parallel for schedule(static) reduction(+:rho,J)
            for (int j = 1; j < N; j++) {
                for (int i = 1; i < M; i++) {
                    size_t k = j * width + i;
                    r[k] = b[k] - A(w, d, k);
                    p[k] = r[k] / d[k];
                    rho += r[k] * p[k];
                    J -= 0.5 * (b[k] + r[k]) * w[k];
                }
            }
            restart_time += omp_get_wtime() - stamp;
            J *= hx * hy;
            converged = (rho == 0);
            if (converged)
                norm = 0;
            continue;
        }

        beta = rho_new / rho;
        norm = fabs(alpha) * sqrt(hx * hy * pp);
        stamp = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (int j = 1; j < N; j++) {
            for (int i = 1; i < M; i++) {
                size_t k = j * width + i;
                w[k] += alpha * p[k];
                r[k] -= alpha * ap[k];
                p[k] = r[k] / d[k] + beta * p[k];
            }
        }
        advance_time += omp_get_wtime() - stamp;
        rho = rho_new;
        J = Jnew;
        converged = (norm < delta || rho == 0);
    }

    stamp = omp_get_wtime();
    #pragma omp parallel for schedule(static) reduction(max:residual)
    for (int j = 1; j < N; j++) {
        for (int i = 1; i < M; i++) {
            size_t k = j * width + i;
            residual = fmax(residual, fabs(b[k] - A(w, d, k)));
        }
    }
    residual_time = omp_get_wtime() - stamp;
    elapsed = omp_get_wtime() - start;

    if (argc == 5 && converged) {
        stamp = omp_get_wtime();
        file = fopen(argv[4], "w");
        if (!file) {
            perror(argv[4]);
            free(d); free(b); free(w); free(r); free(p); free(ap);
            return 1;
        }
        fprintf(file, "# x y u inside_D\n");
        for (int j = 0; j <= N; j++) {
            double y = -1 + j * hy;
            for (int i = 0; i <= M; i++) {
                double x = -1 + i * hx;
                int inside = x >= -1e-12 && y >= -1e-12 && y <= 3 + 1e-12
                             && 3 * x + y <= 9 + 1e-12;
                fprintf(file, "%.16g %.16g %.16g %d\n", x, y,
                        w[j * width + i] + sin(x + y), inside);
            }
            fprintf(file, "\n");
        }
        error = ferror(file) != 0;
        if (fclose(file) != 0)
            error = 1;
        if (error)
            fprintf(stderr, "Cannot write solution\n");
        io_time = omp_get_wtime() - stamp;
    }

    stamp = omp_get_wtime();
    free(d); free(b); free(w); free(r); free(p); free(ap);
    finish_time = omp_get_wtime() - stamp;
    total_time = omp_get_wtime() - total_start;
    if (error)
        return 1;
    printf("mode=omp M=%d N=%d threads=%d iterations=%zu time_s=%.6f "
           "step_norm=%.6e residual_inf=%.6e "
           "setup_s=%.6f init_s=%.6f product_s=%.6f trial_s=%.6f "
           "restart_s=%.6f advance_s=%.6f residual_s=%.6f "
           "io_s=%.6f finish_s=%.6f total_s=%.6f converged=%d\n",
           M, N, threads, iter, elapsed, norm, residual,
           setup_time, init_time, product_time, trial_time,
           restart_time, advance_time, residual_time,
           io_time, finish_time, total_time, converged);
    if (!converged)
        fprintf(stderr, "Method did not converge\n");
    return !converged;
}

