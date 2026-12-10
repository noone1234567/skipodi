#define _POSIX_C_SOURCE 200809L
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#include <string.h>
#include <mpi.h>
#include <cuda_runtime.h>

enum { BLOCK = 256, MAX_BLOCKS = 4096 };
enum { TRACE_ITERATION = 1129 };

struct Grid {
    int nx, ny, ni, nj, width, x0, y0;
    size_t size;
    double hx, hy, cx, cy, eps;
};

struct Vectors {
    double *d, *b, *w, *r, *p, *ap;
};

struct Pair {
    double x, y;
};

struct BlockTrace {
    unsigned int sm_begin, sm_end;
    unsigned long long start_ns, end_ns;
};

__device__ __forceinline__ void start_trace(BlockTrace &row)
{
    asm volatile("mov.u32 %0, %%smid;" : "=r"(row.sm_begin));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(row.start_ns) :: "memory");
}

__device__ __forceinline__ void end_trace(BlockTrace &row, BlockTrace *out)
{
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(row.end_ns) :: "memory");
    asm volatile("mov.u32 %0, %%smid;" : "=r"(row.sm_end));
    out[blockIdx.x] = row;
}

int nx, ny, width, left, right, down, up;
double hx, hy;
MPI_Comm cart;
double reduce_time = 0, pack_time = 0, unpack_time = 0;
double d2h_time = 0, h2d_time = 0, halo_time = 0, collective_time = 0;

static void check(cudaError_t err, const char *where)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }
}
#define CUDA(call) check((call), #call)

static double timer(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(1);
    }
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void finish_kernel(void)
{
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
}

__device__ int interior(size_t k, Grid g)
{
    int i = k % g.width, j = k / g.width;
    return i >= 1 && i <= g.ni && j >= 1 && j <= g.nj;
}

__device__ double fraction(double x, double y, double hx, double hy)
{
    double xl = x - hx / 2, xr = x + hx / 2;
    double yl = y - hy / 2, yr = y + hy / 2;
    if (xl >= 0 && yl >= 0 && yr <= 3 && 3 * xr + yr <= 9)
        return 1;
    if (xr <= 0 || yr <= 0 || yl >= 3 || 3 * xl + yl >= 9)
        return 0;
    xl = fmax(xl, 0.0); xr = fmin(xr, 3.0);
    yl = fmax(yl, 0.0); yr = fmin(yr, 3.0);
    if (xl >= xr || yl >= yr)
        return 0;
    double s = (xr-xl) * fmax(0.0, fmin(yr, 9-3*xr) - yl);
    double a = fmax(yl, 9-3*xr), b = fmin(yr, 9-3*xl);
    if (b > a)
        s += (b-a) * ((3-a/3-xl) + (3-b/3-xl)) / 2;
    return fmax(0.0, fmin(1.0, s / (hx*hy)));
}

__device__ double A(const double *v, const double *d, size_t k, Grid g)
{
    return d[k]*v[k] - g.cx*(v[k-1]+v[k+1])
                     - g.cy*(v[k-g.width]+v[k+g.width]);
}

__device__ void warp_reduce(Pair v, Pair *out, int maximum)
{
    for (int n = 16; n > 0; n /= 2) {
        double x = __shfl_down_sync(0xffffffffu, v.x, n);
        double y = __shfl_down_sync(0xffffffffu, v.y, n);
        if (maximum)
            v.x = fmax(v.x, x);
        else {
            v.x += x;
            v.y += y;
        }
    }
    if (threadIdx.x % 32 == 0)
        out[blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32] = v;
}

__global__ void collect_kernel(const Pair *in, int n, int maximum, Pair *out)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    Pair v = {0, 0};
    if (k < n)
        v = in[k];
    warp_reduce(v, out, maximum);
}

static Pair collect(Pair *parts, Pair *scratch, int n, int maximum)
{
    Pair *in = parts, *out = scratch, v;
    while (n > 1) {
        int threads = n <= 32 ? 32 : BLOCK;
        int blocks = (n + threads - 1) / threads;
        double stamp = timer();
        collect_kernel<<<blocks, threads>>>(in, n, maximum, out);
        finish_kernel();
        reduce_time += timer() - stamp;
        n = blocks * (threads / 32);
        Pair *tmp = in;
        in = out;
        out = tmp;
    }
    double stamp = timer();
    CUDA(cudaMemcpy(&v, in, sizeof(v), cudaMemcpyDeviceToHost));
    d2h_time += timer() - stamp;
    stamp = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, &v.x, maximum ? 1 : 2, MPI_DOUBLE,
                  maximum ? MPI_MAX : MPI_SUM, cart);
    collective_time += MPI_Wtime() - stamp;
    return v;
}

__global__ void initialize(Grid g, Vectors a, Pair *parts)
{
    Pair v = {0, 0};
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < g.size; k += (size_t)blockDim.x * gridDim.x) {
        a.d[k] = a.b[k] = a.w[k] = a.r[k] = a.p[k] = a.ap[k] = 0;
        if (interior(k, g)) {
            double x = -1 + (g.x0 + (int)(k % g.width) - 1)*g.hx;
            double y = -1 + (g.y0 + (int)(k / g.width) - 1)*g.hy;
            double s = fraction(x, y, g.hx, g.hy), t = x+y;
            a.d[k] = 2*g.cx + 2*g.cy + (1-s)/(g.eps*g.eps);
            a.b[k] = s + g.cx*(sin(t-g.hx)-2*sin(t)+sin(t+g.hx))
                       + g.cy*(sin(t-g.hy)-2*sin(t)+sin(t+g.hy));
            a.r[k] = a.b[k];
            a.p[k] = a.r[k]/a.d[k];
            v.x += a.r[k]*a.p[k];
        }
    }
    warp_reduce(v, parts, 0);
}

template<bool sample>
__global__ void product(Grid g, Vectors a, Pair *parts, BlockTrace *out)
{
    BlockTrace row;
    if (sample && threadIdx.x == 0)
        start_trace(row);
    Pair v = {0, 0};
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < g.size; k += (size_t)blockDim.x * gridDim.x) {
        if (interior(k, g)) {
            a.ap[k] = A(a.p, a.d, k, g);
            v.x += a.p[k]*a.ap[k];
            v.y += a.p[k]*a.p[k];
        }
    }
    warp_reduce(v, parts, 0);
    if (sample && threadIdx.x == 0)
        end_trace(row, out);
}

template<bool sample>
__global__ void trial(Grid g, Vectors a, double alpha, Pair *parts, BlockTrace *out)
{
    BlockTrace row;
    if (sample && threadIdx.x == 0)
        start_trace(row);
    Pair v = {0, 0};
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < g.size; k += (size_t)blockDim.x * gridDim.x) {
        if (interior(k, g)) {
            double wn = a.w[k] + alpha*a.p[k], rn = a.r[k] - alpha*a.ap[k];
            v.x += rn*rn/a.d[k];
            v.y -= 0.5*(a.b[k]+rn)*wn;
        }
    }
    warp_reduce(v, parts, 0);
    if (sample && threadIdx.x == 0)
        end_trace(row, out);
}

template<bool sample>
__global__ void advance(Grid g, Vectors a, double alpha, double beta, BlockTrace *out)
{
    BlockTrace row;
    if (sample && threadIdx.x == 0)
        start_trace(row);
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < g.size; k += (size_t)blockDim.x * gridDim.x) {
        if (interior(k, g)) {
            a.w[k] += alpha*a.p[k];
            a.r[k] -= alpha*a.ap[k];
            a.p[k] = a.r[k]/a.d[k] + beta*a.p[k];
        }
    }
    if (sample && threadIdx.x == 0)
        end_trace(row, out);
}

__global__ void restart(Grid g, Vectors a, Pair *parts)
{
    Pair v = {0, 0};
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < g.size; k += (size_t)blockDim.x * gridDim.x) {
        if (interior(k, g)) {
            a.r[k] = a.b[k] - A(a.w, a.d, k, g);
            a.p[k] = a.r[k]/a.d[k];
            v.x += a.r[k]*a.p[k];
            v.y -= 0.5*(a.b[k]+a.r[k])*a.w[k];
        }
    }
    warp_reduce(v, parts, 0);
}

__global__ void residual(Grid g, Vectors a, Pair *parts)
{
    Pair v = {0, 0};
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < g.size; k += (size_t)blockDim.x * gridDim.x) {
        if (interior(k, g))
            v.x = fmax(v.x, fabs(a.b[k] - A(a.w, a.d, k, g)));
    }
    warp_reduce(v, parts, 1);
}

__global__ void pack(Grid g, const double *v, double *out)
{
    size_t ny = g.ny, nx = g.nx;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < 2*(nx+ny); k += (size_t)blockDim.x * gridDim.x) {
        if (k < ny)
            out[k] = v[(k+1)*g.width+1];
        else if (k < 2*ny)
            out[k] = v[(k-ny+1)*g.width+nx];
        else if (k < 2*ny+nx)
            out[k] = v[g.width+1+k-2*ny];
        else
            out[k] = v[ny*g.width+1+k-2*ny-nx];
    }
}

__global__ void unpack(Grid g, double *v, const double *in)
{
    size_t ny = g.ny, nx = g.nx;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < 2*(nx+ny); k += (size_t)blockDim.x * gridDim.x) {
        if (k < ny)
            v[(k+1)*g.width] = in[k];
        else if (k < 2*ny)
            v[(k-ny+1)*g.width+nx+1] = in[k];
        else if (k < 2*ny+nx)
            v[1+k-2*ny] = in[k];
        else
            v[(ny+1)*g.width+1+k-2*ny-nx] = in[k];
    }
}

static void exchange(Grid g, double *v, double *send_device, double *recv_device,
                     double *send_host, double *recv_host)
{
    if (left == MPI_PROC_NULL && right == MPI_PROC_NULL &&
        down == MPI_PROC_NULL && up == MPI_PROC_NULL)
        return;
    size_t count = 2*((size_t)nx+ny), bytes = count*sizeof(double);
    int blocks = 1+(count-1)/BLOCK;
    if (blocks > MAX_BLOCKS)
        blocks = MAX_BLOCKS;
    double stamp = timer();
    pack<<<blocks, BLOCK>>>(g, v, send_device);
    finish_kernel();
    pack_time += timer() - stamp;

    stamp = timer();
    CUDA(cudaMemcpy(send_host, send_device, bytes, cudaMemcpyDeviceToHost));
    d2h_time += timer() - stamp;
    stamp = MPI_Wtime();
    MPI_Sendrecv(send_host, ny, MPI_DOUBLE, left, 0,
                 recv_host+ny, ny, MPI_DOUBLE, right, 0, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_host+ny, ny, MPI_DOUBLE, right, 1,
                 recv_host, ny, MPI_DOUBLE, left, 1, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_host+2*(size_t)ny, nx, MPI_DOUBLE, down, 2,
                 recv_host+2*(size_t)ny+nx, nx, MPI_DOUBLE, up, 2, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_host+2*(size_t)ny+nx, nx, MPI_DOUBLE, up, 3,
                 recv_host+2*(size_t)ny, nx, MPI_DOUBLE, down, 3, cart, MPI_STATUS_IGNORE);
    halo_time += MPI_Wtime() - stamp;
    stamp = timer();
    CUDA(cudaMemcpy(recv_device, recv_host, bytes, cudaMemcpyHostToDevice));
    h2d_time += timer() - stamp;

    stamp = timer();
    unpack<<<blocks, BLOCK>>>(g, v, recv_device);
    finish_kernel();
    unpack_time += timer() - stamp;
}

static int read_size(const char *s)
{
    char *end;
    long n = strtol(s, &end, 10);
    return *s && !*end && n >= 2 && n <= INT_MAX-2 ? (int)n : 0;
}

static void split(int n, int parts, int coord, int *first, int *count)
{
    int q = n / parts, r = n % parts;
    *count = q + (coord < r);
    *first = 1 + coord * q + (coord < r ? coord : r);
}

static int process_grid(int M, int N, int procs, int dims[2])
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

static void select_device(int rank)
{
    MPI_Comm local;
    int local_rank, local_procs, devices;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_procs);
    CUDA(cudaGetDeviceCount(&devices));
    int device = devices == 1 ? 0 : local_rank;
    if (!devices || device >= devices) {
        fprintf(stderr, "Rank %d: not enough visible GPUs\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    char bus[32] = {0};
    CUDA(cudaDeviceGetPCIBusId(bus, sizeof(bus), device));
    char *buses = (char *)malloc((size_t)local_procs * sizeof(bus));
    if (!buses) {
        fprintf(stderr, "Not enough host memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Allgather(bus, sizeof(bus), MPI_CHAR, buses, sizeof(bus), MPI_CHAR, local);
    for (int q = 0; q < local_rank; q++) {
        if (strcmp(bus, buses + q * sizeof(bus)) == 0) {
            fprintf(stderr, "Rank %d: two MPI processes selected GPU %s\n", rank, bus);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    free(buses);
    MPI_Comm_free(&local);
    CUDA(cudaSetDevice(device));
    CUDA(cudaFree(0));
}

static int save_solution(const char *name, const double *w, int M, int N,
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
        double *all = (double *)calloc(stride * ((size_t)N + 1), sizeof(double));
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

static int save_trace(const char *path, const BlockTrace *device_rows, int blocks)
{
    const char *names[] = {"product", "trial", "advance"};
    size_t bytes = 3 * blocks * sizeof(BlockTrace);
    BlockTrace *rows = (BlockTrace *)malloc(bytes);
    if (!rows) {
        fprintf(stderr, "Not enough host memory for block trace\n");
        return 1;
    }
    CUDA(cudaMemcpy(rows, device_rows, bytes, cudaMemcpyDeviceToHost));
    int device, sms;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    FILE *file = fopen(path, "w");
    if (!file) {
        perror(path);
        free(rows);
        return 1;
    }
    fprintf(file, "sms=%d blocks=%d iteration=%d\n", sms, blocks, TRACE_ITERATION);
    fprintf(file, "kernel block sm_begin sm_end start_ns end_ns\n");
    int invalid = 0;
    for (int kernel = 0; kernel < 3; kernel++) {
        for (int block = 0; block < blocks; block++) {
            const BlockTrace &row = rows[kernel * blocks + block];
            if (!row.start_ns || row.end_ns < row.start_ns || row.sm_begin != row.sm_end)
                invalid = 1;
            fprintf(file, "%s %d %u %u %llu %llu\n", names[kernel], block,
                    row.sm_begin, row.sm_end, row.start_ns, row.end_ns);
        }
    }
    free(rows);
    int io_error = ferror(file);
    if (fclose(file) != 0 || io_error) {
        fprintf(stderr, "Cannot write %s\n", path);
        return 1;
    }
    if (invalid)
        fprintf(stderr, "Incomplete or inconsistent block trace in %s\n", path);
    return invalid;
}

int main(int argc, char **argv)
{
    int rank, procs, M, N, dims[2], coords[2], periods[2] = {0, 0};
    int converged = 0, error = 0;
    size_t iter = 0, limit;
    double total_start = timer(), stamp, start, elapsed;
    double setup_time, init_time, product_time = 0, trial_time = 0;
    double restart_time = 0, advance_time = 0, residual_time, io_time = 0;
    double finish_time, finalize_time, total_time;
    double J = 0, norm = 0;
    Grid g;
    Vectors a;
    char *end;
    const char *trace_path = getenv("GPU_SM_TRACE");
    BlockTrace *trace = NULL;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procs);
    if (argc != 4 && argc != 5) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s M N delta [solution.dat]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    M = read_size(argv[1]);
    N = read_size(argv[2]);
    double delta = strtod(argv[3], &end);
    if (trace_path && (!*trace_path || M != 1200 || N != 1800 || procs != 1)) {
        fprintf(stderr, "GPU_SM_TRACE requires one rank, a 1200x1800 grid and a file path\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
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
    select_device(rank);
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);
    split(M, dims[0], coords[0], &g.x0, &nx);
    split(N, dims[1], coords[1], &g.y0, &ny);
    g.nx = nx; g.ny = ny;
    g.ni = nx - (g.x0 + nx - 1 == M);
    g.nj = ny - (g.y0 + ny - 1 == N);
    width = g.width = nx + 2;
    g.size = (size_t)width * (ny + 2);
    hx = g.hx = 5.0/M; hy = g.hy = 5.0/N;
    g.cx = 1/(hx*hx); g.cy = 1/(hy*hy);
    g.eps = fmax(hx, hy);
    g.eps *= g.eps;
    limit = (size_t)(M-1)*(N-1);
    int blocks = 1+(g.size-1)/BLOCK;
    if (blocks > MAX_BLOCKS)
        blocks = MAX_BLOCKS;
    int parts_count = blocks*(BLOCK/32);
    size_t bytes = g.size*sizeof(double);
    size_t parts_bytes = (size_t)parts_count*sizeof(Pair);
    size_t halo_bytes = 2*((size_t)nx+ny)*sizeof(double);
    size_t free_bytes, total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t allocated = 6*bytes + 2*parts_bytes + 2*halo_bytes;
    size_t trace_bytes = trace_path ? 3 * blocks * sizeof(BlockTrace) : 0;
    allocated += trace_bytes;
    if (allocated > free_bytes) {
        fprintf(stderr, "Rank %d: need %zu bytes, GPU has %zu free\n",
                rank, allocated, free_bytes);
        MPI_Abort(cart, 1);
    }
    Pair *parts, *scratch;
    double *send_device, *recv_device, *send_host, *recv_host;
    if (trace_path) {
        CUDA(cudaMalloc((void **)&trace, trace_bytes));
        CUDA(cudaMemset(trace, 0, trace_bytes));
    }
    CUDA(cudaMalloc((void **)&a.d, bytes));
    CUDA(cudaMalloc((void **)&a.b, bytes));
    CUDA(cudaMalloc((void **)&a.w, bytes));
    CUDA(cudaMalloc((void **)&a.r, bytes));
    CUDA(cudaMalloc((void **)&a.p, bytes));
    CUDA(cudaMalloc((void **)&a.ap, bytes));
    CUDA(cudaMalloc((void **)&parts, parts_bytes));
    CUDA(cudaMalloc((void **)&scratch, parts_bytes));
    CUDA(cudaMalloc((void **)&send_device, halo_bytes));
    CUDA(cudaMalloc((void **)&recv_device, halo_bytes));
    CUDA(cudaMallocHost((void **)&send_host, halo_bytes));
    CUDA(cudaMallocHost((void **)&recv_host, halo_bytes));
    memset(recv_host, 0, halo_bytes);
    printf("gpu rank=%d allocated_bytes=%zu free_before=%zu total_bytes=%zu memory_pct=%.2f\n",
           rank, allocated, free_bytes, total_bytes, 100.0*allocated/total_bytes);
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(cart);
    setup_time = timer() - total_start;
    start = MPI_Wtime();

    stamp = timer();
    initialize<<<blocks, BLOCK>>>(g, a, parts);
    finish_kernel();
    init_time = timer() - stamp;
    double rho = collect(parts, scratch, parts_count, 0).x;
    converged = (rho == 0);

    while (!converged && iter < limit) {
        iter++;
        bool sample = trace && iter == TRACE_ITERATION;
        exchange(g, a.p, send_device, recv_device, send_host, recv_host);
        stamp = timer();
        if (sample)
            product<true><<<blocks, BLOCK>>>(g, a, parts, trace);
        else
            product<false><<<blocks, BLOCK>>>(g, a, parts, NULL);
        finish_kernel();
        product_time += timer() - stamp;
        Pair sums = collect(parts, scratch, parts_count, 0);
        if (!isfinite(rho) || !isfinite(sums.x) || rho <= 0 || sums.x <= 0)
            break;
        double alpha = rho/sums.x, pp = sums.y;

        stamp = timer();
        if (sample)
            trial<true><<<blocks, BLOCK>>>(g, a, alpha, parts, trace + blocks);
        else
            trial<false><<<blocks, BLOCK>>>(g, a, alpha, parts, NULL);
        finish_kernel();
        trial_time += timer() - stamp;
        sums = collect(parts, scratch, parts_count, 0);
        double rho_new = sums.x, Jnew = sums.y*hx*hy;
        if (!isfinite(rho_new) || !isfinite(Jnew))
            break;
        if (Jnew > J + 1e-12*fmax(1.0, fabs(J))) {
            exchange(g, a.w, send_device, recv_device, send_host, recv_host);
            stamp = timer();
            restart<<<blocks, BLOCK>>>(g, a, parts);
            finish_kernel();
            restart_time += timer() - stamp;
            sums = collect(parts, scratch, parts_count, 0);
            rho = sums.x; J = sums.y*hx*hy;
            converged = (rho == 0);
            if (converged)
                norm = 0;
            continue;
        }
        stamp = timer();
        if (sample)
            advance<true><<<blocks, BLOCK>>>(g, a, alpha, rho_new/rho, trace + 2 * blocks);
        else
            advance<false><<<blocks, BLOCK>>>(g, a, alpha, rho_new/rho, NULL);
        finish_kernel();
        advance_time += timer() - stamp;
        norm = fabs(alpha)*sqrt(hx*hy*pp);
        rho = rho_new;
        J = Jnew;
        converged = (norm < delta || rho == 0);
    }

    exchange(g, a.w, send_device, recv_device, send_host, recv_host);
    stamp = timer();
    residual<<<blocks, BLOCK>>>(g, a, parts);
    finish_kernel();
    residual_time = timer() - stamp;
    double res = collect(parts, scratch, parts_count, 1).x;
    elapsed = MPI_Wtime() - start;

    if (argc == 5 && converged) {
        double *w = (double *)malloc(bytes);
        if (!w) {
            fprintf(stderr, "Rank %d: not enough host memory\n", rank);
            MPI_Abort(cart, 1);
        }
        stamp = timer();
        CUDA(cudaMemcpy(w, a.w, bytes, cudaMemcpyDeviceToHost));
        d2h_time += timer() - stamp;
        stamp = MPI_Wtime();
        error = save_solution(argv[4], w, M, N, rank, procs, dims);
        free(w);
        io_time = MPI_Wtime() - stamp;
    }

    stamp = timer();
    if (trace) {
        if (save_trace(trace_path, trace, blocks))
            error = 1;
        CUDA(cudaFree(trace));
    }
    CUDA(cudaFreeHost(recv_host)); CUDA(cudaFreeHost(send_host));
    CUDA(cudaFree(recv_device)); CUDA(cudaFree(send_device));
    CUDA(cudaFree(scratch)); CUDA(cudaFree(parts));
    CUDA(cudaFree(a.ap)); CUDA(cudaFree(a.p)); CUDA(cudaFree(a.r));
    CUDA(cudaFree(a.w)); CUDA(cudaFree(a.b)); CUDA(cudaFree(a.d));
    CUDA(cudaDeviceReset());
    MPI_Comm_free(&cart);
    finish_time = timer() - stamp;

    double times[17] = {elapsed, setup_time, init_time, product_time, trial_time,
                       restart_time, advance_time, residual_time, reduce_time,
                       pack_time, unpack_time, d2h_time, h2d_time, halo_time,
                       collective_time, io_time, finish_time};
    double max_times[17];
    MPI_Reduce(times, max_times, 17, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    stamp = timer();
    MPI_Finalize();
    finalize_time = timer() - stamp;
    total_time = timer() - total_start;
    if (rank == 0) {
        printf("mode=mpi_cuda M=%d N=%d procs=%d gpus=%d block=%d px=%d py=%d iterations=%zu "
               "time_s=%.6f step_norm=%.6e residual_inf=%.6e "
               "setup_s=%.6f init_s=%.6f product_s=%.6f trial_s=%.6f "
               "restart_s=%.6f advance_s=%.6f residual_s=%.6f reduce_s=%.6f "
               "pack_s=%.6f unpack_s=%.6f d2h_s=%.6f h2d_s=%.6f "
               "halo_s=%.6f collective_s=%.6f io_s=%.6f finish_s=%.6f "
               "finalize_rank0_s=%.6f total_s=%.6f converged=%d\n",
               M, N, procs, procs, BLOCK, dims[0], dims[1], iter, max_times[0], norm, res,
               max_times[1], max_times[2], max_times[3], max_times[4], max_times[5],
               max_times[6], max_times[7], max_times[8], max_times[9], max_times[10],
               max_times[11], max_times[12], max_times[13], max_times[14], max_times[15],
               max_times[16], finalize_time, total_time, converged);
        if (!converged)
            fprintf(stderr, "Method did not converge\n");
    }
    return error || !converged;
}
