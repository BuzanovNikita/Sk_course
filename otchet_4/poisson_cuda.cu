#ifdef CPU_EMU
#include "cuda_emu.h"          
#define ST static thread_local 
#else
#include <cuda_runtime.h>
#define ST static
#define LAUNCH(kern, grid, block, stream, ...) \
            kern<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)
#endif

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define X1 (-2.0)
#define X2 (2.0)
#define Y1 (-2.0)
#define Y2 (1.0)

#define TPB        256         
#define MAX_BLOCKS 8192       
#define DOT_BLOCKS 1024        
#define NT         (DOT_BLOCKS * TPB) 
#define NDIR       4          

#ifdef CPU_EMU
#define HD
#else
#define HD __host__ __device__
#endif

static void cuda_check(cudaError_t err, const char *what, int line)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "Ошибка CUDA в %s (строка %d): %s\n", what, line, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 4);
    }
}
#define CU(x) cuda_check((x), #x, __LINE__)


struct Pt   { double x, y; };
struct Poly { Pt p[16]; int n; };

HD static inline double cross2(Pt a, Pt b, Pt c)
{
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

HD static inline int inside_hp(Pt a, Pt b, Pt p)
{
    return cross2(a, b, p) >= -1.0e-14;
}

HD static inline Pt inter2(Pt a, Pt b, Pt p, Pt q)
{
    Pt res;
    double abx = b.x - a.x, aby = b.y - a.y;
    double pqx = q.x - p.x, pqy = q.y - p.y;
    double den = abx * pqy - aby * pqx;
    if (fabs(den) < 1.0e-30) { res.x = 0.5 * (a.x + b.x); res.y = 0.5 * (a.y + b.y); return res; }
    double apx = p.x - a.x, apy = p.y - a.y;
    double t = (apx * pqy - apy * pqx) / den;
    res.x = a.x + t * abx; res.y = a.y + t * aby;
    return res;
}

HD static inline Pt mkpt(double x, double y)
{
    Pt r; r.x = x; r.y = y; return r;
}

HD static inline Poly clip_edge(const Poly *in, Pt es, Pt ee)
{
    Poly out; out.n = 0;
    if (in->n == 0) return out;
    for (int i = 0; i < in->n; ++i) {
        Pt cur = in->p[i], nxt = in->p[(i + 1) % in->n];
        int ci = inside_hp(es, ee, cur), ni = inside_hp(es, ee, nxt);
        if (ci && ni) { if (out.n < 16) out.p[out.n++] = nxt; }
        else if (ci && !ni) { if (out.n < 16) out.p[out.n++] = inter2(cur, nxt, es, ee); }
        else if (!ci && ni) {
            if (out.n + 1 < 16) { out.p[out.n++] = inter2(cur, nxt, es, ee); out.p[out.n++] = nxt; }
        }
    }
    return out;
}

HD static inline double parea(const Poly *p)
{
    if (p->n < 3) return 0.0;
    double a = 0.0;
    for (int i = 0; i < p->n; ++i) {
        int j = (i + 1) % p->n;
        a += p->p[i].x * p->p[j].y - p->p[j].x * p->p[i].y;
    }
    return 0.5 * fabs(a);
}

HD static inline double cell_intersection_area(double xmin, double xmax, double ymin, double ymax)
{
    Poly domain;
    domain.n = 5;
    domain.p[0] = mkpt(-2.0,  0.0);
    domain.p[1] = mkpt( 0.0, -2.0);
    domain.p[2] = mkpt( 2.0,  0.0);
    domain.p[3] = mkpt( 1.0,  1.0);
    domain.p[4] = mkpt(-1.0,  1.0);

    Poly cur = domain, nxt;
    nxt = clip_edge(&cur, mkpt(xmin, ymin), mkpt(xmin, ymax)); cur = nxt;
    nxt = clip_edge(&cur, mkpt(xmin, ymax), mkpt(xmax, ymax)); cur = nxt;
    nxt = clip_edge(&cur, mkpt(xmax, ymax), mkpt(xmax, ymin)); cur = nxt;
    nxt = clip_edge(&cur, mkpt(xmax, ymin), mkpt(xmin, ymin)); cur = nxt;
    return parea(&cur);
}

HD static inline double psi0(double x, double y)
{
    return sin(x + y);
}


static void balance_sizes(int N, int K, int *sizes)
{
    int base = N / K, extra = N % K;
    for (int i = 0; i < K; i++)
        sizes[i] = base + (i < extra ? 1 : 0);
}

static void choose_decompose(int P, int N1, int N2, int *Px, int *Py, int *nx, int *ny)
{
    int best_px = 1, best_py = P;
    double best_pen = 1e300;
    int nxloc[4096], nyloc[4096], bn[4096], by[4096];

    for (int pass = 0; pass < 2 && best_pen > 1e299; pass++) {
        for (int px = 1; px <= P; px++) {
            if (P % px) continue;
            int py = P / px;
            balance_sizes(N1 - 1, px, nxloc);
            balance_sizes(N2 - 1, py, nyloc);
            double pen = fabs((double)nxloc[0] / nyloc[0] - 1.0);
            int ok = 1;
            if (pass == 0)
                for (int i = 0; i < px && ok; i++)
                    for (int j = 0; j < py; j++)
                        if ((double)nxloc[i] / nyloc[j] < 0.5 || (double)nxloc[i] / nyloc[j] > 2.0) { ok = 0; break; }
            if (ok && pen < best_pen) {
                best_pen = pen; best_px = px; best_py = py;
                for (int i = 0; i < px; i++) bn[i] = nxloc[i];
                for (int j = 0; j < py; j++) by[j] = nyloc[j];
            }
        }
    }
    *Px = best_px; *Py = best_py;
    for (int i = 0; i < best_px; i++) nx[i] = bn[i];
    for (int j = 0; j < best_py; j++) ny[j] = by[j];
}

HD static inline int rowidx(long q, double inv_nx)
{
    return (int)((double)q * inv_nx + 0.25 * inv_nx);
}

HD static inline long k_of(long q, int j, int stride)
{
    return q + 2L * j + stride + 1;
}

#define GRID_STRIDE(q, n) \
    for (long q = (long)blockIdx.x * blockDim.x + threadIdx.x; q < (n); \
         q += (long)gridDim.x * blockDim.x)

__global__ void k_assemble(double *d, double *b, long n, int nxs,
                           int gi0, int gj0, int ilast, int jlast,
                           double h1, double h2, double ds1, double ds2, double eps_inv)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    GRID_STRIDE(q, n) {
        int j_ = rowidx(q, inv_nx), i_ = (int)(q - (long)j_ * nxs);
        int gix = gi0 + i_, giy = gj0 + j_;
        long k = k_of(q, j_, stride);
        double x = X1 + gix * h1, y = Y1 + giy * h2;
        double s = cell_intersection_area(x - 0.5 * h1, x + 0.5 * h1,
                                          y - 0.5 * h2, y + 0.5 * h2) / (h1 * h2);
        if (s < 0.0) s = 0.0;
        if (s > 1.0) s = 1.0;
        double c = (1.0 - s) * eps_inv;
        d[k] = 2.0 * ds1 + 2.0 * ds2 + c;
        double rhs = s + c * psi0(x, y);
        if (gix == 1)     rhs += ds1 * psi0(x - h1, y);
        if (gix == ilast) rhs += ds1 * psi0(x + h1, y);
        if (giy == 1)     rhs += ds2 * psi0(x, y - h2);
        if (giy == jlast) rhs += ds2 * psi0(x, y + h2);
        b[k] = rhs;
    }
}

__global__ void k_precond(const double *r, const double *d, double *z, double *p,
                          long n, int nxs)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    GRID_STRIDE(q, n) {
        long k = k_of(q, rowidx(q, inv_nx), stride);
        double v = r[k] / d[k];
        z[k] = v;
        p[k] = v;
    }
}

__global__ void k_matvec(const double *v, const double *d, double *Av,
                         long n, int nxs, int nys, double ds1, double ds2, int part)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    GRID_STRIDE(q, n) {
        int j_ = rowidx(q, inv_nx);
        if (part != 0) {
            int i_ = (int)(q - (long)j_ * nxs);
            int inner = (i_ > 0 && i_ < nxs - 1 && j_ > 0 && j_ < nys - 1);
            if ((part == 1) != (inner != 0)) continue;
        }
        long k = k_of(q, j_, stride);
        Av[k] = d[k] * v[k] - ds1 * (v[k - 1] + v[k + 1])
                            - ds2 * (v[k - stride] + v[k + stride]);
    }
}

__global__ void k_update(const double *p, const double *Ap, const double *d, double alpha,
                         double *u, double *r, double *z, long n, int nxs)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    GRID_STRIDE(q, n) {
        long k = k_of(q, rowidx(q, inv_nx), stride);
        u[k] += alpha * p[k];
        r[k] -= alpha * Ap[k];
        z[k] = r[k] / d[k];
    }
}

__global__ void k_pdir(const double *z, double beta, double *p, long n, int nxs)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    GRID_STRIDE(q, n) {
        long k = k_of(q, rowidx(q, inv_nx), stride);
        p[k] = z[k] + beta * p[k];
    }
}

__global__ void k_dot(const double *a, const double *b, const double *c, const double *e,
                      double *partial, long n, int nxs, int nvec)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    double s0 = 0.0, s1 = 0.0;
    GRID_STRIDE(q, n) {
        long k = k_of(q, rowidx(q, inv_nx), stride);
        s0 += a[k] * b[k];
        if (nvec == 2) s1 += c[k] * e[k];
    }
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    partial[t] = s0;
    if (nvec == 2) partial[t + NT] = s1;
}

__global__ void k_stats(const double *u, double *partial, long n, int nxs)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    GRID_STRIDE(q, n) {
        long k = k_of(q, rowidx(q, inv_nx), stride);
        double v = u[k];
        s0 += v;
        s1 += v * v;
        s2 = fmax(s2, fabs(v));
    }
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    partial[t] = s0;
    partial[t + NT] = s1;
    partial[t + 2 * NT] = s2;
}


__global__ void k_reduce_block(const double *partial, double *scratch, int nvec, int max_last)
{
    int t = threadIdx.x;
    for (int v = 0; v < nvec; v++) {
        const double *pd = partial + (long)v * NT;
        int ismax = (max_last && v == nvec - 1);
        double s = 0.0;
        for (int m = t; m < NT; m += TPB)
            s = ismax ? fmax(s, pd[m]) : s + pd[m];
        scratch[v * TPB + t] = s;
    }
}

__global__ void k_reduce_final(const double *scratch, double *out, int nvec, int max_last)
{
    if (threadIdx.x != 0) return;
    for (int v = 0; v < nvec; v++) {
        int ismax = (max_last && v == nvec - 1);
        double s = 0.0;
        for (int m = 0; m < TPB; m++)
            s = ismax ? fmax(s, scratch[v * TPB + m]) : s + scratch[v * TPB + m];
        out[v] = s;
    }
}

__global__ void k_residual(const double *b, const double *Av, double *e, long n, int nxs)
{
    double inv_nx = 1.0 / nxs;
    int stride = nxs + 2;
    GRID_STRIDE(q, n) {
        long k = k_of(q, rowidx(q, inv_nx), stride);
        e[k] = b[k] - Av[k];
    }
}


ST int    g_nxs;
ST long   g_n;
ST double *d_partial, *d_scratch, *d_out, *h_out;
ST cudaStream_t stream;
ST cudaEvent_t evM[3], evW[2], evQ[2], evU[2], evC, evD[4];
ST double g_tdot, g_td2h;

static int blocks_for(long n)
{
    long nbk = (n + TPB - 1) / TPB;
    return (int)(nbk < MAX_BLOCKS ? nbk : MAX_BLOCKS);
}


static void dev_dot(const double *a, const double *b, const double *c, const double *e, int nvec)
{
    float ms;
    cudaEventRecord(evU[0], stream);
    LAUNCH(k_dot, dim3(DOT_BLOCKS), dim3(TPB), stream,
           a, b, c, e, d_partial, g_n, g_nxs, nvec);
    LAUNCH(k_reduce_block, dim3(1), dim3(TPB), stream, d_partial, d_scratch, nvec, 0);
    LAUNCH(k_reduce_final, dim3(1), dim3(1), stream, d_scratch, d_out, nvec, 0);
    cudaEventRecord(evU[1], stream);
    CU(cudaMemcpyAsync(h_out, d_out, (size_t)nvec * 8, cudaMemcpyDeviceToHost, stream));
    cudaEventRecord(evC, stream);
    CU(cudaStreamSynchronize(stream));
    CU(cudaEventElapsedTime(&ms, evU[0], evU[1])); g_tdot += ms * 1e-3;
    CU(cudaEventElapsedTime(&ms, evU[1], evC));    g_td2h += ms * 1e-3;
}

static void allreduce_sum(double *v, int n, MPI_Comm comm, int P)
{
    if (P > 1) {
        double tmp[4];
        MPI_Allreduce(v, tmp, n, MPI_DOUBLE, MPI_SUM, comm);
        for (int q = 0; q < n; q++) v[q] = tmp[q];
    }
}


ST int    nb[NDIR], nlen[NDIR], is_row[NDIR], tag_[NDIR];
ST long   send_off[NDIR], recv_off[NDIR];
ST double *hsend[NDIR], *hrecv[NDIR];
ST MPI_Request rq[NDIR];
ST int nrq;

static void copy_line(void *dst, size_t dpitch, const void *src, size_t spitch,
                      size_t width, size_t height, cudaMemcpyKind kind)
{
    CU(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream));
}

static void halo_begin(const double *dv, MPI_Comm cart)
{
    nrq = 0;
    for (int dir = 0; dir < NDIR; dir++)
        if (nb[dir] != MPI_PROC_NULL)
            MPI_Irecv(hrecv[dir], nlen[dir], MPI_DOUBLE, nb[dir], tag_[dir], cart, &rq[nrq++]);
    cudaEventRecord(evD[0], stream);
    for (int dir = 0; dir < NDIR; dir++) {
        if (nb[dir] == MPI_PROC_NULL) continue;
        if (is_row[dir]) copy_line(hsend[dir], (size_t)nlen[dir] * 8, dv + send_off[dir],
                                   (size_t)(g_nxs + 2) * 8, (size_t)nlen[dir] * 8, 1,
                                   cudaMemcpyDeviceToHost);
        else              copy_line(hsend[dir], 8, dv + send_off[dir],
                                   (size_t)(g_nxs + 2) * 8, 8, (size_t)nlen[dir],
                                   cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(evD[1], stream);
}

static double halo_end(double *dv, MPI_Comm cart)
{
    MPI_Request srq[NDIR];
    int ns = 0;
    double ta = MPI_Wtime();
    CU(cudaEventSynchronize(evD[1]));                
    for (int dir = 0; dir < NDIR; dir++)
        if (nb[dir] != MPI_PROC_NULL)
            MPI_Isend(hsend[dir], nlen[dir], MPI_DOUBLE, nb[dir], tag_[dir], cart, &srq[ns++]);
    MPI_Waitall(nrq, rq, MPI_STATUSES_IGNORE);
    cudaEventRecord(evD[2], stream);
    for (int dir = 0; dir < NDIR; dir++) {
        if (nb[dir] == MPI_PROC_NULL) continue;
        if (is_row[dir]) copy_line(dv + recv_off[dir], (size_t)(g_nxs + 2) * 8, hrecv[dir],
                                   (size_t)nlen[dir] * 8, (size_t)nlen[dir] * 8, 1,
                                   cudaMemcpyHostToDevice);
        else              copy_line(dv + recv_off[dir], (size_t)(g_nxs + 2) * 8, hrecv[dir],
                                   8, 8, (size_t)nlen[dir], cudaMemcpyHostToDevice);
    }
    cudaEventRecord(evD[3], stream);
    MPI_Waitall(ns, srq, MPI_STATUSES_IGNORE);
    return MPI_Wtime() - ta;
}


#ifdef CPU_EMU
int cuda_program_main(int argc, char **argv)
#else
int main(int argc, char **argv)
#endif
{
    int rank, size, provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    (void)provided;
    int P = size;

    int N1 = 20000, N2 = 15000, maxiter = 1000000;
    double tolerance = 1e-10;
    if (argc >= 3) { N1 = atoi(argv[1]); N2 = atoi(argv[2]); }
    if (argc >= 4) tolerance = atof(argv[3]);
    if (argc >= 5) maxiter = atoi(argv[4]);

    int ndev = 0;
    CU(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        fprintf(stderr, "[rank %d] ГПУ не найдены\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 5);
    }
    MPI_Comm shm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_ENV, &shm);
    int local_rank = 0;
    MPI_Comm_rank(shm, &local_rank);
    int dev = local_rank % ndev;
    CU(cudaSetDevice(dev));
    struct cudaDeviceProp prop;
    CU(cudaGetDeviceProperties(&prop, dev));

    double h1 = (X2 - X1) / N1, h2 = (Y2 - Y1) / N2;
    double ds1 = 1.0 / (h1 * h1), ds2 = 1.0 / (h2 * h2);
    double hm = h1 > h2 ? h1 : h2;
    double eps_inv = 1.0 / (hm * hm);       

    int Px, Py, nx[4096], ny[4096];
    choose_decompose(P, N1, N2, &Px, &Py, nx, ny);
    MPI_Comm cart;
    int dims[2] = {Px, Py}, periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);
    MPI_Cart_coords(cart, rank, 2, coords);
    int xlo = 0, ylo = 0;
    for (int i = 0; i < coords[0]; i++) xlo += nx[i];
    for (int j = 0; j < coords[1]; j++) ylo += ny[j];

    int nxs = nx[coords[0]], nys = ny[coords[1]], stride = nxs + 2;
    long n = (long)nxs * nys, L = (long)stride * (nys + 2);
    size_t bytes = (size_t)L * 8;
    size_t need = 6 * bytes + (size_t)NT * 4 * 8 + TPB * 4 * 8;
    size_t free_b = 0, total_b = 0;
    CU(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr, "[rank %d] ГПУ %d: %s, cc %d.%d, память всего %.2f ГБ, свободно %.2f ГБ; "
                    "подобласть %dx%d, требуется %.2f ГБ\n",
            rank, dev, prop.name, prop.major, prop.minor, total_b / 1e9, free_b / 1e9,
            nxs, nys, need / 1e9);
    if (need > free_b) {
        if (rank == 0)
            fprintf(stderr, "ОШИБКА: недостаточно памяти ГПУ для сетки %dx%d. Уменьшите размер "
                            "сетки (N2 = 0.75*N1 сохраняет пропорции области).\n", N1, N2);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    g_nxs = nxs; g_n = n;

    double t0 = MPI_Wtime();
    double *d_u, *d_r, *d_z, *d_p, *d_Ap, *d_d;
    CU(cudaMalloc(&d_u,  bytes)); CU(cudaMalloc(&d_r,  bytes)); CU(cudaMalloc(&d_z, bytes));
    CU(cudaMalloc(&d_p,  bytes)); CU(cudaMalloc(&d_Ap, bytes)); CU(cudaMalloc(&d_d, bytes));
    CU(cudaMalloc(&d_partial, (size_t)NT * 4 * 8));
    CU(cudaMalloc(&d_scratch, (size_t)TPB * 4 * 8));
    CU(cudaMalloc(&d_out, (size_t)4 * 8));
    CU(cudaHostAlloc(&h_out, 4 * 8, cudaHostAllocDefault));
    CU(cudaStreamCreate(&stream));
    for (int i = 0; i < 3; i++) CU(cudaEventCreate(&evM[i]));
    for (int i = 0; i < 2; i++) { CU(cudaEventCreate(&evW[i])); CU(cudaEventCreate(&evQ[i]));
                                  CU(cudaEventCreate(&evU[i])); }
    for (int i = 0; i < 4; i++) CU(cudaEventCreate(&evD[i]));
    CU(cudaEventCreate(&evC));

    int left, right, down, up;
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);
    nb[0] = down;  nb[1] = up;    nb[2] = left;  nb[3] = right;
    nlen[0] = nxs; nlen[1] = nxs; nlen[2] = nys; nlen[3] = nys;
    is_row[0] = 1; is_row[1] = 1; is_row[2] = 0; is_row[3] = 0;
    tag_[0] = 10;  tag_[1] = 10;  tag_[2] = 11;  tag_[3] = 11;   /* вертикаль / горизонталь */
    send_off[0] = 1 * stride + 1;        recv_off[0] = 0 * stride + 1;
    send_off[1] = nys * stride + 1;      recv_off[1] = (nys + 1) * stride + 1;
    send_off[2] = 1 * stride + 1;        recv_off[2] = 1 * stride + 0;
    send_off[3] = 1 * stride + nxs;      recv_off[3] = 1 * stride + (nxs + 1);
    for (int dir = 0; dir < NDIR; dir++)
        if (nb[dir] != MPI_PROC_NULL) {
            CU(cudaHostAlloc(&hsend[dir], (size_t)nlen[dir] * 8, cudaHostAllocDefault));
            CU(cudaHostAlloc(&hrecv[dir], (size_t)nlen[dir] * 8, cudaHostAllocDefault));
        }

    int blocks = blocks_for(n);
    dim3 block(TPB), grid((unsigned)blocks), one(1);
    /* нули в фиктивных ячейках — краевые условия Дирихле */
    CU(cudaMemsetAsync(d_u, 0, bytes, stream));  CU(cudaMemsetAsync(d_r, 0, bytes, stream));
    CU(cudaMemsetAsync(d_z, 0, bytes, stream));  CU(cudaMemsetAsync(d_p, 0, bytes, stream));
    CU(cudaMemsetAsync(d_Ap, 0, bytes, stream)); CU(cudaMemsetAsync(d_d, 0, bytes, stream));
    LAUNCH(k_assemble, grid, block, stream,
           d_d, d_r, n, nxs, xlo, ylo, N1 - 1, N2 - 1, h1, h2, ds1, ds2, eps_inv);
    LAUNCH(k_precond, grid, block, stream, d_r, d_d, d_z, d_p, n, nxs);   /* r0 = b */
    CU(cudaStreamSynchronize(stream));
    double T_init = MPI_Wtime() - t0;

    double T_matvec = 0, T_update = 0, T_halo_total = 0, T_halo_wait = 0, T_halo_hidden = 0,
           T_allr = 0, T_h2d = 0, t;
    float ms;
    t0 = MPI_Wtime();
    double in1[1] = { 0.0 }, in2[2] = { 0.0, 0.0 };
    dev_dot(d_r, d_r, NULL, NULL, 1);
    in1[0] = h_out[0];
    t = MPI_Wtime(); allreduce_sum(in1, 1, cart, P); T_allr += MPI_Wtime() - t;
    double norm_b = sqrt(in1[0]);
    if (norm_b == 0.0) norm_b = 1.0;
    dev_dot(d_r, d_r, d_r, d_z, 2);
    in2[0] = h_out[0]; in2[1] = h_out[1];
    t = MPI_Wtime(); allreduce_sum(in2, 2, cart, P); T_allr += MPI_Wtime() - t;
    double relres = sqrt(in2[0]) / norm_b, rz = in2[1];

    int iter = 0, have_pdir = 0;
    if (relres >= tolerance) {
        for (; iter < maxiter; iter++) {
            if (have_pdir) {                        
                CU(cudaEventSynchronize(evQ[1]));
                CU(cudaEventElapsedTime(&ms, evQ[0], evQ[1])); T_update += ms * 1e-3;
            }
            cudaEventRecord(evM[0], stream);
            double w = 0.0;                           
            if (P > 1) {
                halo_begin(d_p, cart);
                LAUNCH(k_matvec, grid, block, stream, d_p, d_d, d_Ap, n, nxs, nys, ds1, ds2, 1);
                cudaEventRecord(evM[1], stream);
                w = halo_end(d_p, cart);
                T_halo_total += w;
                LAUNCH(k_matvec, grid, block, stream, d_p, d_d, d_Ap, n, nxs, nys, ds1, ds2, 2);
            } else {
                LAUNCH(k_matvec, grid, block, stream, d_p, d_d, d_Ap, n, nxs, nys, ds1, ds2, 0);
            }
            cudaEventRecord(evM[2], stream);

            dev_dot(d_p, d_Ap, NULL, NULL, 1);       
            in1[0] = h_out[0];
            t = MPI_Wtime(); allreduce_sum(in1, 1, cart, P); T_allr += MPI_Wtime() - t;
            CU(cudaEventElapsedTime(&ms, evM[0], evM[2])); T_matvec += ms * 1e-3;
            if (P > 1) {
                double inner, hid;
                CU(cudaEventElapsedTime(&ms, evM[0], evM[1])); inner = ms * 1e-3;
                CU(cudaEventElapsedTime(&ms, evD[0], evD[1])); g_td2h += ms * 1e-3;
                CU(cudaEventElapsedTime(&ms, evD[2], evD[3])); T_h2d += ms * 1e-3;
                hid = inner < w ? inner : w;
                T_halo_hidden += hid;
                T_halo_wait += w - hid;
            }
            double pAp = in1[0];
            double alpha = pAp < 1e-300 ? 0.0 : rz / pAp;

            cudaEventRecord(evW[0], stream);
            LAUNCH(k_update, grid, block, stream, d_p, d_Ap, d_d, alpha, d_u, d_r, d_z, n, nxs);
            cudaEventRecord(evW[1], stream);
            dev_dot(d_r, d_r, d_r, d_z, 2);
            in2[0] = h_out[0]; in2[1] = h_out[1];
            t = MPI_Wtime(); allreduce_sum(in2, 2, cart, P); T_allr += MPI_Wtime() - t;
            CU(cudaEventElapsedTime(&ms, evW[0], evW[1])); T_update += ms * 1e-3;
            relres = sqrt(in2[0]) / norm_b;
            if (relres < tolerance) { iter++; break; }

            double rz_new = in2[1];
            double beta = rz < 1e-300 ? 0.0 : rz_new / rz;
            if (fabs(rz) < 1e-300) break;

            cudaEventRecord(evQ[0], stream);
            LAUNCH(k_pdir, grid, block, stream, d_z, beta, d_p, n, nxs);
            cudaEventRecord(evQ[1], stream);
            have_pdir = 1;
            rz = rz_new;
        }
    }
    CU(cudaStreamSynchronize(stream));
    double T_solve = MPI_Wtime() - t0;
    double T_dot = g_tdot, T_d2h = g_td2h;


    LAUNCH(k_assemble, grid, block, stream,
           d_d, d_z, n, nxs, xlo, ylo, N1 - 1, N2 - 1, h1, h2, ds1, ds2, eps_inv);
    if (P > 1) { halo_begin(d_u, cart); halo_end(d_u, cart); }
    LAUNCH(k_matvec, grid, block, stream, d_u, d_d, d_Ap, n, nxs, nys, ds1, ds2, 0);
    LAUNCH(k_residual, grid, block, stream, d_z, d_Ap, d_r, n, nxs);
    dev_dot(d_r, d_r, NULL, NULL, 1);
    double tr = h_out[0];
    allreduce_sum(&tr, 1, cart, P);
    double true_res = sqrt(tr) / norm_b;

    LAUNCH(k_stats, dim3(DOT_BLOCKS), block, stream, d_u, d_partial, n, nxs);
    LAUNCH(k_reduce_block, one, block, stream, d_partial, d_scratch, 3, 1);
    LAUNCH(k_reduce_final, one, dim3(1), stream, d_scratch, d_out, 3, 1);
    CU(cudaMemcpyAsync(h_out, d_out, 3 * 8, cudaMemcpyDeviceToHost, stream));
    CU(cudaStreamSynchronize(stream));
    double gsum[3] = { h_out[0], h_out[1], h_out[2] };
    if (P > 1) {                                 
        double tmp[3];
        MPI_Allreduce(gsum, tmp, 2, MPI_DOUBLE, MPI_SUM, cart);
        MPI_Allreduce(gsum + 2, tmp + 2, 1, MPI_DOUBLE, MPI_MAX, cart);
        gsum[0] = tmp[0]; gsum[1] = tmp[1]; gsum[2] = tmp[2];
    }

    t0 = MPI_Wtime();
    CU(cudaFree(d_u)); CU(cudaFree(d_r)); CU(cudaFree(d_z));
    CU(cudaFree(d_p)); CU(cudaFree(d_Ap)); CU(cudaFree(d_d));
    CU(cudaFree(d_partial)); CU(cudaFree(d_scratch)); CU(cudaFree(d_out));
    CU(cudaFreeHost(h_out));
    for (int dir = 0; dir < NDIR; dir++)
        if (nb[dir] != MPI_PROC_NULL) { CU(cudaFreeHost(hsend[dir])); CU(cudaFreeHost(hrecv[dir])); }
    CU(cudaStreamDestroy(stream));
    for (int i = 0; i < 3; i++) CU(cudaEventDestroy(evM[i]));
    for (int i = 0; i < 2; i++) { CU(cudaEventDestroy(evW[i])); CU(cudaEventDestroy(evQ[i]));
                                  CU(cudaEventDestroy(evU[i])); }
    for (int i = 0; i < 4; i++) CU(cudaEventDestroy(evD[i]));
    CU(cudaEventDestroy(evC));
    CU(cudaDeviceReset());
    MPI_Finalize();
    double T_final = MPI_Wtime() - t0;

    if (rank == 0) {
        printf("#version;N1;N2;P;threads;Px;Py;iters;T_init;T_solve;T_final;T_matvec;T_dot;"
               "T_update;T_halo_total;T_halo_wait;T_halo_hidden;T_allreduce;T_h2d;T_d2h;relres;true_res;"
               "sum_u;sum_u2;max_u\n");
        double tv[12] = { T_init, T_solve, T_final, T_matvec, T_dot, T_update,
                          T_halo_total, T_halo_wait, T_halo_hidden, T_allr, T_h2d, T_d2h };
        printf("cuda;%d;%d;%d;%d;%d;%d;%d", N1, N2, P, 1, Px, Py, iter);
        for (int q = 0; q < 12; q++) printf(";%.8f", tv[q]);
        printf(";%.6e;%.6e;%.15e;%.15e;%.15e\n",
               relres, true_res, gsum[0], gsum[1], gsum[2]);
    }
    return 0;
}
