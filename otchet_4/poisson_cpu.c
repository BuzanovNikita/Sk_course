#ifdef __linux__
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#ifdef __linux__
#include <sched.h>      
#include <string.h>
#include <unistd.h>     
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MPI
#include <mpi.h>
#else
typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef struct { int dummy; } MPI_Status;
#define MPI_COMM_WORLD 0
#define MPI_DOUBLE 0
#define MPI_SUM 0
#define MPI_PROC_NULL (-2)
#define MPI_THREAD_FUNNELED 2
#define MPI_STATUS_IGNORE ((MPI_Status *)0)
#define MPI_MAX 0
static inline int MPI_Init_thread(int *a, char ***b, int c, int d) { (void)a; (void)b; (void)c; (void)d; return 0; }
static inline int MPI_Comm_rank(MPI_Comm c, int *r) { (void)c; *r = 0; return 0; }
static inline int MPI_Comm_size(MPI_Comm c, int *s) { (void)c; *s = 1; return 0; }
static inline int MPI_Cart_create(MPI_Comm c, int n, const int *d, const int *p, int r, MPI_Comm *nc)
             { (void)c; (void)n; (void)d; (void)p; (void)r; *nc = 1; return 0; }
static inline int MPI_Cart_coords(MPI_Comm c, int rk, int n, int *co) { (void)c; (void)rk; (void)n; co[0] = co[1] = 0; return 0; }
static inline int MPI_Cart_shift(MPI_Comm c, int d, int dir, int *a, int *b)
             { (void)c; (void)d; (void)dir; *a = *b = MPI_PROC_NULL; return 0; }
static inline int MPI_Type_vector(int n, int b, int s, MPI_Datatype o, MPI_Datatype *t) { (void)n; (void)b; (void)s; (void)o; *t = 1; return 0; }
static inline int MPI_Type_commit(MPI_Datatype *t) { (void)t; return 0; }
static inline int MPI_Sendrecv(void *sb, int sc, MPI_Datatype st, int d, int stag,
                          void *rb, int rc, MPI_Datatype rt, int s, int rtag, MPI_Comm c, MPI_Status *q)
             { (void)sb; (void)sc; (void)st; (void)d; (void)stag; (void)rb; (void)rc; (void)rt; (void)s; (void)rtag; (void)c; (void)q; return 0; }
static inline int MPI_Allreduce(void *in, void *out, int n, MPI_Datatype t, int op, MPI_Comm c)
             { (void)t; (void)op; (void)c; for (int q = 0; q < n; q++) ((double *)out)[q] = ((double *)in)[q]; return 0; }
static inline int MPI_Finalize(void) { return 0; }
#endif

static double X1 = -2.0, X2 = 2.0;
static double Y1 = -2.0, Y2 = 1.0;

typedef struct { double x, y; } Pt;
typedef struct { Pt p[64]; int n; } Poly;

static double cross2(Pt a, Pt b, Pt c)
{
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

static int inside_hp(Pt a, Pt b, Pt p)
{
    return cross2(a, b, p) >= -1.0e-14;
}

static Pt inter2(Pt a, Pt b, Pt p, Pt q)
{
    Pt res;
    double abx = b.x - a.x, aby = b.y - a.y;
    double pqx = q.x - p.x, pqy = q.y - p.y;
    double den = abx * pqy - aby * pqx;
    if (fabs(den) < 1.0e-30) { res.x = 0.5*(a.x+b.x); res.y = 0.5*(a.y+b.y); return res; }
    double apx = p.x - a.x, apy = p.y - a.y;
    double t = (apx*pqy - apy*pqx) / den;
    res.x = a.x + t*abx; res.y = a.y + t*aby;
    return res;
}

static Poly clip_edge(const Poly *in, Pt es, Pt ee)
{
    Poly out; out.n = 0;
    if (in->n == 0) return out;
    for (int i = 0; i < in->n; ++i) {
        Pt cur = in->p[i], nxt = in->p[(i+1) % in->n];
        int ci = inside_hp(es, ee, cur), ni = inside_hp(es, ee, nxt);
        if (ci && ni) { if (out.n < 64) out.p[out.n++] = nxt; }
        else if (ci && !ni) { if (out.n < 64) out.p[out.n++] = inter2(cur, nxt, es, ee); }
        else if (!ci && ni) {
            if (out.n + 1 < 64) { out.p[out.n++] = inter2(cur, nxt, es, ee); out.p[out.n++] = nxt; }
        }
    }
    return out;
}

static double parea(const Poly *p)
{
    if (p->n < 3) return 0.0;
    double a = 0.0;
    for (int i = 0; i < p->n; ++i) {
        int j = (i+1) % p->n;
        a += p->p[i].x * p->p[j].y - p->p[j].x * p->p[i].y;
    }
    return 0.5 * fabs(a);
}

static double cell_intersection_area(double xmin, double xmax, double ymin, double ymax)
{
    Poly domain;
    domain.n = 5;
    domain.p[0] = (Pt){-2.0, 0.0};
    domain.p[1] = (Pt){ 0.0,-2.0};
    domain.p[2] = (Pt){ 2.0, 0.0};
    domain.p[3] = (Pt){ 1.0, 1.0};
    domain.p[4] = (Pt){-1.0, 1.0};

    Poly cur = domain, nxt;
    Pt a, b;
    a = (Pt){xmin, ymin}; b = (Pt){xmin, ymax}; nxt = clip_edge(&cur, a, b); cur = nxt;
    a = (Pt){xmin, ymax}; b = (Pt){xmax, ymax}; nxt = clip_edge(&cur, a, b); cur = nxt;
    a = (Pt){xmax, ymax}; b = (Pt){xmax, ymin}; nxt = clip_edge(&cur, a, b); cur = nxt;
    a = (Pt){xmax, ymin}; b = (Pt){xmin, ymin}; nxt = clip_edge(&cur, a, b); cur = nxt;
    return parea(&cur);
}

static inline double psi0(double x, double y)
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
    int best_px = 1, best_py = P, found = 0;
    double best_pen = 1e30;
    int nxloc[4096], nyloc[4096], bn[4096] = {0}, by[4096] = {0};

    for (int px = 1; px <= P; px++) {
        if (P % px) continue;
        int py = P / px;
        balance_sizes(N1 - 1, px, nxloc);
        balance_sizes(N2 - 1, py, nyloc);
        double pen = fabs((double)nxloc[0] / nyloc[0] - 1.0);
        int ok = 1;
        for (int i = 0; i < px && ok; i++)
            for (int j = 0; j < py; j++)
                if ((double)nxloc[i] / nyloc[j] < 0.5 || (double)nxloc[i] / nyloc[j] > 2.0) { ok = 0; break; }
        if (ok && pen < best_pen) {
            best_pen = pen; best_px = px; best_py = py; found = 1;
            for (int i = 0; i < px; i++) bn[i] = nxloc[i];
            for (int j = 0; j < py; j++) by[j] = nyloc[j];
        }
    }
    if (!found) { 
        best_pen = 1e30;
        for (int px = 1; px <= P; px++) {
            if (P % px) continue;
            int py = P / px;
            balance_sizes(N1 - 1, px, nxloc);
            balance_sizes(N2 - 1, py, nyloc);
            double pen = fabs((double)nxloc[0] / nyloc[0] - 1.0);
            if (pen < best_pen) {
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

#ifdef _OPENMP
#define OMP_FOR       _Pragma("omp parallel for default(shared) private(i) schedule(static)")
#define OMP_FOR_SUM   _Pragma("omp parallel for default(shared) private(i) reduction(+:sum) schedule(static)")
#define OMP_FOR_K     _Pragma("omp parallel for default(shared) private(kk) schedule(static)")
#define OMP_FOR_INIT  _Pragma("omp parallel for default(shared) private(i_, j_) schedule(static)")
#define OMP_FOR_STAT  _Pragma("omp parallel for default(shared) private(i, j) reduction(+:sum_u, sum_u2) reduction(max:mx) schedule(static)")
#define OMP_FOR_RR    _Pragma("omp parallel for default(shared) private(i, j) reduction(+:rr) schedule(static)")
#else
#define OMP_FOR
#define OMP_FOR_SUM
#define OMP_FOR_K
#define OMP_FOR_INIT
#define OMP_FOR_STAT
#define OMP_FOR_RR
#endif

#define STAGE(acc, stmt) do { double _t = now(); stmt; acc += now() - _t; } while (0)

static double now(void)
{
#ifdef USE_MPI
    return MPI_Wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

static void matvec(int nxs, int nys, double ds1, double ds2,
                   const double *diag, const double *v, double *Av)
{
    int stride = nxs + 2, i, j;
    OMP_FOR
    for (j = 1; j <= nys; j++) {
        for (i = 1; i <= nxs; i++) {
            int k = j * stride + i;
            Av[k] = diag[k] * v[k] - ds1 * (v[k - 1] + v[k + 1])
                                  - ds2 * (v[k - stride] + v[k + stride]);
        }
    }
}

static void exchange_halo(double *v, int nxs, int nys, MPI_Comm cart,
                          int left, int right, int down, int up,
                          MPI_Datatype col_t)
{
    int stride = nxs + 2;
    MPI_Sendrecv(&v[1 * stride + 1], nxs, MPI_DOUBLE, down, 10,
                 &v[0 * stride + 1], nxs, MPI_DOUBLE, down, 11, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&v[nys * stride + 1], nxs, MPI_DOUBLE, up, 12,
                 &v[(nys + 1) * stride + 1], nxs, MPI_DOUBLE, up, 13, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&v[1 * stride + 1], 1, col_t, left, 14,
                 &v[1 * stride + 0], 1, col_t, left, 15, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&v[1 * stride + nxs], 1, col_t, right, 16,
                 &v[1 * stride + (nxs + 1)], 1, col_t, right, 17, cart, MPI_STATUS_IGNORE);
}

static double local_dot(const double *a, const double *b, int nxs, int nys)
{
    int stride = nxs + 2, i, j;
    double sum = 0.0;
    OMP_FOR_SUM
    for (j = 1; j <= nys; j++)
        for (i = 1; i <= nxs; i++) {
            int k = j * stride + i;
            sum += a[k] * b[k];
        }
    return sum;
}

static void allreduce_sum(double *v, int n, MPI_Comm comm, int P)
{
    if (P > 1) {
        double tmp[4];
        MPI_Allreduce(v, tmp, n, MPI_DOUBLE, MPI_SUM, comm);
        for (int q = 0; q < n; q++) v[q] = tmp[q];
    }
}


static void bind_threads_to_cores(int rank)
{
#if defined(_OPENMP) && defined(__linux__)
    int idx_of_core[CPU_SETSIZE];
    cpu_set_t sets[CPU_SETSIZE];
    cpu_set_t allowed, sib;
    int i, c, t, ncores = 0, nallowed = 0, failed = 0;
    long ncpu;
    int nth, *before, *after;
    char name[256];
    gethostname(name, sizeof(name) - 1);         /* имя узла; MPI здесь может отсутствовать */
    name[sizeof(name) - 1] = '\0';

    for (i = 0; i < CPU_SETSIZE; i++) idx_of_core[i] = -1;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu <= 0 || ncpu > CPU_SETSIZE) ncpu = CPU_SETSIZE;
    for (c = 0; c < (int)ncpu; c++) {
        FILE *f;
        char path[256], buf[8192];
        const char *names[2] = { "core_cpus_list", "thread_siblings_list" };
        int key = -1;
        if (!CPU_ISSET(c, &allowed)) continue;
        nallowed++;
        for (i = 0; i < 2 && key < 0; i++) {
            const char *p;
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/%s", c, names[i]);
            f = fopen(path, "r");
            if (!f) continue;
            buf[fread(buf, 1, sizeof(buf) - 1, f)] = '\0';
            fclose(f);
            CPU_ZERO(&sib);
            p = buf;
            while (*p) {
                char *end;
                long a = strtol(p, &end, 10), b = a, q;
                if (end == p) { p++; continue; }
                if (*end == '-') b = strtol(end + 1, &end, 10);
                for (q = a; q <= b && q < CPU_SETSIZE; q++) {
                    CPU_SET((int)q, &sib);
                    if (key < 0 || q < key) key = (int)q;
                }
                p = end;
            }
        }
        if (key < 0) { CPU_ZERO(&sib); CPU_SET(c, &sib); key = c; }
        if (idx_of_core[key] < 0) {
            idx_of_core[key] = ncores;
            CPU_ZERO(&sets[ncores]);
            ncores++;
        }
        CPU_AND(&sib, &sib, &allowed);
        CPU_OR(&sets[idx_of_core[key]], &sets[idx_of_core[key]], &sib);
    }
    if (ncores == 0) return;
    nth = omp_get_max_threads();
    before = (int*)calloc((size_t)nth, sizeof(int));
    after  = (int*)calloc((size_t)nth, sizeof(int));
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        if (tid < nth) before[tid] = sched_getcpu();
    }
#pragma omp parallel reduction(+:failed)
    {
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        int idx = (int)((long long)tid * ncores / nt);
        cpu_set_t cs = sets[idx];
        if (sched_setaffinity(0, sizeof(cs), &cs) != 0) failed++;
        if (tid < nth) after[tid] = sched_getcpu();
    }
    fprintf(stderr, "[rank %d @ %s] нитей OpenMP: %d; в маске процесса %d лог. процессоров, "
                    "%d физ. ядер; привязка %s\n",
            rank, name, nth, nallowed, ncores, failed ? "НЕ УДАЛАСЬ" : "выполнена");
    fprintf(stderr, "[rank %d] процессоры нитей ДО привязки:", rank);
    for (t = 0; t < nth; t++) fprintf(stderr, " %d", before[t]);
    fprintf(stderr, "\n[rank %d] процессоры нитей ПОСЛЕ привязки:", rank);
    for (t = 0; t < nth; t++) fprintf(stderr, " %d", after[t]);
    fprintf(stderr, "\n");
    free(before); free(after);
#else
    (void)rank;
#endif
}

#if defined(USE_MPI) && defined(_OPENMP)
#define VERSION "hybrid"
#elif defined(USE_MPI)
#define VERSION "mpi"
#elif defined(_OPENMP)
#define VERSION "omp"
#else
#define VERSION "seq"
#endif

int main(int argc, char **argv)
{
    int rank = 0, size = 1, provided = 0;
#ifdef USE_MPI
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    (void)provided;
    int P = size;

    int N1 = 80, N2 = 80, maxiter = 1000000;
    double tolerance = 1e-10;
    if (argc >= 3) { N1 = atoi(argv[1]); N2 = atoi(argv[2]); }
    if (argc >= 4) tolerance = atof(argv[3]);
    if (argc >= 5) maxiter = atoi(argv[4]);

    bind_threads_to_cores(rank);

    double h1 = (X2 - X1) / N1, h2 = (Y2 - Y1) / N2;
    double ds1 = 1.0 / (h1 * h1), ds2 = 1.0 / (h2 * h2);
    double hm = h1 > h2 ? h1 : h2;
    double eps_inv = 1.0 / (hm * hm);       

    int Px, Py, i, j;
    long k, kk;
    int nx[4096], ny[4096];
    choose_decompose(P, N1, N2, &Px, &Py, nx, ny);

    MPI_Comm cart;
    int dims[2] = {Px, Py}, periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);
    MPI_Cart_coords(cart, rank, 2, coords);

    int xlo = 0, ylo = 0;
    for (i = 0; i < coords[0]; i++) xlo += nx[i];
    for (j = 0; j < coords[1]; j++) ylo += ny[j];
    int nxs = nx[coords[0]], nys = ny[coords[1]];
    int stride = nxs + 2;
    long L = (long)stride * (nys + 2);
    int ilast = N1 - 1, jlast = N2 - 1;

    MPI_Datatype col_t;
    MPI_Type_vector(nys, 1, stride, MPI_DOUBLE, &col_t);
    MPI_Type_commit(&col_t);
    int left, right, down, up;
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    double t0 = now();
    double *u  = (double*)calloc(L, sizeof(double));
    double *b  = (double*)calloc(L, sizeof(double));
    double *r  = (double*)calloc(L, sizeof(double));
    double *z  = (double*)calloc(L, sizeof(double));
    double *p  = (double*)calloc(L, sizeof(double));
    double *Av = (double*)calloc(L, sizeof(double));
    double *d  = (double*)calloc(L, sizeof(double));
    if (!u || !b || !r || !z || !p || !Av || !d) {
        fprintf(stderr, "Ошибка выделения памяти (%ld МБ на массив)\n", L * 8 / 1048576);
        return 1;
    }
    int gi0 = xlo, gj0 = ylo, i_, j_;
    OMP_FOR_K
    for (k = 0; k < L; k++) d[k] = 1.0;
    OMP_FOR_INIT
    for (j_ = 0; j_ < nys; j_++) {
        int giy = gj0 + j_;
        double y = Y1 + giy * h2;
        for (i_ = 0; i_ < nxs; i_++) {
            int gix = gi0 + i_;
            int kc = (j_ + 1) * stride + (i_ + 1);
            double x = X1 + gix * h1;
            double s = cell_intersection_area(x - 0.5 * h1, x + 0.5 * h1,
                                              y - 0.5 * h2, y + 0.5 * h2) / (h1 * h2);
            if (s < 0.0) s = 0.0;
            if (s > 1.0) s = 1.0;
            double c = (1.0 - s) * eps_inv;
            d[kc] = 2.0 * ds1 + 2.0 * ds2 + c;
            double rhs = s + c * psi0(x, y);
            if (gix == 1)      rhs += ds1 * psi0(x - h1, y);
            if (gix == ilast)  rhs += ds1 * psi0(x + h1, y);
            if (giy == 1)      rhs += ds2 * psi0(x, y - h2);
            if (giy == jlast)  rhs += ds2 * psi0(x, y + h2);
            b[kc] = rhs;
            r[kc] = rhs;                 /* r0 = b − A·u0 = b */
            z[kc] = rhs / d[kc];
            p[kc] = rhs / d[kc];
        }
    }
    double T_init = now() - t0;

    double T_matvec = 0, T_dot = 0, T_update = 0, T_halo = 0, T_allr = 0;
    double in1[1] = { 0.0 }, in2[2] = { 0.0, 0.0 };
    t0 = now();
    STAGE(T_dot, (in1[0] = local_dot(b, b, nxs, nys)));
    STAGE(T_allr, allreduce_sum(in1, 1, cart, P));
    double norm_b = sqrt(in1[0]);
    if (norm_b == 0.0) norm_b = 1.0;
    STAGE(T_dot, (in2[0] = local_dot(r, r, nxs, nys)));
    STAGE(T_dot, (in2[1] = local_dot(r, z, nxs, nys)));
    STAGE(T_allr, allreduce_sum(in2, 2, cart, P));
    double relres = sqrt(in2[0]) / norm_b, rz = in2[1];

    int iter = 0;
    if (relres >= tolerance) {
        for (; iter < maxiter; iter++) {
            if (P > 1) STAGE(T_halo, exchange_halo(p, nxs, nys, cart, left, right, down, up, col_t));
            STAGE(T_matvec, matvec(nxs, nys, ds1, ds2, d, p, Av));

            STAGE(T_dot, (in1[0] = local_dot(p, Av, nxs, nys)));
            STAGE(T_allr, allreduce_sum(in1, 1, cart, P));
            double pAp = in1[0];
            double alpha = pAp < 1e-300 ? 0.0 : rz / pAp;

            STAGE(T_update, {
                OMP_FOR_K
                for (kk = 0; kk < L; kk++) u[kk] += alpha * p[kk];
                OMP_FOR_K
                for (kk = 0; kk < L; kk++) r[kk] -= alpha * Av[kk];
                OMP_FOR_K
                for (kk = 0; kk < L; kk++) z[kk] = r[kk] / d[kk];
            });

            STAGE(T_dot, (in2[0] = local_dot(r, r, nxs, nys)));
            STAGE(T_dot, (in2[1] = local_dot(r, z, nxs, nys)));
            STAGE(T_allr, allreduce_sum(in2, 2, cart, P));
            relres = sqrt(in2[0]) / norm_b;
            if (relres < tolerance) { iter++; break; }

            double rz_new = in2[1];
            double beta = rz < 1e-300 ? 0.0 : rz_new / rz;
            if (fabs(rz) < 1e-300) break;

            STAGE(T_update, {
                OMP_FOR_K
                for (kk = 0; kk < L; kk++) p[kk] = z[kk] + beta * p[kk];
            });
            rz = rz_new;
        }
    }
    double T_solve = now() - t0;

    double sum_u = 0.0, sum_u2 = 0.0, mx = 0.0, rr = 0.0;
    OMP_FOR_STAT
    for (j = 1; j <= nys; j++)
        for (i = 1; i <= nxs; i++) {
            double v = u[j * stride + i];
            sum_u += v;
            sum_u2 += v * v;
            double a = fabs(v);
            if (a > mx) mx = a;
        }
    double gsum[3] = { sum_u, sum_u2, mx };
    if (P > 1) {                                  
        double tmp[3];
        MPI_Allreduce(gsum, tmp, 2, MPI_DOUBLE, MPI_SUM, cart);
        MPI_Allreduce(gsum + 2, tmp + 2, 1, MPI_DOUBLE, MPI_MAX, cart);
        gsum[0] = tmp[0]; gsum[1] = tmp[1]; gsum[2] = tmp[2];
    }
    if (P > 1) exchange_halo(u, nxs, nys, cart, left, right, down, up, col_t);
    matvec(nxs, nys, ds1, ds2, d, u, Av);
    OMP_FOR_RR
    for (j = 1; j <= nys; j++)
        for (i = 1; i <= nxs; i++) {
            int kc = j * stride + i;
            double e = b[kc] - Av[kc];
            rr += e * e;
        }
    double tr[1] = { rr };
    allreduce_sum(tr, 1, cart, P);
    double true_res = sqrt(tr[0]) / norm_b;

    t0 = now();
    free(u); free(b); free(r); free(z); free(p); free(Av); free(d);
#ifdef USE_MPI
    MPI_Finalize();
#endif
    double T_final = now() - t0;

    if (rank == 0) {
        int nth = 1;
#ifdef _OPENMP
        nth = omp_get_max_threads();
#endif
        printf("#version;N1;N2;P;threads;Px;Py;iters;T_init;T_solve;T_final;T_matvec;T_dot;"
               "T_update;T_halo_total;T_halo_wait;T_halo_hidden;T_allreduce;T_h2d;T_d2h;relres;true_res;"
               "sum_u;sum_u2;max_u\n");
        double tv[12] = { T_init, T_solve, T_final, T_matvec, T_dot, T_update,
                          T_halo, T_halo, 0.0, T_allr, 0.0, 0.0 };
        printf("%s;%d;%d;%d;%d;%d;%d;%d", VERSION, N1, N2, P, nth, Px, Py, iter);
        for (int q = 0; q < 12; q++) printf(";%.8f", tv[q]);
        printf(";%.6e;%.6e;%.15e;%.15e;%.15e\n",
               relres, true_res, gsum[0], gsum[1], gsum[2]);
    }
    return 0;
}
