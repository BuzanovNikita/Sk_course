#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static double X1 = -2.0, X2 = 2.0;
static double Y1 = -2.0, Y2 = 1.0;

static inline int in_omega(double x, double y)
{
    return (fabs(x) + fabs(y)) < 2.0 && y < 1.0;
}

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

static void make_domain_poly(Poly *d)
{
    d->n = 5;
    d->p[0] = (Pt){-2.0, 0.0};
    d->p[1] = (Pt){0.0, -2.0};
    d->p[2] = (Pt){2.0, 0.0};
    d->p[3] = (Pt){1.0, 1.0};
    d->p[4] = (Pt){-1.0, 1.0};
}

static double cell_intersection_area(const Poly *domain,
                                     double xmin, double xmax,
                                     double ymin, double ymax)
{
    Poly cur = *domain, nxt;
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
    int base = N / K;
    int extra = N % K;
    int i;
    for (i = 0; i < K; i++)
        sizes[i] = base + (i < extra ? 1 : 0);
}

static int choose_decompose(int P, int N1, int N2,
                            int *Px, int *Py,
                            int *nx, int *ny)
{
    int px, py, found = 0, found_loose = 0;
    double best_pen = 1e30, best_pen_loose = 1e30;
    int best_px = 1, best_py = 1, best_px_l = 1, best_py_l = 1;
    int idx_nx[4096], idx_ny[4096], idx_nx_l[4096], idx_ny_l[4096];

    for (px = 1; px <= P; px++) {
        if (P % px) continue;
        py = P / px;

        int nxloc[4096], nyloc[4096];
        int nxt = N1 - 1, nyt = N2 - 1;
        balance_sizes(nxt, px, nxloc);
        balance_sizes(nyt, py, nyloc);

        double pen = fabs((double)nxloc[0] / nyloc[0] - 1.0);

        int ok = 1, i, j;
        for (i = 0; i < px && ok; i++)
            for (j = 0; j < py; j++) {
                double r = (double)nxloc[i] / nyloc[j];
                if (r < 0.5 || r > 2.0) { ok = 0; break; }
            }
        if (ok) {
            if (pen < best_pen) {
                best_pen = pen;
                best_px = px; best_py = py;
                found = 1;
                for (i = 0; i < px; i++) idx_nx[i] = nxloc[i];
                for (j = 0; j < py; j++) idx_ny[j] = nyloc[j];
            }
        }
        if (pen < best_pen_loose) {
            best_pen_loose = pen;
            best_px_l = px; best_py_l = py;
            found_loose = 1;
            for (i = 0; i < px; i++) idx_nx_l[i] = nxloc[i];
            for (j = 0; j < py; j++) idx_ny_l[j] = nyloc[j];
        }
    }

    if (!found) {
        if (!found_loose) return -1;
        best_px = best_px_l; best_py = best_py_l;
        for (int i = 0; i < best_px; i++) idx_nx[i] = idx_nx_l[i];
        for (int j = 0; j < best_py; j++) idx_ny[j] = idx_ny_l[j];
    }

    *Px = best_px; *Py = best_py;
    for (int i = 0; i < best_px; i++) nx[i] = idx_nx[i];
    for (int j = 0; j < best_py; j++) ny[j] = idx_ny[j];
    return 0;
}

static void matvec(int nxs, int nys,
                   double ds1, double ds2, double *u,
                   const double *c, double *Ap,
                   int lB, int rB, int dB, int uB)
{
    int i, j;
    for (j = 1; j <= nys; j++) {
        for (i = 1; i <= nxs; i++) {
            int k = j * (nxs + 2) + i;
            double val = u[k] * (2.0 * ds1 + 2.0 * ds2 + c[k]);
            if (!(lB && i == 1))       val -= u[k - 1] * ds1;
            if (!(rB && i == nxs))     val -= u[k + 1] * ds1;
            if (!(dB && j == 1))       val -= u[k - (nxs + 2)] * ds2;
            if (!(uB && j == nys))     val -= u[k + (nxs + 2)] * ds2;
            Ap[k] = val;
        }
    }
}

static void exchange_halo(double *u, int nxs, int nys,
                          MPI_Comm cart, int left, int right,
                          int down, int up,
                          MPI_Status *st, MPI_Datatype col_t)
{
    int stride = nxs + 2;
    MPI_Sendrecv(&u[1 * stride + 1], nxs, MPI_DOUBLE, down, 0,
                 &u[0 * stride + 1], nxs, MPI_DOUBLE, down, 0, cart, st);
    MPI_Sendrecv(&u[nys * stride + 1], nxs, MPI_DOUBLE, up, 0,
                 &u[(nys + 1) * stride + 1], nxs, MPI_DOUBLE, up, 0, cart, st);
    MPI_Sendrecv(&u[1 * stride + 1], 1, col_t, left, 0,
                 &u[1 * stride + 0], 1, col_t, left, 0, cart, st);
    MPI_Sendrecv(&u[1 * stride + nxs], 1, col_t, right, 0,
                 &u[1 * stride + (nxs + 1)], 1, col_t, right, 0, cart, st);
}

static double global_dot(const double *a, const double *b,
                         int nxs, int nys, MPI_Comm comm)
{
    double loc = 0.0, glob = 0.0;
    int stride = nxs + 2;
    int i, j;
    for (j = 1; j <= nys; j++)
        for (i = 1; i <= nxs; i++) {
            int k = j * stride + i;
            loc += a[k] * b[k];
        }
    MPI_Allreduce(&loc, &glob, 1, MPI_DOUBLE, MPI_SUM, comm);
    return glob;
}

int main(int argc, char **argv)
{
    int rank, size, provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int N1 = 80, N2 = 80;
    double tolerance = 1e-8;
    int maxiter = 200000;

    if (argc >= 3) {
        N1 = atoi(argv[1]);
        N2 = atoi(argv[2]);
    }
    if (argc >= 4) tolerance = atof(argv[3]);

    double h1 = (X2 - X1) / N1;
    double h2 = (Y2 - Y1) / N2;
    double ds1 = 1.0 / (h1 * h1);
    double ds2 = 1.0 / (h2 * h2);
    double eps_mfo = (h1 > h2 ? h1 : h2);
    eps_mfo = eps_mfo * eps_mfo;
    double eps_inv = 1.0 / eps_mfo;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int P = size;

    int Px, Py, i, j, k;
    int nxt = N1 - 1, nyt = N2 - 1;
    int nx[4096], ny[4096];
    if (choose_decompose(P, N1, N2, &Px, &Py, nx, ny) != 0) {
        if (rank == 0)
            fprintf(stderr, "ОШИБКА: не найдено допустимое разбиение P=%d "
                            "для сетки %dx%d\n", P, N1, N2);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int dims[2] = {Px, Py};
    int periods[2] = {0, 0};
    int coords[2];
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);
    MPI_Cart_coords(cart, rank, 2, coords);

    int xcoord = coords[0], ycoord = coords[1];

    int xlo = 0, ylo = 0;
    for (i = 0; i < xcoord; i++) xlo += nx[i];
    for (j = 0; j < ycoord; j++) ylo += ny[j];

    int nxs = nx[xcoord];
    int nys = ny[ycoord];
    int stride = nxs + 2;
    int L = stride * (nys + 2);

    MPI_Datatype col_t;
    MPI_Type_vector(nys, 1, stride, MPI_DOUBLE, &col_t);
    MPI_Type_commit(&col_t);

    int left, right, down, up;
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    int lB = (left == MPI_PROC_NULL);
    int rB = (right == MPI_PROC_NULL);
    int dB = (down == MPI_PROC_NULL);
    int uB = (up == MPI_PROC_NULL);

    double *u  = (double*)calloc(L, sizeof(double));
    double *c  = (double*)calloc(L, sizeof(double));
    double *b  = (double*)calloc(L, sizeof(double));
    double *u0 = (double*)calloc(L, sizeof(double));
    double *f  = (double*)calloc(L, sizeof(double));
    double *r  = (double*)calloc(L, sizeof(double));
    double *z  = (double*)calloc(L, sizeof(double));
    double *p  = (double*)calloc(L, sizeof(double));
    double *Ap = (double*)calloc(L, sizeof(double));
    double *d  = (double*)calloc(L, sizeof(double));
    if (!u || !c || !b || !u0 || !f || !r || !z || !p || !Ap || !d) {
        if (rank == 0) fprintf(stderr, "Ошибка выделения памяти\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    Poly domain;
    make_domain_poly(&domain);

    for (j = 0; j < nys; j++) {
        int giy = ylo + j;
        for (i = 0; i < nxs; i++) {
            int gix = xlo + i;
            int kk = (j + 1) * stride + (i + 1);
            double x = X1 + gix * h1;
            double y = Y1 + giy * h2;

            double xL = x - 0.5 * h1, xR = x + 0.5 * h1;
            double yL = y - 0.5 * h2, yR = y + 0.5 * h2;
            double s = cell_intersection_area(&domain, xL, xR, yL, yR);

            c[kk]  = (1.0 - s) * eps_inv;
            f[kk]  = s;
            u0[kk] = psi0(x, y);
            b[kk]  = f[kk] + c[kk] * u0[kk];

            d[kk] = 2.0 * ds1 + 2.0 * ds2 + c[kk];

            if (lB && gix == 1)
                b[kk] += psi0(x - h1, y) * ds1;
            if (rB && gix == nxt)
                b[kk] += psi0(x + h1, y) * ds1;
            if (dB && giy == 1)
                b[kk] += psi0(x, y - h2) * ds2;
            if (uB && giy == nyt)
                b[kk] += psi0(x, y + h2) * ds2;
        }
    }

    for (j = 0; j < nys; j++) {
        int giy = ylo + j;
        double y = Y1 + giy * h2;
        if (lB) {
            int kk = (j + 1) * stride + 0;
            double xb = X1 + 0 * h1;
            u[kk] = psi0(xb, y);
        }
        if (rB) {
            int kk = (j + 1) * stride + (nxs + 1);
            double xb = X1 + N1 * h1;
            u[kk] = psi0(xb, y);
        }
    }
    for (i = 0; i < nxs; i++) {
        int gix = xlo + i;
        double x = X1 + gix * h1;
        if (dB) {
            int kk = 0 * stride + (i + 1);
            double yb = Y1 + 0 * h2;
            u[kk] = psi0(x, yb);
        }
        if (uB) {
            int kk = (nys + 1) * stride + (i + 1);
            double yb = Y1 + N2 * h2;
            u[kk] = psi0(x, yb);
        }
    }

    MPI_Status st;

    for (k = 0; k < L; k++) r[k] = b[k];
    for (k = 0; k < L; k++) z[k] = r[k] / d[k];
    for (k = 0; k < L; k++) p[k] = z[k];

    double norm_b = sqrt(global_dot(b, b, nxs, nys, cart));
    if (norm_b == 0.0) norm_b = 1.0;

    double relres = sqrt(global_dot(r, r, nxs, nys, cart)) / norm_b;

    int iter = 0;
    double t0 = MPI_Wtime();
    double rz = global_dot(r, z, nxs, nys, cart);

    if (relres >= tolerance) {
        for (; iter < maxiter; iter++) {
            exchange_halo(p, nxs, nys, cart, left, right, down, up, &st, col_t);
            matvec(nxs, nys, ds1, ds2, p, c, Ap, lB, rB, dB, uB);

            double pAp = global_dot(p, Ap, nxs, nys, cart);
            double alpha = pAp < 1e-300 ? 0.0 : rz / pAp;

            for (k = 0; k < L; k++) u[k] += alpha * p[k];
            for (k = 0; k < L; k++) r[k] -= alpha * Ap[k];
            for (k = 0; k < L; k++) z[k] = r[k] / d[k];

            relres = sqrt(global_dot(r, r, nxs, nys, cart)) / norm_b;
            if (relres < tolerance) { iter++; break; }

            double rz_new = global_dot(r, z, nxs, nys, cart);
            double beta = rz < 1e-300 ? 0.0 : rz_new / rz;
            if (fabs(rz) < 1e-300) break;

            for (k = 0; k < L; k++) p[k] = z[k] + beta * p[k];
            rz = rz_new;
        }
    }

    double t1 = MPI_Wtime();
    double T = t1 - t0;

    if (rank == 0) {
        printf("%d;%d;%d;%d;%d;%d;%.8f;%.3e\n",
               N1, N2, P, Px, Py, iter, T, relres);
    }

    free(u); free(c); free(b); free(u0); free(f);
    free(r); free(z); free(p); free(Ap); free(d);
    MPI_Finalize();
    return 0;
}