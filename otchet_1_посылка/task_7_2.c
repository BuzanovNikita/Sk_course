#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_POLYGON_VERTICES 64

typedef struct {
    double x;
    double y;
} Point;

typedef struct {
    Point p[MAX_POLYGON_VERTICES];
    int n;
} Polygon;

typedef struct {
    int nx;
    int ny;
    int n_unknowns;

    double xmin;
    double xmax;
    double ymin;
    double ymax;

    double hx;
    double hy;
    double h;
    double epsilon;

    double *diag;
    double *rhs;
    double *solution;
} Problem;

static Polygon make_domain(void)
{
    Polygon polygon;

    polygon.n = 5;

    polygon.p[0] = (Point){-2.0, 0.0};
    polygon.p[1] = (Point){0.0, -2.0};
    polygon.p[2] = (Point){2.0, 0.0};
    polygon.p[3] = (Point){1.0, 1.0};
    polygon.p[4] = (Point){-1.0, 1.0};

    return polygon;
}

static double cross(Point a, Point b, Point c)
{
    return (b.x - a.x) * (c.y - a.y)
         - (b.y - a.y) * (c.x - a.x);
}

static int inside_edge(Point a, Point b, Point p)
{
    return cross(a, b, p) >= -1.0e-14;
}

static Point intersection(Point a, Point b, Point p, Point q)
{
    Point result;

    double abx = b.x - a.x;
    double aby = b.y - a.y;
    double pqx = q.x - p.x;
    double pqy = q.y - p.y;

    double denominator = abx * pqy - aby * pqx;

    if (fabs(denominator) < 1.0e-30) {
        result.x = 0.5 * (a.x + b.x);
        result.y = 0.5 * (a.y + b.y);
        return result;
    }

    double apx = p.x - a.x;
    double apy = p.y - a.y;

    double t = (apx * pqy - apy * pqx) / denominator;

    result.x = a.x + t * abx;
    result.y = a.y + t * aby;

    return result;
}

static Polygon clip_polygon(
    const Polygon *input,
    Point edge_start,
    Point edge_end
)
{
    Polygon output;
    output.n = 0;

    if (input->n == 0) {
        return output;
    }

    for (int i = 0; i < input->n; ++i) {
        Point current = input->p[i];
        Point next = input->p[(i + 1) % input->n];

        int current_inside =
            inside_edge(edge_start, edge_end, current);

        int next_inside =
            inside_edge(edge_start, edge_end, next);

        if (current_inside && next_inside) {
            if (output.n < MAX_POLYGON_VERTICES) {
                output.p[output.n++] = next;
            }
        } else if (current_inside && !next_inside) {
            if (output.n < MAX_POLYGON_VERTICES) {
                output.p[output.n++] =
                    intersection(
                        current,
                        next,
                        edge_start,
                        edge_end
                    );
            }
        } else if (!current_inside && next_inside) {
            if (output.n + 1 < MAX_POLYGON_VERTICES) {
                output.p[output.n++] =
                    intersection(
                        current,
                        next,
                        edge_start,
                        edge_end
                    );

                output.p[output.n++] = next;
            }
        }
    }

    return output;
}

static double polygon_area(const Polygon *polygon)
{
    double area = 0.0;

    if (polygon->n < 3) {
        return 0.0;
    }

    for (int i = 0; i < polygon->n; ++i) {
        int j = (i + 1) % polygon->n;

        area +=
            polygon->p[i].x * polygon->p[j].y
            - polygon->p[j].x * polygon->p[i].y;
    }

    return 0.5 * fabs(area);
}

static double cell_intersection_area(
    const Polygon *domain,
    double xmin,
    double xmax,
    double ymin,
    double ymax
)
{
    Polygon current;
    Polygon next;

    Point a;
    Point b;

    current = *domain;

    a = (Point){xmin, ymin};
    b = (Point){xmin, ymax};
    next = clip_polygon(&current, a, b);
    current = next;

    a = (Point){xmin, ymax};
    b = (Point){xmax, ymax};
    next = clip_polygon(&current, a, b);
    current = next;

    a = (Point){xmax, ymax};
    b = (Point){xmax, ymin};
    next = clip_polygon(&current, a, b);
    current = next;

    a = (Point){xmax, ymin};
    b = (Point){xmin, ymin};
    next = clip_polygon(&current, a, b);
    current = next;

    return polygon_area(&current);
}

static int index_of(const Problem *problem, int i, int j)
{
    return (j - 1) * (problem->nx - 1) + (i - 1);
}

static double coordinate_x(const Problem *problem, int i)
{
    return problem->xmin + i * problem->hx;
}

static double coordinate_y(const Problem *problem, int j)
{
    return problem->ymin + j * problem->hy;
}

static double boundary_value(double x, double y)
{
    return sin(x + y);
}

static void build_problem(
    Problem *problem,
    const Polygon *domain
)
{
    int nx = problem->nx;
    int ny = problem->ny;

    double hx = problem->hx;
    double hy = problem->hy;

    double cell_area = hx * hy;
    double inverse_hx2 = 1.0 / (hx * hx);
    double inverse_hy2 = 1.0 / (hy * hy);

#pragma omp parallel for collapse(2) schedule(static)
    for (int j = 1; j < ny; ++j) {
        for (int i = 1; i < nx; ++i) {
            int k = index_of(problem, i, j);

            double x = coordinate_x(problem, i);
            double y = coordinate_y(problem, j);

            double cell_xmin = x - 0.5 * hx;
            double cell_xmax = x + 0.5 * hx;
            double cell_ymin = y - 0.5 * hy;
            double cell_ymax = y + 0.5 * hy;

            double inside_area =
                cell_intersection_area(
                    domain,
                    cell_xmin,
                    cell_xmax,
                    cell_ymin,
                    cell_ymax
                );

            if (inside_area < 0.0) {
                inside_area = 0.0;
            }

            if (inside_area > cell_area) {
                inside_area = cell_area;
            }

            double inside_fraction =
                inside_area / cell_area;

            double outside_fraction =
                1.0 - inside_fraction;

            double coefficient =
                outside_fraction / problem->epsilon;

            double rhs =
                inside_fraction
                + coefficient * boundary_value(x, y);

            if (i == 1) {
                rhs +=
                    inverse_hx2
                    * boundary_value(
                        coordinate_x(problem, 0),
                        y
                    );
            }

            if (i == nx - 1) {
                rhs +=
                    inverse_hx2
                    * boundary_value(
                        coordinate_x(problem, nx),
                        y
                    );
            }

            if (j == 1) {
                rhs +=
                    inverse_hy2
                    * boundary_value(
                        x,
                        coordinate_y(problem, 0)
                    );
            }

            if (j == ny - 1) {
                rhs +=
                    inverse_hy2
                    * boundary_value(
                        x,
                        coordinate_y(problem, ny)
                    );
            }

            problem->diag[k] =
                2.0 * inverse_hx2
                + 2.0 * inverse_hy2
                + coefficient;

            problem->rhs[k] = rhs;
            problem->solution[k] = 0.0;
        }
    }
}

static void apply_operator(
    const Problem *problem,
    const double *vector,
    double *result
)
{
    int nx = problem->nx;
    int ny = problem->ny;

    double inverse_hx2 =
        1.0 / (problem->hx * problem->hx);

    double inverse_hy2 =
        1.0 / (problem->hy * problem->hy);

#pragma omp parallel for collapse(2) schedule(static)
    for (int j = 1; j < ny; ++j) {
        for (int i = 1; i < nx; ++i) {
            int k = index_of(problem, i, j);

            double value =
                problem->diag[k] * vector[k];

            if (i > 1) {
                value -=
                    inverse_hx2
                    * vector[index_of(problem, i - 1, j)];
            }

            if (i < nx - 1) {
                value -=
                    inverse_hx2
                    * vector[index_of(problem, i + 1, j)];
            }

            if (j > 1) {
                value -=
                    inverse_hy2
                    * vector[index_of(problem, i, j - 1)];
            }

            if (j < ny - 1) {
                value -=
                    inverse_hy2
                    * vector[index_of(problem, i, j + 1)];
            }

            result[k] = value;
        }
    }
}

static double dot_product(
    const double *a,
    const double *b,
    int n
)
{
    double result = 0.0;

#pragma omp parallel for reduction(+:result) schedule(static)
    for (int i = 0; i < n; ++i) {
        result += a[i] * b[i];
    }

    return result;
}

static double norm_vector(const double *a, int n)
{
    return sqrt(dot_product(a, a, n));
}

static int solve_pcg(
    Problem *problem,
    double tolerance,
    int max_iterations,
    double *relative_residual
)
{
    int n = problem->n_unknowns;

    double *r = calloc((size_t)n, sizeof(double));
    double *z = calloc((size_t)n, sizeof(double));
    double *p = calloc((size_t)n, sizeof(double));
    double *ap = calloc((size_t)n, sizeof(double));

    if (r == NULL || z == NULL || p == NULL || ap == NULL) {
        fprintf(stderr, "memory allocation error\n");

        free(r);
        free(z);
        free(p);
        free(ap);

        return -1;
    }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        problem->solution[i] = 0.0;
        r[i] = problem->rhs[i];
    }

    double rhs_norm =
        norm_vector(problem->rhs, n);

    if (rhs_norm == 0.0) {
        rhs_norm = 1.0;
    }

    *relative_residual =
        norm_vector(r, n) / rhs_norm;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        z[i] = r[i] / problem->diag[i];
        p[i] = z[i];
    }

    double rz_old =
        dot_product(r, z, n);

    if (*relative_residual < tolerance) {
        free(r);
        free(z);
        free(p);
        free(ap);

        return 0;
    }

    int iterations = 0;

    for (iterations = 0;
         iterations < max_iterations;
         ++iterations) {
        apply_operator(problem, p, ap);

        double denominator =
            dot_product(p, ap, n);

        if (fabs(denominator) < 1.0e-30) {
            fprintf(
                stderr,
                "PCG denominator is too small\n"
            );

            break;
        }

        double alpha =
            rz_old / denominator;

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            problem->solution[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        *relative_residual =
            norm_vector(r, n) / rhs_norm;

        if (*relative_residual < tolerance) {
            ++iterations;
            break;
        }

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            z[i] = r[i] / problem->diag[i];
        }

        double rz_new =
            dot_product(r, z, n);

        if (fabs(rz_old) < 1.0e-30) {
            break;
        }

        double beta =
            rz_new / rz_old;

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }

        rz_old = rz_new;
    }

    free(r);
    free(z);
    free(p);
    free(ap);

    return iterations;
}

static void save_solution(
    const Problem *problem,
    const char *filename
)
{
    FILE *file = fopen(filename, "w");

    if (file == NULL) {
        fprintf(
            stderr,
            "cannot open output file: %s\n",
            filename
        );

        return;
    }

    fprintf(file, "x,y,u,inside\n");

    for (int j = 0; j <= problem->ny; ++j) {
        double y = coordinate_y(problem, j);

        for (int i = 0; i <= problem->nx; ++i) {
            double x = coordinate_x(problem, i);
            double value;

            if (i == 0 ||
                i == problem->nx ||
                j == 0 ||
                j == problem->ny) {
                value = boundary_value(x, y);
            } else {
                value =
                    problem->solution[
                        index_of(problem, i, j)
                    ];
            }

            int inside =
                (fabs(x) + fabs(y) < 2.0)
                && (y < 1.0);

            fprintf(
                file,
                "%.16e,%.16e,%.16e,%d\n",
                x,
                y,
                value,
                inside
            );
        }
    }

    fclose(file);
}

static void destroy_problem(Problem *problem)
{
    free(problem->diag);
    free(problem->rhs);
    free(problem->solution);

    problem->diag = NULL;
    problem->rhs = NULL;
    problem->solution = NULL;
}

static int run_case(
    int nx,
    int ny,
    int threads,
    double tolerance,
    int save_csv
)
{
    Problem problem;

    memset(&problem, 0, sizeof(problem));

    omp_set_num_threads(threads);

    problem.nx = nx;
    problem.ny = ny;

    problem.xmin = -2.0;
    problem.xmax = 2.0;
    problem.ymin = -2.0;
    problem.ymax = 1.0;

    problem.hx =
        (problem.xmax - problem.xmin)
        / (double)nx;

    problem.hy =
        (problem.ymax - problem.ymin)
        / (double)ny;

    problem.h =
        fmax(problem.hx, problem.hy);

    problem.epsilon =
        problem.h * problem.h;

    problem.n_unknowns =
        (nx - 1) * (ny - 1);

    size_t n =
        (size_t)problem.n_unknowns;

    problem.diag =
        calloc(n, sizeof(double));

    problem.rhs =
        calloc(n, sizeof(double));

    problem.solution =
        calloc(n, sizeof(double));

    if (problem.diag == NULL ||
        problem.rhs == NULL ||
        problem.solution == NULL) {
        fprintf(stderr, "memory allocation error\n");

        destroy_problem(&problem);

        return EXIT_FAILURE;
    }

    Polygon domain =
        make_domain();

    double assembly_start =
        omp_get_wtime();

    build_problem(&problem, &domain);

    double assembly_time =
        omp_get_wtime() - assembly_start;

    double solve_start =
        omp_get_wtime();

    double relative_residual = 0.0;

    int iterations =
        solve_pcg(
            &problem,
            tolerance,
            problem.n_unknowns,
            &relative_residual
        );

    double solve_time =
        omp_get_wtime() - solve_start;

    char filename[256];

    snprintf(
        filename,
        sizeof(filename),
        "solution_%dx%d_omp%d.csv",
        nx,
        ny,
        threads
    );

    if (save_csv) {
        save_solution(&problem, filename);
    }

    printf(
        "threads=%d "
        "grid=%dx%d "
        "unknowns=%d "
        "iterations=%d "
        "assembly_time=%.8f "
        "solve_time=%.8f "
        "relative_residual=%.8e "
        "csv=%s\n",
        threads,
        nx,
        ny,
        problem.n_unknowns,
        iterations,
        assembly_time,
        solve_time,
        relative_residual,
        save_csv ? filename : "no"
    );

    destroy_problem(&problem);

    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 6) {
        fprintf(
            stderr,
            "usage: %s nx ny threads [tolerance] [save_csv]\n",
            argv[0]
        );

        return EXIT_FAILURE;
    }

    int nx = atoi(argv[1]);
    int ny = atoi(argv[2]);
    int threads = atoi(argv[3]);

    double tolerance = 1.0e-8;
    int save_csv = 0;

    if (argc >= 5) {
        tolerance = atof(argv[4]);
    }

    if (argc >= 6) {
        save_csv = atoi(argv[5]);
    }

    if (nx < 2 ||
        ny < 2 ||
        threads < 1 ||
        tolerance <= 0.0) {
        fprintf(stderr, "invalid parameters\n");
        return EXIT_FAILURE;
    }

    printf(
        "OpenMP version\n"
        "grid=%dx%d\n"
        "threads=%d\n"
        "tolerance=%.8e\n"
        "max_threads=%d\n",
        nx,
        ny,
        threads,
        tolerance,
        omp_get_max_threads()
    );

    return run_case(
        nx,
        ny,
        threads,
        tolerance,
        save_csv
    );
}