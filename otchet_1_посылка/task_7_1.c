#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define MAX_POLY_VERTICES 32

typedef struct {
    double x;
    double y;
} Point;

typedef struct {
    Point p[MAX_POLY_VERTICES];
    int n;
} Polygon;

typedef struct {
    int nx;
    int ny;

    double xmin;
    double xmax;
    double ymin;
    double ymax;

    double hx;
    double hy;
    double h;
    double penalty_epsilon;

    int n_unknowns;

    double *diag;
    double *rhs;
    double *solution;
    double *coefficient;
} Problem;



static Polygon create_domain_polygon(void)
{
    Polygon polygon;

    polygon.n = 5;

    polygon.p[0].x = -2.0;
    polygon.p[0].y =  0.0;

    polygon.p[1].x =  0.0;
    polygon.p[1].y = -2.0;

    polygon.p[2].x =  2.0;
    polygon.p[2].y =  0.0;

    polygon.p[3].x =  1.0;
    polygon.p[3].y =  1.0;

    polygon.p[4].x = -1.0;
    polygon.p[4].y =  1.0;

    return polygon;
}


static double cross_product(Point a, Point b, Point c)
{
    return (b.x - a.x) * (c.y - a.y)
         - (b.y - a.y) * (c.x - a.x);
}


static int is_inside_half_plane(
    Point edge_start,
    Point edge_end,
    Point point
)
{
    const double eps = 1.0e-14;

    return cross_product(edge_start, edge_end, point) >= -eps;
}


static Point line_intersection(
    Point a,
    Point b,
    Point p,
    Point q
)
{
    Point result;

    double ab_x = b.x - a.x;
    double ab_y = b.y - a.y;

    double pq_x = q.x - p.x;
    double pq_y = q.y - p.y;

    double denominator = ab_x * pq_y - ab_y * pq_x;

    if (fabs(denominator) < 1.0e-30) {
        result.x = 0.5 * (a.x + b.x);
        result.y = 0.5 * (a.y + b.y);
        return result;
    }

    double ap_x = p.x - a.x;
    double ap_y = p.y - a.y;

    double t = (ap_x * pq_y - ap_y * pq_x) / denominator;

    result.x = a.x + t * ab_x;
    result.y = a.y + t * ab_y;

    return result;
}


static Polygon clip_polygon_by_edge(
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
            is_inside_half_plane(edge_start, edge_end, current);

        int next_inside =
            is_inside_half_plane(edge_start, edge_end, next);

        if (current_inside && next_inside) {
            if (output.n < MAX_POLY_VERTICES) {
                output.p[output.n++] = next;
            }
        } else if (current_inside && !next_inside) {
            if (output.n < MAX_POLY_VERTICES) {
                output.p[output.n++] =
                    line_intersection(
                        current,
                        next,
                        edge_start,
                        edge_end
                    );
            }
        } else if (!current_inside && next_inside) {
            if (output.n + 1 < MAX_POLY_VERTICES) {
                output.p[output.n++] =
                    line_intersection(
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
    if (polygon->n < 3) {
        return 0.0;
    }

    double area = 0.0;

    for (int i = 0; i < polygon->n; ++i) {
        int j = (i + 1) % polygon->n;

        area += polygon->p[i].x * polygon->p[j].y
              - polygon->p[j].x * polygon->p[i].y;
    }

    return fabs(area) * 0.5;
}


static double intersection_area_with_cell(
    const Polygon *domain,
    double xmin,
    double xmax,
    double ymin,
    double ymax
)
{
    Polygon current = *domain;
    Polygon next;

    Point p1;
    Point p2;

    p1.x = xmin;
    p1.y = ymin;

    p2.x = xmin;
    p2.y = ymax;

    next = clip_polygon_by_edge(&current, p1, p2);
    current = next;

    p1.x = xmin;
    p1.y = ymax;

    p2.x = xmax;
    p2.y = ymax;

    next = clip_polygon_by_edge(&current, p1, p2);
    current = next;

    p1.x = xmax;
    p1.y = ymax;

    p2.x = xmax;
    p2.y = ymin;

    next = clip_polygon_by_edge(&current, p1, p2);
    current = next;

    p1.x = xmax;
    p1.y = ymin;

    p2.x = xmin;
    p2.y = ymin;

    next = clip_polygon_by_edge(&current, p1, p2);
    current = next;

    return polygon_area(&current);
}


static int unknown_index(
    const Problem *problem,
    int i,
    int j
)
{
    return (j - 1) * (problem->nx - 1) + (i - 1);
}


static double grid_x(const Problem *problem, int i)
{
    return problem->xmin + i * problem->hx;
}


static double grid_y(const Problem *problem, int j)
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

    for (int j = 1; j < ny; ++j) {
        for (int i = 1; i < nx; ++i) {
            int k = unknown_index(problem, i, j);

            double x = grid_x(problem, i);
            double y = grid_y(problem, j);

            double cell_xmin = x - 0.5 * hx;
            double cell_xmax = x + 0.5 * hx;
            double cell_ymin = y - 0.5 * hy;
            double cell_ymax = y + 0.5 * hy;

            double inside_area =
                intersection_area_with_cell(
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

            double c =
                outside_fraction /
                problem->penalty_epsilon;

            double f = inside_fraction;

            double u0 = boundary_value(x, y);

            problem->coefficient[k] = c;

            problem->diag[k] =
                2.0 * inverse_hx2
                + 2.0 * inverse_hy2
                + c;

            double rhs_value = f + c * u0;

            if (i == 1) {
                rhs_value +=
                    inverse_hx2 *
                    boundary_value(
                        grid_x(problem, 0),
                        y
                    );
            }

            if (i == nx - 1) {
                rhs_value +=
                    inverse_hx2 *
                    boundary_value(
                        grid_x(problem, nx),
                        y
                    );
            }

            if (j == 1) {
                rhs_value +=
                    inverse_hy2 *
                    boundary_value(
                        x,
                        grid_y(problem, 0)
                    );
            }

            if (j == ny - 1) {
                rhs_value +=
                    inverse_hy2 *
                    boundary_value(
                        x,
                        grid_y(problem, ny)
                    );
            }

            problem->rhs[k] = rhs_value;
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

    for (int j = 1; j < ny; ++j) {
        for (int i = 1; i < nx; ++i) {
            int k = unknown_index(problem, i, j);

            double value =
                problem->diag[k] * vector[k];

            if (i > 1) {
                int kl =
                    unknown_index(problem, i - 1, j);

                value -= inverse_hx2 * vector[kl];
            }

            if (i < nx - 1) {
                int kr =
                    unknown_index(problem, i + 1, j);

                value -= inverse_hx2 * vector[kr];
            }

            if (j > 1) {
                int kb =
                    unknown_index(problem, i, j - 1);

                value -= inverse_hy2 * vector[kb];
            }

            if (j < ny - 1) {
                int kt =
                    unknown_index(problem, i, j + 1);

                value -= inverse_hy2 * vector[kt];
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

    for (int i = 0; i < n; ++i) {
        result += a[i] * b[i];
    }

    return result;
}


static double vector_norm(
    const double *a,
    int n
)
{
    return sqrt(dot_product(a, a, n));
}


static int solve_pcg(
    Problem *problem,
    double tolerance,
    int max_iterations,
    double *final_relative_residual
)
{
    int n = problem->n_unknowns;

    double *r = calloc((size_t)n, sizeof(double));
    double *z = calloc((size_t)n, sizeof(double));
    double *p = calloc((size_t)n, sizeof(double));
    double *ap = calloc((size_t)n, sizeof(double));

    if (r == NULL || z == NULL || p == NULL || ap == NULL) {
        fprintf(stderr, "Ошибка выделения памяти в PCG\n");

        free(r);
        free(z);
        free(p);
        free(ap);

        return -1;
    }

    for (int i = 0; i < n; ++i) {
        problem->solution[i] = 0.0;
    }

    for (int i = 0; i < n; ++i) {
        r[i] = problem->rhs[i];
    }

    double norm_rhs = vector_norm(problem->rhs, n);

    if (norm_rhs == 0.0) {
        norm_rhs = 1.0;
    }

    double initial_residual =
        vector_norm(r, n);

    double relative_residual =
        initial_residual / norm_rhs;

    for (int i = 0; i < n; ++i) {
        z[i] = r[i] / problem->diag[i];
        p[i] = z[i];
    }

    double rz_old =
        dot_product(r, z, n);

    if (relative_residual < tolerance) {
        *final_relative_residual = relative_residual;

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
                "PCG остановлен: слишком маленький знаменатель\n"
            );
            break;
        }

        double alpha =
            rz_old / denominator;

        for (int i = 0; i < n; ++i) {
            problem->solution[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        double residual =
            vector_norm(r, n);

        relative_residual =
            residual / norm_rhs;

        if (relative_residual < tolerance) {
            ++iterations;
            break;
        }

        for (int i = 0; i < n; ++i) {
            z[i] = r[i] / problem->diag[i];
        }

        double rz_new =
            dot_product(r, z, n);

        if (fabs(rz_old) < 1.0e-30) {
            break;
        }

        double beta = rz_new / rz_old;

        for (int i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }

        rz_old = rz_new;
    }

    *final_relative_residual = relative_residual;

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
            "Не удалось открыть файл %s\n",
            filename
        );
        return;
    }

    fprintf(file, "x,y,u,inside\n");

    for (int j = 0; j <= problem->ny; ++j) {
        double y = grid_y(problem, j);

        for (int i = 0; i <= problem->nx; ++i) {
            double x = grid_x(problem, i);

            double u;

            if (i == 0 ||
                i == problem->nx ||
                j == 0 ||
                j == problem->ny) {

                u = boundary_value(x, y);

            } else {
                int k =
                    unknown_index(problem, i, j);

                u = problem->solution[k];
            }

            int inside =
                (fabs(x) + fabs(y) < 2.0 - 1.0e-12)
                && (y < 1.0 - 1.0e-12);

            fprintf(
                file,
                "%.16e,%.16e,%.16e,%d\n",
                x,
                y,
                u,
                inside
            );
        }
    }

    fclose(file);
}


static double wall_time_seconds(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);

    return (double)ts.tv_sec
         + 1.0e-9 * (double)ts.tv_nsec;
}


static void destroy_problem(Problem *problem)
{
    free(problem->diag);
    free(problem->rhs);
    free(problem->solution);
    free(problem->coefficient);

    problem->diag = NULL;
    problem->rhs = NULL;
    problem->solution = NULL;
    problem->coefficient = NULL;
}


static int run_case(
    int nx,
    int ny,
    double tolerance
)
{
    Problem problem;
    memset(&problem, 0, sizeof(problem));

    problem.nx = nx;
    problem.ny = ny;

    problem.xmin = -2.0;
    problem.xmax =  2.0;
    problem.ymin = -2.0;
    problem.ymax =  1.0;

    problem.hx =
        (problem.xmax - problem.xmin)
        / (double)nx;

    problem.hy =
        (problem.ymax - problem.ymin)
        / (double)ny;

    problem.h =
        fmax(problem.hx, problem.hy);

    problem.penalty_epsilon =
        problem.h * problem.h;

    problem.n_unknowns =
        (nx - 1) * (ny - 1);

    problem.diag =
        calloc(
            (size_t)problem.n_unknowns,
            sizeof(double)
        );

    problem.rhs =
        calloc(
            (size_t)problem.n_unknowns,
            sizeof(double)
        );

    problem.solution =
        calloc(
            (size_t)problem.n_unknowns,
            sizeof(double)
        );

    problem.coefficient =
        calloc(
            (size_t)problem.n_unknowns,
            sizeof(double)
        );

    if (problem.diag == NULL ||
        problem.rhs == NULL ||
        problem.solution == NULL ||
        problem.coefficient == NULL) {

        fprintf(
            stderr,
            "Ошибка выделения памяти для сетки %dx%d\n",
            nx,
            ny
        );

        destroy_problem(&problem);

        return EXIT_FAILURE;
    }

    Polygon domain =
        create_domain_polygon();

    double assembly_start =
        wall_time_seconds();

    build_problem(&problem, &domain);

    double assembly_time =
        wall_time_seconds() - assembly_start;

    int max_iterations =
        problem.n_unknowns;

    double final_relative_residual = 0.0;

    double solve_start =
        wall_time_seconds();

    int iterations =
        solve_pcg(
            &problem,
            tolerance,
            max_iterations,
            &final_relative_residual
        );

    double solve_time =
        wall_time_seconds() - solve_start;

    char filename[256];

    snprintf(
        filename,
        sizeof(filename),
        "solution_%dx%d.csv",
        nx,
        ny
    );

    save_solution(&problem, filename);

    printf(
        "grid=%dx%d "
        "unknowns=%d "
        "hx=%.8e "
        "hy=%.8e "
        "epsilon=%.8e "
        "iterations=%d "
        "assembly_time=%.6f "
        "solve_time=%.6f "
        "relative_residual=%.8e "
        "file=%s\n",
        nx,
        ny,
        problem.n_unknowns,
        problem.hx,
        problem.hy,
        problem.penalty_epsilon,
        iterations,
        assembly_time,
        solve_time,
        final_relative_residual,
        filename
    );

    destroy_problem(&problem);

    return EXIT_SUCCESS;
}


int main(int argc, char **argv)
{
    double tolerance = 1.0e-10;

    if (argc == 1) {
        printf(
            "Последовательное решение варианта 7\n"
            "Область: |x| + |y| < 2, y < 1\n\n"
        );

        run_case(20, 20, tolerance);
        run_case(40, 40, tolerance);
        run_case(80, 80, tolerance);

        return EXIT_SUCCESS;
    }

    if (argc == 3 || argc == 4) {
        int nx = atoi(argv[1]);
        int ny = atoi(argv[2]);

        if (nx < 2 || ny < 2) {
            fprintf(
                stderr,
                "nx и ny должны быть не меньше 2\n"
            );
            return EXIT_FAILURE;
        }

        if (argc == 4) {
            tolerance = atof(argv[3]);

            if (tolerance <= 0.0) {
                fprintf(
                    stderr,
                    "tolerance должна быть положительной\n"
                );
                return EXIT_FAILURE;
            }
        }

        return run_case(nx, ny, tolerance);
    }

    fprintf(
        stderr,
        "Использование:\n"
        "  %s                  # сетки 20x20, 40x40, 80x80\n"
        "  %s nx ny            # одна сетка\n"
        "  %s nx ny tolerance  # одна сетка и невязка\n",
        argv[0],
        argv[0],
        argv[0]
    );

    return EXIT_FAILURE;
}