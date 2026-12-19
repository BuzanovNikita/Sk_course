set -uo pipefail
OUT="${1:-results_cuda.csv}"
shift || true
LOGS=("$@")
if [ ${#LOGS[@]} -eq 0 ]; then LOGS=(log_*.out); fi

HEADER="version;N1;N2;P;threads;Px;Py;iters;T_init;T_solve;T_final;T_matvec;T_dot;T_update;T_halo_total;T_halo_wait;T_halo_hidden;T_allreduce;T_h2d;T_d2h;relres;true_res;sum_u;sum_u2;max_u"
echo "$HEADER" > "$OUT"
n=0
for f in "${LOGS[@]}"; do
    [ -e "$f" ] || continue
    line=$(grep -E '^(seq|omp|mpi|hybrid|cuda);' "$f" | tail -1)
    if [ -n "$line" ]; then
        echo "$line" >> "$OUT"
        n=$((n + 1))
    else
        echo "ВНИМАНИЕ: в $f нет строки результата (см. ${f%.out}.err)" >&2
    fi
done
sort -t';' -k2,2n -k3,3n -k1,1 -k4,4n "$OUT" -o "$OUT"
echo "Записано $n результатов в $OUT"
