#!/bin/bash
set -uo pipefail

LOGS=("$@")
if [ ${#LOGS[@]} -eq 0 ]; then
    LOGS=(mpi_log_*.out)
fi
if [ ! -e "${LOGS[0]}" ]; then
    echo "Не найдено файлов mpi_log_*.out" >&2
    exit 1
fi

RAW="results_mpi.txt"
TXT="tabla2_mpi.txt"
CSV="tabla2_mpi.csv"

grep -hE '^[0-9]+;[0-9]+;[0-9]+;[0-9]+;[0-9]+;[0-9]+;[-0-9.eE]+;[-0-9.eE]+$' "${LOGS[@]}" \
    | sort -u -t';' -k1,1n -k2,2n -k3,3n > "$RAW"

if [ ! -s "$RAW" ]; then
    echo "В логах не найдено результатов" >&2
    exit 1
fi

declare -A SEQ
while IFS=';' read -r N1 N2 P _ _ _ T _; do
    if [ "$P" = "1" ]; then
        SEQ["${N1}x${N2}"]="$T"
    fi
done < "$RAW"

: > "$TXT"
: > "$CSV"

{
    printf "Таблица 2. Результаты расчетов MPI-программы\n"
    printf "%-24s %-14s %-12s %-20s %s\n" \
        "Кол-во процессов MPI" "Число точек сетки" "Число итераций" "Время решения, с" "Ускорение"
    printf "%-24s %-14s %-12s %-20s %s\n" \
        "-----------------------" "--------------" "------------" "-------------------" "--------"
} > "$TXT"

printf "Кол-во процессов MPI;Число точек сетки (N1xN2);Число итераций;Время решения, с;Ускорение\n" > "$CSV"

while IFS=';' read -r N1 N2 P _ _ IT T _; do
    g="${N1}x${N2}"
    seq_t="${SEQ[$g]:-}"
    if [ "$P" = "1" ]; then
        sp="1.000"
    elif awk -v a="$seq_t" 'BEGIN{exit(a==0 || a=="")}'; then
        sp=$(awk -v a="$seq_t" -v t="$T" 'BEGIN{printf "%.3f", a/t}')
    else
        sp="?"
    fi
    printf "%-24s %-14s %-12s %-20s %s\n" "$P" "$g" "$IT" "$T" "$sp" >> "$TXT"
    printf "%s;%s;%s;%s;%s\n" "$P" "$g" "$IT" "$T" "$sp" >> "$CSV"
done < "$RAW"

echo "Записано:"
echo "  $RAW   -- все результаты"
echo "  $TXT   -- таблица 2 (текст)"
echo "  $CSV   -- таблица 2 (CSV)"