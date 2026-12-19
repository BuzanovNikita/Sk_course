set -uo pipefail
export LC_ALL=C     

LOGS=("$@")
if [ ${#LOGS[@]} -eq 0 ]; then
    LOGS=(hybrid_log_*.out)
fi
if [ ! -e "${LOGS[0]}" ]; then
    echo "Не найдено файлов hybrid_log_*.out" >&2
    exit 1
fi

RAW="results_hybrid.txt"
TXT="tabla3_hybrid.txt"
CSV="tabla3_hybrid.csv"

SEQ400=0.41453850    
SEQ800=1.91990940   

PAT='^[0-9]+;[0-9]+;[0-9]+;[0-9]+;[0-9]+;[0-9]+;[0-9]+;[0-9.eEnaif+-]+;[0-9.eEnaif+-]+$'

grep -hE "$PAT" "${LOGS[@]}" | sort -s -t';' -k1,1n -k2,2n -k3,3n -k4,4n | awk '!seen[$0]++' > "$RAW"

if [ ! -s "$RAW" ]; then
    echo "В журналах не найдено строк результата (программа не дошла до вывода; см. hybrid_log_*.err)" >&2
    exit 1
fi

dups=$(cut -d';' -f1-4 "$RAW" | uniq -d)
if [ -n "$dups" ]; then
    {
        echo "ОШИБКА: повторяющиеся конфигурации (N1;N2;проц.;нити) -- здесь журналы нескольких запусков."
        echo "$dups" | while IFS= read -r key; do
            pat="^${key//;/\\;};"
            echo "  $key:"
            for f in "${LOGS[@]}"; do
                if [ -f "$f" ] && grep -qE "$pat" "$f"; then
                    echo "    $(date -r "$f" '+%d.%m.%Y %H:%M')  $f : $(grep -E "$pat" "$f" | head -1)"
                fi
            done
        done
        echo "Перенесите журналы старого запуска в другую папку (mkdir -p old_logs && mv <файлы> old_logs/) и повторите."
    } >&2
    exit 2
fi

awk -F';' -v seq400="$SEQ400" -v seq800="$SEQ800" -v CSV="$CSV" -v TXT="$TXT" '
BEGIN {
    printf "N1;N2;MPI_procs;OpenMP_threads;Px;Py;iter;T;Uskorenie\n" > CSV
    print "Таблица 3. Результаты расчетов гибридной MPI+OpenMP программы" > TXT
    printf "%-10s  %-12s  %-11s  %-9s  %-11s  %s\n", \
        "Проц.MPI", "Нитей/проц", "Сетка", "Итераций", "Время, с", "Ускорение" > TXT
}
{
    N1=$1; N2=$2; P=$3; T=$4; iter=$7; W=$8; rel=$9
    key=N1 "x" N2
    seq = (key=="400x600") ? seq400 : (key=="800x1200") ? seq800 : 0
    if (W+0 != W) printf "ВНИМАНИЕ: %s, проц.%d, нитей %d: время нечисловое (%s), невязка %s\n", key, P, T, W, rel | "cat 1>&2"
    # Сошедшийся расчет: относительная невязка < 1e-10.
    if (rel !~ /^[0-9]+\.[0-9]+e-[0-9]+$/ || rel+0 >= 1e-10)
        printf "ВНИМАНИЕ: %s, проц.%d, нитей %d: невязка %s после %s итераций -- метод НЕ сошелся\n", key, P, T, rel, iter | "cat 1>&2"
    usk = (seq > 0 && W > 0) ? seq / W : 0
    printf "%d;%d;%d;%d;%d;%d;%d;%s;%.4f\n", N1, N2, P, T, $5, $6, iter, W, usk >> CSV
    u = (seq > 0) ? sprintf("%.4f", usk) : "-"
    printf "%-10d  %-12d  %-11s  %-9d  %-11s  %s\n", P, T, key, iter, W, u >> TXT
}
' "$RAW"

missing=0
for key in "80;80;1;4" "80;80;2;4" \
           "400;600;2;1" "400;600;2;2" "400;600;2;4" "400;600;2;8" \
           "800;1200;4;1" "800;1200;4;2" "800;1200;4;4" "800;1200;4;8"; do
    if ! cut -d';' -f1-4 "$RAW" | grep -qx "$key"; then
        set -- ${key//;/ }
        echo "НЕТ РЕЗУЛЬТАТА: сетка ${1}x${2}, процессов ${3}, нитей ${4} (см. hybrid_log_*.err)" >&2
        missing=1
    fi
done

echo "Записано:"
echo "  $RAW  -- все результаты ($(wc -l < "$RAW" | tr -d ' ') строк)"
echo "  $TXT -- таблица 3 (текст)"
echo "  $CSV -- таблица 3 (CSV)"
[ "$missing" -eq 0 ]
