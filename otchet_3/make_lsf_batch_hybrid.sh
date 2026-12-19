set -euo pipefail

GRIDS="${GRIDS:-80x80 400x600 800x1200}"
PROCS="${PROCS:-1 2 4}"
THREADS="${THREADS:-1 2 4 8}"
QUEUE="${QUEUE:-normal}"
WALLTIME="${WALLTIME:-0:30}"
TOL="${TOL:-1e-10}"
LSFDIR="${LSFDIR:-lsf_hybrid}"
MPI_MODULE="${MPI_MODULE:-OpenMPI/4.0.0}"
CWD="$(pwd)"

mkdir -p "$LSFDIR"
SUBMIT="$LSFDIR/submit_all.sh"

> "$SUBMIT"
chmod +x "$SUBMIT"
echo "#!/bin/bash" >> "$SUBMIT"
echo "module load $MPI_MODULE" >> "$SUBMIT"
echo "for f in $LSFDIR/exp_*.lsf; do bsub < \"\$f\"; done" >> "$SUBMIT"

for G in $GRIDS; do
    N1="${G%%x*}"; N2="${G##*x}"
    for P in $PROCS; do
        for T in $THREADS; do
            if [ "$G" = "80x80" ] && { [ "$P" -gt 2 ] || [ "$T" -ne 4 ]; }; then
                continue
            fi
            if [ "$G" = "400x600" ] && [ "$P" -ne 2 ]; then
                continue
            fi
            if [ "$G" = "800x1200" ] && [ "$P" -ne 4 ]; then
                continue
            fi
            name="exp_${N1}x${N2}_P${P}_T${T}"
            fn="$LSFDIR/$name.lsf"
            total=$((P * T))
            cat > "$fn" <<EOF
#BSUB -J $name
#BSUB -n $total
#BSUB -W $WALLTIME
#BSUB -q $QUEUE
#BSUB -o hybrid_log_%J.out
#BSUB -e hybrid_log_%J.err
#BSUB -R "span[ptile=$T]"
module load $MPI_MODULE
cd $CWD
export OMP_NUM_THREADS=$T
unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY
{ echo "host=\$(hostname) procs=$P threads=$T cores_requested=$total (ptile=$T)"; \\
  mpiexec --version 2>&1 | head -1; grep Cpus_allowed_list /proc/self/status; } 1>&2
mpiexec -np $P --map-by node --bind-to none ./poisson_hybrid $N1 $N2 $TOL
EOF
        done
    done
done

echo "Сгенерировано: $LSFDIR/exp_*.lsf"
echo "Запуск: bash $SUBMIT"