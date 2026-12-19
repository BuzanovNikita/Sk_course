#!/bin/bash
set -euo pipefail

GRIDS="${GRIDS:-400x600 800x1200}"
PROCS="${PROCS:-1 2 4 8 16}"
QUEUE="${QUEUE:-normal}"
WALLTIME="${WALLTIME:-0:30}"
TOL="${TOL:-1e-10}"
LSFDIR="${LSFDIR:-lsf}"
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
        name="exp_${N1}x${N2}_P${P}"
        fn="$LSFDIR/$name.lsf"
        cat > "$fn" <<EOF
#BSUB -J $name
#BSUB -n $P
#BSUB -W $WALLTIME
#BSUB -q $QUEUE
#BSUB -o mpi_log_%J.out
#BSUB -e mpi_log_%J.err
#BSUB -R "span[hosts=1]"
module load $MPI_MODULE
cd $CWD
mpiexec ./poisson_mpi $N1 $N2 $TOL
EOF
        echo "bsub < $fn" >> "$SUBMIT"
    done
done