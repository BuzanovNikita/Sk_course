set -euo pipefail

GRID="${GRID:-20000x15000}"
CHECKGRID="${CHECKGRID:-800x1200}"
TOL="${TOL:-1e-10}"
QUEUE="${QUEUE:-normal}"
NCPU="${NCPU:-20}"                
NOMP="${NOMP:-20}"                
HYB_THREADS="${HYB_THREADS:-8}"   
MPI_MODULE="${MPI_MODULE:-OpenMPI/4.0.0}"
CUDA_MODULE="${CUDA_MODULE:-}"    
LSFDIR="${LSFDIR:-lsf_cuda}"
CWD="$(pwd)"
MAKETARGET="${MAKETARGET:-all cpu}"   

mkdir -p "$LSFDIR"
> "$LSFDIR/submit_check.sh"
> "$LSFDIR/submit_big.sh"

write_job() {
    local set="$1" name="$2" N1="$3" N2="$4" ncpu="$5" wt="$6" gpu="$7" nthr="$8" cmd="$9"
    local fn="$LSFDIR/${set}_${name}.lsf"
    {
        echo "#BSUB -J ${set}_${name}"
        echo "#BSUB -n $ncpu"
        echo "#BSUB -W $wt"
        echo "#BSUB -q $QUEUE"
        [ -n "$gpu" ] && echo "#BSUB -gpu \"$gpu\""
        echo "#BSUB -R \"span[hosts=1]\""
        echo "#BSUB -o log_${set}_${name}_%J.out"
        echo "#BSUB -e log_${set}_${name}_%J.err"
        echo "module load $MPI_MODULE"
        [ -n "$CUDA_MODULE" ] && echo "module load $CUDA_MODULE"
        echo "cd \"$CWD\""
        echo 'unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY'
        echo '{ echo "host=$(hostname)  cores='"$ncpu"'  threads='"${nthr:-1}"'"; '
        echo '  grep Cpus_allowed_list /proc/self/status; mpiexec --version 2>&1 | head -1; } 1>&2'
        [ -n "$gpu" ] && echo 'nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv 1>&2'
        [ -n "$nthr" ] && echo "export OMP_NUM_THREADS=$nthr"
        echo "$cmd $N1 $N2 $TOL"
    } > "$fn"
    echo "bsub < \"$fn\"" >> "$LSFDIR/submit_$set.sh"
}

N1="${CHECKGRID%%x*}"; N2="${CHECKGRID##*x}"
# Контрольным (малым) запускам целый узел не нужен: им хватает нескольких ядер.
# CHECKCPU можно уменьшить (например, до 4), чтобы они не ждали свободный узел.
CHECKCPU="${CHECKCPU:-$NCPU}"
write_job check seq    "$N1" "$N2" 1    0:15 ""                                ""    "./poisson_seq"
write_job check omp    "$N1" "$N2" "$CHECKCPU" 0:15 ""                        "$CHECKCPU" "./poisson_omp"
write_job check mpi    "$N1" "$N2" "$CHECKCPU" 0:15 ""                        ""    "mpiexec -np $CHECKCPU --bind-to core ./poisson_mpi"
write_job check hybrid "$N1" "$N2" "$CHECKCPU" 0:15 ""                        "$HYB_THREADS" "mpiexec -np $CHECKCPU --bind-to core ./poisson_hybrid"
write_job check cuda1  "$N1" "$N2" 1    0:15 "num=1:mode=exclusive_process"     ""    "mpiexec -np 1 ./poisson_cuda"
write_job check cuda2  "$N1" "$N2" 2    0:15 "num=2:mode=exclusive_process"     ""    "mpiexec -np 2 ./poisson_cuda"

N1="${GRID%%x*}"; N2="${GRID##*x}"
write_job big seq    "$N1" "$N2" 1    1:00 ""                                ""    "./poisson_seq"
write_job big omp    "$N1" "$N2" "$NCPU" 0:30 ""                              "$NOMP" "./poisson_omp"
write_job big mpi    "$N1" "$N2" "$NCPU" 0:30 ""                              ""    "mpiexec -np $NCPU --bind-to core ./poisson_mpi"
write_job big hybrid "$N1" "$N2" "$NCPU" 0:30 ""                              "$HYB_THREADS" "mpiexec -np $NCPU --bind-to core ./poisson_hybrid"
write_job big cuda1  "$N1" "$N2" 1    0:15 "num=1:mode=exclusive_process"     ""    "mpiexec -np 1 ./poisson_cuda"
write_job big cuda2  "$N1" "$N2" 2    0:15 "num=2:mode=exclusive_process"     ""    "mpiexec -np 2 ./poisson_cuda"

{
    echo "#BSUB -J compile"
    echo "#BSUB -n 1"
    echo "#BSUB -W 0:15"
    echo "#BSUB -q $QUEUE"
    echo "#BSUB -o log_compile_%J.out"
    echo "#BSUB -e log_compile_%J.err"
    echo "#BSUB -R \"span[hosts=1]\""
    echo "module load $MPI_MODULE"
    [ -n "$CUDA_MODULE" ] && echo "module load $CUDA_MODULE"
    echo "cd \"$CWD\""
    echo "make $MAKETARGET"
} > "$LSFDIR/compile.lsf"

echo "Сгенерировано: $LSFDIR/{check,big}_*.lsf, compile.lsf"
echo "Основная сетка: $GRID; контрольная: $CHECKGRID"
echo "Запуск: bsub < $LSFDIR/compile.lsf   (если нужна сборка в задании)"
echo "        bash $LSFDIR/submit_check.sh"
echo "        bash $LSFDIR/submit_big.sh"
