
ARCH      = sm_60              
HOST_COMP = mpicc              
NVCC      = nvcc
CUDA_HOME = /usr/local/cuda

NVFLAGS = -O3 -arch=$(ARCH) -ccbin $(HOST_COMP) -I$(CUDA_HOME)/include -Xcompiler -O3
LDLIBS  = -L$(CUDA_HOME)/lib64 -lcudart -lm

TARGET = poisson_cuda

all: $(TARGET)

$(TARGET): poisson_cuda.cu
	$(NVCC) $(NVFLAGS) -o $@ $< $(LDLIBS)

CC   ?= gcc
MPICC ?= mpicc
CFLAGS = -O2 -Wall -std=gnu99

cpu: poisson_seq poisson_omp poisson_mpi poisson_hybrid

poisson_seq: poisson_cpu.c                  
	$(CC) $(CFLAGS) -o $@ $< -lm

poisson_omp: poisson_cpu.c                    
	$(CC) $(CFLAGS) -fopenmp -o $@ $< -lm

poisson_mpi: poisson_cpu.c                  
	$(MPICC) $(CFLAGS) -DUSE_MPI -o $@ $< -lm

poisson_hybrid: poisson_cpu.c                
	$(MPICC) $(CFLAGS) -fopenmp -DUSE_MPI -o $@ $< -lm

clean:
	rm -f $(TARGET) poisson_seq poisson_omp poisson_mpi poisson_hybrid

.PHONY: all cpu clean
