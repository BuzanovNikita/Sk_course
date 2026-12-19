CC      = mpicc
CFLAGS  = -O2 -Wall -std=c11
LDLIBS  = -lm

TARGET  = poisson_mpi

all: $(TARGET)

$(TARGET): poisson_mpi.c
	$(CC) $(CFLAGS) -o $(TARGET) poisson_mpi.c $(LDLIBS)

clean:
	rm -f $(TARGET)

.PHONY: all clean