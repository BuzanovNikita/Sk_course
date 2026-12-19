CC      = mpicc
CFLAGS  = -O2 -Wall -std=gnu99 -fopenmp
LDLIBS  = -lm

TARGET = poisson_hybrid

all: $(TARGET)

$(TARGET): poisson_hybrid.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f $(TARGET)

.PHONY: all clean