CC = gcc
NVCC ?= nvcc
CPPFLAGS ?= -D_POSIX_C_SOURCE=200809L
CFLAGS ?= -O3 -std=c99
NVCCFLAGS ?= -O3
LDLIBS ?= -lm -lrt
CPU_CHECKED ?= 0
L_SIZE ?= 384
ITMAX ?= 100
CPPFLAGS += -DL_SIZE=$(L_SIZE) -DITMAX=$(ITMAX)

CHECK_SUFFIX :=
CHECK_CPPFLAGS :=
ifeq ($(CPU_CHECKED),1)
CHECK_SUFFIX := _checked
CHECK_CPPFLAGS := -DCPU_CHECKED
endif

.DEFAULT_GOAL := build
.DELETE_ON_ERROR:
.PHONY: build cpu omp cuda clean

build: cpu

cpu: adi3d_cpu$(CHECK_SUFFIX)

omp: adi3d_omp$(CHECK_SUFFIX)

cuda: adi3d_cuda$(CHECK_SUFFIX)

adi3d_cpu$(CHECK_SUFFIX): adi3d.c Makefile
	$(CC) $(CPPFLAGS) -DCPU $(CHECK_CPPFLAGS) $(CFLAGS) -fopenmp $(LDFLAGS) -o $@ $< $(LDLIBS)

adi3d_omp$(CHECK_SUFFIX): adi3d.c Makefile
	$(CC) $(CPPFLAGS) -DOMP $(CHECK_CPPFLAGS) $(CFLAGS) -fopenmp $(LDFLAGS) -o $@ $< $(LDLIBS)

adi3d_cuda$(CHECK_SUFFIX): adi3d_cuda_main$(CHECK_SUFFIX).o adi3d_cuda_kernel$(CHECK_SUFFIX).o
	$(NVCC) $(NVCCFLAGS) -ccbin $(CC) -Xcompiler -fopenmp $(LDFLAGS) -o $@ $^ $(LDLIBS)

adi3d_cuda_main$(CHECK_SUFFIX).o: adi3d.c Makefile
	$(CC) $(CPPFLAGS) -DCUDA $(CHECK_CPPFLAGS) $(CFLAGS) -fopenmp -c -o $@ $<

adi3d_cuda_kernel$(CHECK_SUFFIX).o: adi3d.cu Makefile
	$(NVCC) $(CPPFLAGS) -DCUDA $(CHECK_CPPFLAGS) $(NVCCFLAGS) -ccbin $(CC) -Xcompiler -fopenmp -c -o $@ $<

clean:
	$(RM) adi3d adi3d_cpu adi3d_omp adi3d_cuda adi3d_cpu_checked adi3d_omp_checked adi3d_cuda_checked
	$(RM) adi3d_cuda_main.o adi3d_cuda_kernel.o adi3d_cuda_main_checked.o adi3d_cuda_kernel_checked.o
