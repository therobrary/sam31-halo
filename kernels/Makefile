ROCM_PATH ?= /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel
HIPCC ?= hipcc
AR ?= ar

HIPFLAGS = --offload-arch=gfx1151 -O3 -std=c++17 -Wall -Wextra -Wno-unused-function -I$(ROCM_PATH)/include
LDFLAGS = -L$(ROCM_PATH)/lib -lhipblaslt -lamdhip64

KERNEL_OBJS = fused_hadamard_q4.o w4a4_iu4_gemm.o rope_flash_attn.o vision_ops.o vit_engine.o head_ops.o pvs_engine.o pcs_engine.o

.PHONY: all clean

all: test_wmma_isa libhalo_sam.a test_kernels bench_vit_e2e test_pvs_pcs

%.o: %.hip halo_sam.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_wmma_isa: test_wmma_isa.hip
	$(HIPCC) $(HIPFLAGS) $< -o $@ $(LDFLAGS)

test_kernels: test_kernels.o libhalo_sam.a
	$(HIPCC) --offload-arch=gfx1151 -O3 $< -L. -lhalo_sam -o $@ $(LDFLAGS)

libhalo_sam.a: $(KERNEL_OBJS)
	$(AR) rcs $@ $^

bench_vit_e2e: bench_vit_e2e.o libhalo_sam.a
	$(HIPCC) --offload-arch=gfx1151 -O3 $< -L. -lhalo_sam -o $@ $(LDFLAGS)

test_pvs_pcs: test_pvs_pcs.o libhalo_sam.a
	$(HIPCC) --offload-arch=gfx1151 -O3 $< -L. -lhalo_sam -o $@ $(LDFLAGS)

clean:
	rm -f *.o *.a test_wmma_isa test_kernels bench_vit_e2e test_pvs_pcs
