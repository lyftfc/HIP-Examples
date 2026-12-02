ROCM_PATH ?= /opt/rocm-6.3.4

fanin: fanin.c
	gcc -O2 -fopenmp -Wall -I$(ROCM_PATH)/include $< -o $@ \
	    -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhsa-runtime64 -lpthread

clean:
	rm -f fanin
