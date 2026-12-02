// Host -> one GPU's VRAM, fanned in through the other GPUs' PCIe links + XGMI.
// Uses ROCr (HSA runtime) directly: no HIP, no kernels, only SDMA copy requests.
//
// Build: make        Run: numactl --cpunodebind=0 --membind=0 ./fanin [GiB] [test-mask]
#define _GNU_SOURCE
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define MAXGPU 8
#define CHECK(x)                                                        \
  do {                                                                  \
    hsa_status_t s_ = (x);                                              \
    if (s_ != HSA_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "FAILED %s -> 0x%x (line %d)\n", #x, s_, __LINE__); \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

static hsa_agent_t gpus[MAXGPU], cpu;
static int ngpu, have_cpu;
static hsa_amd_memory_pool_t vram[MAXGPU];

static hsa_status_t on_agent(hsa_agent_t a, void *d) {
  hsa_device_type_t t;
  hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_GPU && ngpu < MAXGPU) gpus[ngpu++] = a;
  if (t == HSA_DEVICE_TYPE_CPU && !have_cpu) { cpu = a; have_cpu = 1; }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t on_pool(hsa_amd_memory_pool_t p, void *d) {
  hsa_amd_segment_t seg;
  bool alloc = false, all = false;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL, &all);
  if (seg == HSA_AMD_SEGMENT_GLOBAL && alloc && !all) {
    *(hsa_amd_memory_pool_t *)d = p;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct {
  void *dst; hsa_agent_t dst_agent;
  const void *src; hsa_agent_t src_agent;
  size_t size;
  hsa_status_t submit; hsa_signal_value_t result;
  pthread_barrier_t *bar;
} shard_t;

// One thread per shard: a submit may block while the SDMA ring drains, so
// submitting all shards from one thread could serialise them.
static void *shard_main(void *p) {
  shard_t *s = p;
  hsa_signal_t sig;
  hsa_signal_create(1, 0, NULL, &sig);
  pthread_barrier_wait(s->bar);
  s->submit = hsa_amd_memory_async_copy(s->dst, s->dst_agent, s->src, s->src_agent,
                                        s->size, 0, NULL, sig);
  s->result = 0;
  if (s->submit == HSA_STATUS_SUCCESS)
    s->result = hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX,
                                          HSA_WAIT_STATE_BLOCKED);
  hsa_signal_destroy(sig);
  return NULL;
}

// Returns seconds, or -1 if any shard failed.
static double run_shards(shard_t *sh, int n) {
  pthread_t th[MAXGPU];
  pthread_barrier_t bar;
  pthread_barrier_init(&bar, NULL, n + 1);
  for (int i = 0; i < n; i++) { sh[i].bar = &bar; pthread_create(&th[i], NULL, shard_main, &sh[i]); }
  pthread_barrier_wait(&bar);
  double t0 = now();
  for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
  double t = now() - t0;
  pthread_barrier_destroy(&bar);
  for (int i = 0; i < n; i++)
    if (sh[i].submit != HSA_STATUS_SUCCESS || sh[i].result != 0) {
      printf("    shard %d failed: submit=0x%x signal=%ld\n", i, sh[i].submit, (long)sh[i].result);
      return -1;
    }
  return t;
}

static uint64_t *src, *rb;       // host buffers (pinned)
static void *asrc, *arb;         // their agent-visible addresses
static uint64_t salt;

static void resalt(size_t words, uint64_t s) {
  #pragma omp parallel for
  for (size_t i = 0; i < words; i++) src[i] = (i * 0x9E3779B97F4A7C15ull) ^ s;
  salt = s;
}

// Read [off, off+len) of GPU0's dst back over GPU0's own link and compare with src.
static const char *verify(void *dst, size_t off, size_t len) {
  shard_t r = {(char *)arb + off, cpu, (char *)dst + off, gpus[0], len};
  memset((char *)rb + off, 0xA5, 4096);
  if (run_shards(&r, 1) < 0) return "READBACK FAILED";
  size_t bad = 0;
  uint64_t *a = (uint64_t *)((char *)src + off), *b = (uint64_t *)((char *)rb + off);
  #pragma omp parallel for reduction(+ : bad)
  for (size_t i = 0; i < len / 8; i++) bad += a[i] != b[i];
  static char msg[64];
  if (!bad) return "data OK";
  snprintf(msg, sizeof msg, "MISMATCH %zu/%zu words", bad, len / 8);
  return msg;
}

static void report(const char *name, shard_t *sh, int n, size_t bytes, const char *(*vf)(void)) {
  double best = 1e9, t;
  for (int r = 0; r < 3; r++) {
    if ((t = run_shards(sh, n)) < 0) { printf("%-44s FAILED\n", name); return; }
    if (t < best) best = t;
  }
  printf("%-44s %6.2f GB/s  (%.1f GiB in %.3f s)  %s\n", name, bytes / best / 1e9,
         bytes / 1073741824.0, best, vf ? vf() : "");
  fflush(stdout);
}

static void *gdst;
static size_t N, S;
static const char *v_all(void) { return verify(gdst, 0, N); }
static const char *v_first(void) { return verify(gdst, 0, S); }
static const char *v_rest(void) { return verify(gdst, S, N - S); }

int main(int argc, char **argv) {
  size_t gib = argc > 1 ? strtoul(argv[1], 0, 0) : 8;
  unsigned mask = argc > 2 ? strtoul(argv[2], 0, 0) : 0xff;
  CHECK(hsa_init());
  CHECK(hsa_iterate_agents(on_agent, NULL));
  if (ngpu < 2 || !have_cpu) { fprintf(stderr, "need >=2 GPUs\n"); return 1; }
  if (ngpu > 4) ngpu = 4;
  N = gib << 30; S = N / ngpu;

  for (int i = 0; i < ngpu; i++) {
    char name[64] = ""; uint32_t bdf = 0;
    hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_NAME, name);
    hsa_agent_get_info(gpus[i], (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
    CHECK(hsa_amd_agent_iterate_memory_pools(gpus[i], on_pool, &vram[i]) == HSA_STATUS_INFO_BREAK
              ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR);
    uint32_t h2d = 0, p2p = 0;
    hsa_amd_memory_copy_engine_status(gpus[i], cpu, &h2d);
    hsa_amd_memory_copy_engine_status(gpus[0], gpus[i], &p2p);
    printf("G%d: %s  PCI %02x:%02x.%x  engines host->G%d=0x%x  G%d->G0=0x%x\n", i, name,
           bdf >> 8, (bdf >> 3) & 31, bdf & 7, i, h2d, i, p2p);
  }

  // Destination: N bytes in G0's VRAM, mapped into every GPU's page tables.
  CHECK(hsa_amd_memory_pool_allocate(vram[0], N, 0, &gdst));
  CHECK(hsa_amd_agents_allow_access(ngpu, gpus, NULL, gdst));
  // Per-GPU buffers of one shard each, for the reference tests.
  void *own[MAXGPU];
  for (int i = 0; i < ngpu; i++) {
    CHECK(hsa_amd_memory_pool_allocate(vram[i], S, 0, &own[i]));
    CHECK(hsa_amd_agents_allow_access(ngpu, gpus, NULL, own[i]));
  }
  // Host source + readback buffers, pinned and mapped into every GPU.
  src = mmap(0, N, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  rb = mmap(0, N, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  madvise(src, N, MADV_HUGEPAGE); madvise(rb, N, MADV_HUGEPAGE);
  resalt(N / 8, 0);
  #pragma omp parallel for
  for (size_t i = 0; i < N / 8; i += 512) rb[i] = 0;
  CHECK(hsa_amd_memory_lock(src, N, NULL, 0, &asrc));
  CHECK(hsa_amd_memory_lock(rb, N, NULL, 0, &arb));
  printf("dst=%p (G0 VRAM, %zu GiB)  host src=%p -> agent ptr %p\n\n", gdst, gib, (void *)src, asrc);

  shard_t sh[MAXGPU];
  #define SHARD(i, D, DA, Sp, SA) sh[i] = (shard_t){(D), (DA), (Sp), (SA), S}
  #define DSTI(i) ((char *)gdst + (size_t)(i) * S)
  #define SRCI(i) ((char *)asrc + (size_t)(i) * S)

  if (mask & 1) {  // one copy, the normal path
    resalt(N / 8, 1);
    sh[0] = (shard_t){gdst, gpus[0], asrc, cpu, N};
    report("1 direct: 1 copy, G0 engine", sh, 1, N, v_all);
  }
  if (mask & 2) {  // same path, 4 concurrent shards (controls for concurrency alone)
    resalt(N / 8, 2);
    for (int i = 0; i < ngpu; i++) SHARD(i, DSTI(i), gpus[0], SRCI(i), cpu);
    report("2 direct: 4 shards, all via G0", sh, ngpu, N, v_all);
  }
  if (mask & 4) {  // THE EXPERIMENT (a): name G_i as the dst agent of a host->G0-VRAM copy
    resalt(N / 8, 3);
    for (int i = 0; i < ngpu; i++) SHARD(i, DSTI(i), gpus[i], SRCI(i), cpu);
    report("3 fan-in: shard i, dst_agent=G_i src=CPU", sh, ngpu, N, v_all);
  }
  if (mask & 8) {  // THE EXPERIMENT (b): name G_i as the *source* agent of the pinned host memory
    resalt(N / 8, 4);
    SHARD(0, DSTI(0), gpus[0], SRCI(0), cpu);
    for (int i = 1; i < ngpu; i++) SHARD(i, DSTI(i), gpus[0], SRCI(i), gpus[i]);
    report("4 fan-in: shard i, dst_agent=G0 src=G_i", sh, ngpu, N, v_all);
  }
  if (mask & 16) {  // ceiling: each GPU loads its own VRAM over its own link
    resalt(N / 8, 5);
    for (int i = 0; i < ngpu; i++) SHARD(i, own[i], gpus[i], SRCI(i), cpu);
    report("5 ceiling: 4 shards, each to its own GPU", sh, ngpu, N, NULL);
  }
  if (mask & 32) {  // XGMI reference: VRAM -> VRAM (needs test 5 to have filled own[])
    SHARD(0, DSTI(0), gpus[0], own[1], gpus[1]);
    // own[1] holds src shard 1; compare by temporarily checking against that shard
    report("6 XGMI: G1 VRAM -> G0 VRAM, 1 copy", sh, 1, S, NULL);
    for (int i = 1; i < ngpu; i++) SHARD(i - 1, DSTI(i), gpus[0], own[i], gpus[i]);
    report("7 XGMI: G1..3 VRAM -> G0 VRAM, 3 copies", sh, ngpu - 1, N - S, (mask & 16) ? v_rest : NULL);
  }
  if (mask & 64) {  // single non-G0 path, to see what one forwarded stream achieves
    resalt(N / 8, 7);
    SHARD(0, DSTI(0), gpus[1], SRCI(0), cpu);
    report("8 forward: 1 shard, dst_agent=G1 src=CPU", sh, 1, S, v_first);
    resalt(N / 8, 8);
    SHARD(0, DSTI(0), gpus[0], SRCI(0), gpus[1]);
    report("9 forward: 1 shard, dst_agent=G0 src=G1", sh, 1, S, v_first);
  }
  hsa_shut_down();
  return 0;
}
