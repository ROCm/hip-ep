/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// CPU backing for the lowered lifetime and capacity fixtures. Keep a retired
// block addressable and poison it to catch stale reads deterministically.
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
  _Alignas(256) int32_t data[2][3][320];
  int active[2];
  uint64_t capacity[2];
} Pools;

void *hipdnn_ep_get_pool_base(Pools *p, int id, uint64_t bytes) {
  assert(id >= 0 && id < 2 && bytes <= 1280);
  if (bytes > p->capacity[id]) {
    if (p->capacity[id]) {
      assert(p->active[id] < 2);
      p->data[id][p->active[id]++][0] = -99;
    }
    p->capacity[id] = bytes;
  }
  return p->data[id][p->active[id]];
}

typedef int (*Branch)(Pools *, void **, void **);
int hipdnn_ep_run_if(Pools *p, bool then, Branch t, Branch f, int outputs,
                     int captures, void **out, void **cap) {
  assert(outputs == 1 && captures == 1);
  return (then ? t : f)(p, out, cap);
}

extern int probe(Pools *, bool);
extern int reuse(Pools *, bool);
extern int forwarded(Pools *);
extern int timeline(Pools *, uint64_t, bool);
extern void reserve(Pools *, uint64_t);

static int retained(const Pools *p) {
  return (int)(p->capacity[0] + p->capacity[1]);
}

static void checkCapacity(bool baseline) {
  const int sizes[] = {0, 128, 256, 1024};
  for (int i = 0; i < 4; ++i) {
    Pools p = {0};
    int d = sizes[i];
    if (d)
      reserve(&p, d);
    int got = timeline(&p, 256, true);
    assert(got == (baseline ? -99 : 10));
    assert(retained(&p) == (baseline ? 1024 + d : 1280));
    printf("D=%d retained=%d\n", d, retained(&p));
  }
  for (int later = 0; later < 2; ++later) {
    Pools p = {0};
    for (int warm = 0; warm < 2; ++warm) {
      int got = timeline(&p, 256, true);
      assert(got == (baseline ? (warm ? 20 : -99) : 10));
      int now = retained(&p);
      if (later)
        reserve(&p, 1024);
      assert(now == (baseline ? (warm && later ? 2048 : 1024) : 1280));
      assert(retained(&p) == (baseline ? (later ? 2048 : 1024) : 1280));
      printf("later=%d warm=%d immediate=%d end=%d\n", later, warm, now,
             retained(&p));
    }
  }
  Pools partial = {0};
  for (int i = 0; i < 4; ++i) {
    int got = timeline(&partial, 1280, i % 2);
    assert(got == (baseline ? 20 : 10));
    assert(retained(&partial) == (baseline ? 1280 : (i ? 2304 : 1792)));
    printf("partial iteration=%d retained=%d\n", i, retained(&partial));
  }
}

int main(int argc, char **argv) {
  bool baseline = argc == 2 && argv[1][0] == 'b';
  checkCapacity(baseline);
  Pools aliases = {0};
  if (forwarded(&aliases) != (baseline ? 20 : 10))
    return 1;
  // Cold small-only and large-only, both warm orders, alternating arms.
  const char *paths[] = {"SSSS", "LLLL", "SSLL", "LLSS", "SLSL", "LSLS"};
  for (unsigned path = 0; path < sizeof(paths) / sizeof(*paths); ++path) {
    Pools p = {0}, control = {0};
    bool largeSeen = false;
    for (int i = 0; i < 4; ++i) {
      const bool small = paths[path][i] == 'S';
      const bool grows = !small && !largeSeen;
      largeSeen |= !small;
      const int got = probe(&p, small);
      const int expected = baseline ? (grows ? -7999 : 4020) : 3010;
      const uint64_t retained = p.capacity[0] + p.capacity[1];
      const uint64_t required = (largeSeen ? 512 : 256) + (baseline ? 0 : 256);
      const int safe = reuse(&control, small);
      printf("%s %d: sum*100+caller=%d retained=%llu control=%d\n",
             small ? "overwrite" : "growth", i, got,
             (unsigned long long)retained, safe);
      if (got != expected || retained != required || safe != 50 ||
          control.capacity[0] != 512 || control.capacity[1] != 0)
        return 1;
    }
  }
  return 0;
}
