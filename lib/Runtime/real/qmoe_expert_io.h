/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <pthread.h>
#include <unistd.h>
#include <vector>

namespace hipdnn_ep {

// One producer owns the files and builds a batch of disjoint ranges in a
// fenced upload chunk. Only the producer touches HIP. run() drains all issued
// reads, including on error, before the chunk can be uploaded or reused.
class ExpertReads {
public:
  struct Range {
    int fd, direct;
    off_t pos;
    uint8_t *dst;
    size_t bytes;

    bool read() {
      if (direct >= 0) {
        ssize_t n;
        do {
          n = pread(direct, dst, bytes, pos);
        } while (n < 0 && errno == EINTR);
        if (n == static_cast<ssize_t>(bytes))
          return true;
        // A filesystem or a particular pinned mapping may not support
        // direct I/O. Never hide a short direct read or a real I/O error.
        if (n >= 0 ||
            (errno != EINVAL && errno != EOPNOTSUPP && errno != EFAULT))
          return false;
        direct = -1;
      }
      for (size_t done = 0; done < bytes;) {
        const auto n = pread(fd, dst + done, bytes - done, pos + off_t(done));
        if (n < 0 && errno == EINTR)
          continue;
        if (n <= 0)
          return false;
        done += n;
      }
      return true;
    }
  };

  struct Stats {
    unsigned long long pieces = 0, jobs = 0, helperJobs = 0, errors = 0;
    unsigned long long directBytes = 0, bufferedBytes = 0, fallbacks = 0;
    unsigned long long randomFiles = 0, stripedPieces = 0, extraJobs = 0;
    unsigned long long batchedPieces = 0, redirectedBytes = 0;
    unsigned long long prefillCopies = 0, prefillBytes = 0;
    unsigned long long decodeCopies = 0, decodeBytes = 0;
  } stats;
  bool singleToken = false;
  bool batchDecode = false;

  ExpertReads(size_t threads, bool adviseRandom, bool useDirect,
              size_t stripeBytes, bool report)
      : random(adviseRandom), direct(useDirect), debug(report) {
    while (count + 1 < threads && count < std::size(helpers) &&
           pthread_create(&helpers[count], nullptr, loop, this) == 0)
      ++count;
    direct = useDirect && count;
    if (threads == 8 && count == 7 && random && direct)
      decodeStripe = stripeBytes;
    if (debug)
      fprintf(stderr,
              "[QMoE IO] threads=%zu random=%d direct=%d "
              "decode_stripe_kb=%zu\n",
              count + 1, int(random), int(direct), decodeStripe >> 10);
  }
  ExpertReads(const ExpertReads &) = delete;
  ExpertReads &operator=(const ExpertReads &) = delete;

  ~ExpertReads() {
    pthread_mutex_lock(&lock);
    stop = true;
    pthread_cond_broadcast(&work);
    pthread_mutex_unlock(&lock);
    for (size_t i = 0; i < count; ++i)
      pthread_join(helpers[i], nullptr);
    pthread_cond_destroy(&work);
    pthread_cond_destroy(&drained);
    pthread_mutex_destroy(&lock);
    for (const auto &file : files) {
      if (file.direct >= 0)
        close(file.direct);
      close(file.fd);
    }
    if (debug) {
      fprintf(stderr,
              "[QMoE IO] pieces=%llu jobs=%llu helper_jobs=%llu errors=%llu "
              "random_files=%llu direct_bytes=%llu buffered_bytes=%llu "
              "direct_fallbacks=%llu\n",
              stats.pieces, stats.jobs, stats.helperJobs, stats.errors,
              stats.randomFiles, stats.directBytes, stats.bufferedBytes,
              stats.fallbacks);
      fprintf(stderr,
              "[QMoE uploads] prefill_calls=%llu prefill_bytes=%llu "
              "decode_calls=%llu decode_bytes=%llu\n",
              stats.prefillCopies, stats.prefillBytes, stats.decodeCopies,
              stats.decodeBytes);
      if (decodeStripe)
        fprintf(stderr,
                "[QMoE stripe] bytes=%zu batches=%llu extra_jobs=%llu\n",
                decodeStripe, stats.stripedPieces, stats.extraJobs);
      if (batchDecode)
        fprintf(stderr, "[QMoE batch] pieces=%llu\n", stats.batchedPieces);
      if (pageEnd > pageBegin)
        fprintf(stderr,
                "[QMoE pages] first=%zu nodes=%zu redirected_bytes=%llu\n",
                pageBegin, pageEnd - pageBegin, stats.redirectedBytes);
    }
  }

  size_t readers() const { return count + 1; }

  // Issued by the producer only, after each successful ring H2D submission.
  void recordUpload(size_t bytes) {
    if (!debug)
      return;
    if (singleToken) {
      ++stats.decodeCopies;
      stats.decodeBytes += bytes;
    } else {
      ++stats.prefillCopies;
      stats.prefillBytes += bytes;
    }
  }

  // Prefer reclaimable file pages for a bounded set of whole layers. Leave
  // pinned tables alone, even before their background registration finishes.
  void preferPages(size_t pinned, size_t nodes, size_t layerBytes,
                   size_t budget) {
    pageBegin = std::min(pinned, nodes);
    pageEnd = pageBegin;
    if (direct && layerBytes)
      pageEnd += std::min(nodes - pageBegin, budget / layerBytes);
  }

  bool beginPiece(const char *path, size_t rows, size_t chunkBytes,
                  size_t node) {
    jobs.clear();
    extra = 0;
    buffered = node >= pageBegin && node < pageEnd;
    // Give all readers work even on a single contiguous 8 MiB run.
    const size_t share = (chunkBytes + readers() - 1) / readers();
    normal = std::min<size_t>(2u << 20, (share + 4095) & ~size_t{4095});
    stripe = singleToken && rows <= 2 ? decodeStripe : 0;
    for (const auto &file : files) {
      if (std::strcmp(file.path, path) == 0) {
        source = file;
        return true;
      }
    }
    // Private descriptors keep advice and direct flags off the lazy and
    // background pinned-table readers, even when they use the same file.
    source = {path, open(path, O_RDONLY | O_CLOEXEC), -1};
    if (source.fd < 0) {
      fprintf(stderr, "[QMoE IO] cannot open %s\n", path);
      return false;
    }
    if (random) {
      if (posix_fadvise(source.fd, 0, 0, POSIX_FADV_RANDOM) == 0)
        ++stats.randomFiles;
      else
        fprintf(stderr, "[QMoE IO] random access advice unavailable\n");
    }
    if (direct) {
#ifdef O_DIRECT
      // Reopen the same inode, caching negative results too.
      char name[64];
      std::snprintf(name, sizeof(name), "/proc/self/fd/%d", source.fd);
      source.direct = open(name, O_RDONLY | O_CLOEXEC | O_DIRECT);
#endif
      if (source.direct < 0)
        ++stats.fallbacks;
    }
    files.push_back(source);
    return true;
  }

  void queue(off_t pos, uint8_t *dst, size_t bytes) {
    // Choose once per coalesced run. Stripe starts preserve alignment and
    // the exact tail is never rounded up into an adjacent row.
    const bool aligned = !((uintptr_t(dst) | pos | bytes) & 4095);
    int alt = aligned && bytes >= 65536 ? source.direct : -1;
    // Only change this piece, never the shared descriptor for other nodes.
    if (buffered && alt >= 0) {
      if (debug)
        stats.redirectedBytes += bytes;
      alt = -1;
    }
    const size_t step = stripe ? std::min(stripe, normal) : normal;
    for (size_t i = 0; i < bytes; i += step)
      jobs.push_back(
          {source.fd, alt, pos + off_t(i), dst + i, std::min(step, bytes - i)});
    if (debug && step < normal)
      extra += (bytes - 1) / step - (bytes - 1) / normal;
  }

  bool run(bool batched = false) {
    // Don't wake the pool for a single scale/bias range.
    if (jobs.size() == 1) {
      Range job = jobs.front();
      const bool ok = job.read();
      record(job, ok, false, jobs.front().direct);
      if (!ok)
        return false;
    } else {
      pthread_mutex_lock(&lock);
      next = 0;
      end = jobs.size();
      failed = false;
      if (end > count)
        pthread_cond_broadcast(&work);
      else
        for (size_t i = 1; i < end; ++i)
          pthread_cond_signal(&work);
      consume(false);
      while (busy)
        pthread_cond_wait(&drained, &lock);
      pthread_mutex_unlock(&lock);
      if (failed)
        return false;
    }
    if (debug) {
      ++stats.pieces;
      stats.batchedPieces += batched;
      stats.stripedPieces += extra != 0;
      stats.extraJobs += extra;
    }
    return true;
  }

private:
  struct File {
    const char *path;
    int fd, direct;
  };
  std::vector<File> files;
  File source{};
  std::vector<Range> jobs;
  bool random, direct, debug;
  size_t pageBegin = 0, pageEnd = 0;
  bool buffered = false;
  size_t decodeStripe = 0, normal = 0, stripe = 0, extra = 0;
  pthread_t helpers[15]{};
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t work = PTHREAD_COND_INITIALIZER;
  pthread_cond_t drained = PTHREAD_COND_INITIALIZER;
  size_t count = 0, next = 0, end = 0, busy = 0;
  bool failed = false, stop = false;

  void record(const Range &job, bool ok, bool helper, int requested) {
    if (!ok)
      fprintf(stderr, "[QMoE IO] read of %zu bytes at %lld from %s failed\n",
              job.bytes, (long long)job.pos, source.path);
    if (!debug)
      return;
    ++stats.jobs;
    stats.helperJobs += helper;
    stats.errors += !ok;
    stats.fallbacks += requested >= 0 && job.direct < 0;
    if (ok)
      (job.direct >= 0 ? stats.directBytes : stats.bufferedBytes) += job.bytes;
  }

  // Enter and leave with the lock held. Stop assigning on the first error.
  void consume(bool helper) {
    while (next < end) {
      Range job = jobs[next++];
      const int requested = job.direct;
      ++busy;
      pthread_mutex_unlock(&lock);
      const bool ok = job.read();
      pthread_mutex_lock(&lock);
      record(job, ok, helper, requested);
      if (!ok) {
        failed = true;
        next = end;
      }
      if (!--busy && next == end)
        pthread_cond_signal(&drained);
    }
  }

  static void *loop(void *arg) {
    auto &g = *static_cast<ExpertReads *>(arg);
    pthread_mutex_lock(&g.lock);
    while (!g.stop) {
      if (g.next == g.end)
        pthread_cond_wait(&g.work, &g.lock);
      else
        g.consume(true);
    }
    pthread_mutex_unlock(&g.lock);
    return nullptr;
  }
};

} // namespace hipdnn_ep
