#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
# The loops are ported from vLLM's C++ CPU ops (csrc/cpu, Apache-2.0,
# Copyright contributors to the vLLM project).
#
"""Pure-numpy/torch ports of the compiled vLLM CPU host ops the standalone runner calls.

vllm/_cpu_ops.py forwards to torch.ops._C.* (csrc/cpu/block_table.cpp, input_batch.cpp,
sampling_kernels.cpp), which are not built on Windows.  Each function here is a line-for-line
port of the C++ reference loop; all tensors are host tensors, so numpy views are in-place.
Only the ops the offline greedy/plain-sampling path needs are ported; the rest raise.
"""
import numpy as np
import torch


def _np(t):
    return t.numpy()


def gather_block_table_cpu(block_table, output, idx_mapping, num_blocks, num_reqs_padded):
    bt, out, idx, nb = _np(block_table), _np(output), _np(idx_mapping), _np(num_blocks)
    n = idx.shape[0]
    for b in range(n):
        r = idx[b]
        k = nb[r]
        out[b, :k] = bt[r, :k]
    out[n:num_reqs_padded, :] = 0


def compute_slot_mapping_cpu(block_table, slot_mapping, idx_mapping, query_start_loc, positions,
                             block_size, mapping_enabled, pad_slot_id):
    bt, sm, idx = _np(block_table), _np(slot_mapping), _np(idx_mapping)
    qsl, pos = _np(query_start_loc), _np(positions)
    n = idx.shape[0]
    sm[int(qsl[n]):] = pad_slot_id
    for b in range(n):
        r, s, e = int(idx[b]), int(qsl[b]), int(qsl[b + 1])
        if not mapping_enabled or r < 0:
            sm[s:e] = pad_slot_id
            continue
        p = pos[s:e]
        sm[s:e] = bt[r, p // block_size].astype(np.int64) * block_size + p % block_size


def prepare_prefill_inputs_cpu(input_ids, next_prefill_tokens, idx_mapping, query_start_loc,
                               all_token_ids, prefill_len, num_computed_tokens):
    ii, npt, idx = _np(input_ids), _np(next_prefill_tokens), _np(idx_mapping)
    qsl, ati, pl, nc = _np(query_start_loc), _np(all_token_ids), _np(prefill_len), _np(num_computed_tokens)
    for b in range(idx.shape[0]):
        r = int(idx[b])
        if nc[r] >= pl[r]:
            continue
        s, e = int(qsl[b]), int(qsl[b + 1])
        q = e - s
        ii[s:e] = ati[r, nc[r]:nc[r] + q]
        for la in range(npt.shape[0]):
            pos = int(nc[r]) + q + la
            npt[la, r] = ati[r, pos] if pos < pl[r] else 0


def get_prompt_logprobs_token_ids_cpu(num_tokens, query_start_loc, idx_mapping, num_computed_tokens,
                                      all_token_ids):
    out = torch.empty(num_tokens, dtype=torch.int64)
    o, qsl, idx = _np(out), _np(query_start_loc), _np(idx_mapping)
    nc, ati = _np(num_computed_tokens), _np(all_token_ids)
    for b in range(idx.shape[0]):
        r, s, e = int(idx[b]), int(qsl[b]), int(qsl[b + 1])
        t0 = int(nc[r]) + 1
        o[s:e] = ati[r, t0:t0 + e - s]
    return out


def prepare_pos_seq_lens_cpu(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens):
    idx, qsl, nc, p, sl = (_np(idx_mapping), _np(query_start_loc), _np(num_computed_tokens),
                           _np(pos), _np(seq_lens))
    n = idx.shape[0]
    sl[n:] = 0
    for b in range(n):
        c = int(nc[idx[b]])
        s, e = int(qsl[b]), int(qsl[b + 1])
        sl[b] = c + (e - s)
        p[s:e] = np.arange(c, c + e - s)


def combine_sampled_and_draft_tokens_cpu(input_ids, idx_mapping, last_sampled_tokens, query_start_loc,
                                         seq_lens, prefill_len, draft_tokens, cu_num_logits,
                                         num_logits, num_new_sampled_tokens):
    ii, idx, lst = _np(input_ids), _np(idx_mapping), _np(last_sampled_tokens)
    qsl, sl, pl, dt, cu = (_np(query_start_loc), _np(seq_lens), _np(prefill_len),
                           _np(draft_tokens), _np(cu_num_logits))
    li = torch.empty(num_logits, dtype=torch.int64)
    lin = _np(li)
    for b in range(idx.shape[0]):
        r = int(idx[b])
        lo, lh = int(cu[b]), int(cu[b + 1])
        rn = lh - lo
        nd = rn - num_new_sampled_tokens
        qe = int(qsl[b + 1])
        ls = qe - rn
        lin[lo:lh] = np.arange(ls, ls + rn)
        seq_len = int(sl[b])
        if seq_len <= pl[r]:
            continue
        if num_new_sampled_tokens > 0 and seq_len - rn >= pl[r]:
            ii[ls] = lst[r] if lst.ndim == 1 else lst[r, 0]
        ds = qe - nd
        for i in range(nd):
            ii[ds + i] = dt[r, i]
    return li


def post_update_cpu(idx_mapping, num_computed_tokens, last_sampled_tokens, output_bin_counts,
                    sampled_tokens, num_sampled, num_rejected, query_start_loc, all_token_ids, total_len):
    idx, nc, lst = _np(idx_mapping), _np(num_computed_tokens), _np(last_sampled_tokens)
    st, ns, nrej = _np(sampled_tokens), _np(num_sampled), _np(num_rejected)
    ati, tl = _np(all_token_ids), _np(total_len)
    obc = _np(output_bin_counts) if output_bin_counts is not None else None
    qsl = _np(query_start_loc) if query_start_loc is not None else None
    for b in range(idx.shape[0]):
        r = int(idx[b])
        if r < 0:
            continue
        t = int(tl[r])
        k = int(ns[b])
        if k > 0:
            lst.reshape(lst.shape[0], -1)[r, 0] = st[b, k - 1]
            tl[r] = t + k
        for i in range(k):
            ati[r, t + i] = st[b, i]
            if obc is not None:
                obc[r, st[b, i]] += 1
        q = 0 if qsl is None else int(qsl[b + 1] - qsl[b])
        d = q - int(nrej[b])
        if d != 0:
            nc[r] += d


def gumbel_sample_cpu(logits, expanded_idx_mapping, temperature, seeds, positions, apply_temperature,
                      is_drafting, use_fp64):
    """Greedy rows (temperature == 0) are an exact argmax like the C++ kernel; stochastic rows use
    a torch RNG seeded per (seed, position), so they are valid samples but not bit-identical."""
    x = logits.float()
    idx = expanded_idx_mapping.long()
    t = temperature[idx]
    out = x.argmax(dim=-1)
    for i in torch.nonzero(t > 0).flatten().tolist():
        g = torch.Generator().manual_seed(int(seeds[idx[i]]) * 1000003 + int(positions[i]))
        u = torch.rand(x.shape[1], generator=g, dtype=torch.float64).clamp(1e-20, 1 - 1e-12)
        z = x[i].double() / (t[i].double() if apply_temperature else 1.0)
        out[i] = torch.argmax(z - torch.log(-torch.log(u)))  # z + Gumbel(0,1) noise
    return out


def install():
    import vllm._cpu_ops as m

    for name in ("gather_block_table_cpu compute_slot_mapping_cpu prepare_prefill_inputs_cpu "
                 "get_prompt_logprobs_token_ids_cpu prepare_pos_seq_lens_cpu "
                 "combine_sampled_and_draft_tokens_cpu post_update_cpu gumbel_sample_cpu").split():
        setattr(m, name, globals()[name])
