---
title: Benchmarks
description: HIP EP performance on Ryzen AI Max, with latency and throughput by prompt length.
---

{% assign snap = site.data.benchmarks.snapshot -%}
{% assign lens = site.data.benchmarks.prompt_lengths -%}
{% assign catalog = site.data.models.llm | concat: site.data.models.vlm -%}

{% if snap.placeholder %}
<div class="note note--warn" markdown="1">
**Benchmark results are unavailable for this snapshot.** Numeric placeholders
do not represent measured performance.
</div>
{% endif %}

{%- comment -%}
All three values come from _data/benchmarks.yml rather than being typed here,
so the page cannot claim a release, an OS or a machine that the numbers below
it did not come from. Replacing the snapshot is one edit to that file.

Written as raw HTML rather than as a Markdown table because this one has no
header row: it is three label/value pairs, so the label is a row header
(`<th scope="row">`) and Markdown has no syntax for that. The site's table
styling applies either way -- `.docs-content table` matches on the element.
{%- endcomment -%}
<table>
  <tbody>
    <tr><th scope="row">Release baseline</th><td>{{ snap.release }}</td></tr>
    <tr><th scope="row">OS</th><td>{{ snap.os }}</td></tr>
    <tr><th scope="row">Hardware</th><td>{{ snap.gpu }}</td></tr>
  </tbody>
</table>

These results were collected on a single machine. Results from a different GPU,
driver, power configuration, or thermal state are not directly comparable.

## What this page covers

The results use HIP EP {{ snap.release }} and selected earlier revisions.
The table identifies the revision for each model. A dash indicates that the
benchmark did not measure that prompt length.

MiniCPM and Hy-Memory results cover 128- and 2,048-token text prompts.
The Muse-Glimmer and Ornith results include image inputs.

## Metrics

| Metric | Unit | Direction | Description |
|---|---|---|---|
| TTFT | seconds | Lower is better | Time from submitting the prompt to the first generated token. |
| TPS | tokens/second | Higher is better | Steady-state generation rate after the first token. |

TTFT is primarily affected by prefill and therefore increases with prompt
length. TPS measures decode throughput after the first token.

Compile time is excluded from both metrics.

See the [Overview]({{ '/docs/' | relative_url }}) for details on the compilation
flow.

## Results

The benchmarks use prompt lengths of {{ lens | join: ", " }} tokens.

{% include bench-bars.html %}

{% unless snap.placeholder %}
The chart shows decode throughput at a {{ lens[1] }}-token prompt on
{{ snap.gpu }}. Higher values indicate faster generation.
{% endunless %}

<div class="table-scroll" markdown="1">

| Model | Parameters | {% for l in lens %}TTFT {{ l }} (s) | {% endfor %}{% for l in lens %}TPS {{ l }} | {% endfor %}HIP EP revision |
|---|---|{% for l in lens %}---:|{% endfor %}{% for l in lens %}---:|{% endfor %}---|
{% for row in site.data.benchmarks.lm -%}
{% assign m = catalog | where: "id", row.id | first -%}
{% assign commit = row.commit | default: snap.commit -%}
{% assign revision = site.data.benchmarks.revisions[commit] -%}
| {{ m.name | default: row.id }} | {{ m.params }} | {% for v in row.ttft %}{{ v | default: "—" }} | {% endfor %}{% for v in row.tps %}{{ v | default: "—" }} | {% endfor %}[{{ commit }}]({{ revision }}) |
{% endfor %}

</div>

TTFT generally increases with prompt length because prefill processes the prompt
tokens. TPS generally decreases as the prompt grows because each generated token
attends over a larger KV cache.

For sparse MoE models, the parameter count is shown as total / active
parameters. Decode performance is more closely related to the active parameter
count than the total parameter count.

For runs with an image input, TTFT also includes vision encoding.

## Scope

This page covers generative model benchmarks using TTFT and TPS. Other workload
classes are validated separately and are not included here.

## Measurement conditions

The benchmark harness uses the following conditions:

- **Serial execution.** Only one benchmark runs on the GPU at a time.
- **Debug and tracing disabled.** `HIPDNN_EP_PERF=1` and `HIPDNN_EP_DEBUG=1` are
  not set.
- **Autotune caches primed.** Cold autotune runs are excluded.
- **First inference excluded.** The first inference includes one-time graph
  compilation.

Thermal state is not controlled. Sustained workloads can reduce clock or memory
performance as the system heats up, particularly on thin systems.

Different drivers, power profiles, memory configurations, and thermal conditions
can also affect absolute results. Reproduced results should therefore be
compared only under similar conditions.

## Reproducing the results

The Windows binary package includes `model_benchmark.exe` for text prompts
and `vlm_benchmark.py` for image inputs. See the
[binary package guide]({{ '/docs/get-started/binary-package/' | relative_url }})
for both commands. Use the HIP EP revision listed in the table when reproducing
a result.

<div class="note note--warn" markdown="1">
Before comparing results, verify that the model is actually running on the GPU.
ONNX Runtime can fall back to CPU execution. Set:

```powershell
$env:HIPDNN_EP_STRICT=1
```

to surface HIP EP compilation failures. ONNX Runtime can still assign graph
operations outside HIP EP coverage to the CPU.
</div>
