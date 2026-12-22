---
title: Benchmarks
description: Benchmark results for the HIP EP %VERSION% release.
---

{% assign snap = site.data.benchmarks.snapshot -%}
{% assign lens = site.data.benchmarks.prompt_lengths -%}
{% assign catalog = site.data.models.llm | concat: site.data.models.vlm -%}

{% if snap.placeholder %}
<div class="note note--warn" markdown="1">
**Numbers withheld — every value below is a zero placeholder.** The measurements
exist and the run described here happened; the results are simply not cleared for
publication yet. Zero means "not published", not "measured as zero", and nothing
on this page should be cited or compared against anything.

The page is here so the layout, units, rounding and per-model coverage can be
reviewed ahead of that clearance. Publishing is a single edit to
`site/_data/benchmarks.yml`: drop in the numbers and set `placeholder: false`.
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

This snapshot uses {{ snap.release }} as its baseline. When a matching run is
available from an earlier commit, the table links the build used for that
model. A dash marks a prompt length without a measurement in that run.

MiniCPM was measured with text prompts. The CI copy and public download have
matching GenAI configurations. Weight identity is unverified.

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
TPS at a {{ lens[1] }}-token prompt on {{ snap.gpu }}, using builds through HIP EP {{ snap.release }}. Higher is better. The table
identifies the build used for each model.
{% endunless %}

<div class="table-scroll" markdown="1">

| Model | Parameters | {% for l in lens %}TTFT {{ l }} (s) | {% endfor %}{% for l in lens %}TPS {{ l }} | {% endfor %}Build |
|---|---|{% for l in lens %}---:|{% endfor %}{% for l in lens %}---:|{% endfor %}---|
{% for row in site.data.benchmarks.lm -%}
{% assign m = catalog | where: "id", row.id | first -%}
{% assign commit = row.commit | default: snap.commit -%}
{% assign build = site.data.benchmarks.builds[commit] -%}
| {{ m.name | default: row.id }} | {{ m.params }} | {% for v in row.ttft %}{{ v | default: "—" }} | {% endfor %}{% for v in row.tps %}{{ v | default: "—" }} | {% endfor %}[{{ commit }}]({{ build }}) |
{% endfor %}

</div>

TTFT generally increases with prompt length because prefill processes the prompt
tokens. TPS generally decreases as the prompt grows because each generated token
attends over a larger KV cache.

For sparse MoE models, the parameter count is shown as total / active
parameters. Decode performance is more closely related to the active parameter
count than the total parameter count.

For vision-language models, TTFT includes the vision encoder. This contributes
to the higher TTFT often seen at short prompt lengths.

{% comment %}
This section opened with "Sixteen generative models, and nothing else", i.e.
with what IS on the page, under a heading promising what is not. Reordered on a
hip-ep developer's review. Same content, the other way round. The heading it
was reordered under, "What is not on this page", was later renamed to "Scope"
by the page owner; the ordering is the part that came from the review.
{% endcomment %}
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

The release package includes `model_benchmark` for Windows. It runs models
through OGA and reports TTFT and TPS directly. See the
[binary package]({{ '/docs/get-started/binary-package/' | relative_url }}) page
for usage and benchmark options.

<div class="note note--warn" markdown="1">
Before comparing results, verify that the model is actually running on the GPU.
ONNX Runtime can fall back to CPU execution. Set:

```powershell
$env:HIPDNN_EP_STRICT=1
```

to make unsupported GPU execution fail instead of silently falling back to CPU.
</div>
