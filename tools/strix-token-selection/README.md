<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Strix Halo integrated token-selection package

Download the **gpu-test-package** artifact from this PR's Windows Build run and
extract it on the Windows Strix Halo machine. Use an existing checkpoint with
AMDGPU provider profile hip. Use the original benchmark prompt files.

From the artifact root, compare the two sampling paths on a decoder-only model.
The runner alternates arms, checks prompt IDs and seeds, and requires GPU
selection activity on the candidate runs.

    .\compare.ps1 -ModelDir 'D:\models\Qwen2.5-14B-Instruct' -PromptFile 'D:\prompts\prompt_128.txt' -Pairs 5

For Flash-Next, install the artifact's wheels and use the Python runner. Omit
--image for pure text. Use --raw-prompt for an already rendered prompt.

    py -3.14 -m venv .venv
    $python = '.\.venv\Scripts\python.exe'
    & $python -m pip install (Get-Item .\wheels\onnxruntime_directml-*.whl).FullName (Get-Item .\wheels\onnxruntime_genai_directml-*.whl).FullName
    & $python -u .\compare_generation.py --model 'D:\models\Qwen3.8-Flash-Next' --multimodal --prompt-file 'D:\prompts\prompt_128.txt' --max-length 8192 --pairs 5 2>&1 |
      Tee-Object -FilePath .\flash-next-pairs.log

For the original long text test use the 16K prompt and --max-length 33024.
Check the STRIX_GPU_SAMPLING lines below the GPU arm headings. A positive
committed count confirms device selection. The log also records full-row
fallbacks, time to first token, and decode time after the first token.

Same-package pairs isolate the sampler. To measure the combined impact of
ArgMax, the sampler, and the wrapper changes, run the ordinary benchmark with
identical settings against this package and the package from the PR's main
base, alternating package order on the same remote machine. Set
OGA_STRIX_DEVICE_SELECTION=1 for the candidate package. Windows CI also
reports the integrated candidate against main in gpu-perf-results.
