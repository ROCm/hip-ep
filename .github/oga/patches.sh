##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##

set -euo pipefail

case "$1" in
  prepare)
    if [[ ! "$OGA_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
      echo "OGA_COMMIT must be a full lowercase commit SHA." >&2
      exit 1
    fi

    patch_dir=$(mktemp -d "$RUNNER_TEMP/oga-patches.XXXXXX")
    manifest="$patch_dir/manifest"
    : > "$manifest"
    read -r -a prs <<< "$OGA_PR_PATCHES"
    for i in "${!prs[@]}"; do
      spec=${prs[$i]}
      patch="$patch_dir/$i.diff"
      if [[ "$spec" =~ ^([1-9][0-9]*)$ ]]; then
        pr=${BASH_REMATCH[1]}
        repo=microsoft/onnxruntime-genai
      elif [[ "$spec" =~ ^([A-Za-z0-9_-]+/[A-Za-z0-9_.-]+)#([1-9][0-9]*)$ ]]; then
        repo=${BASH_REMATCH[1]}
        pr=${BASH_REMATCH[2]}
      else
        echo "Invalid OGA PR '$spec'; expected a PR number or owner/repo#number." >&2
        exit 1
      fi
      # Use the PR's net diff so it includes any merge conflict resolution.
      echo "Downloading OGA PR $repo#$pr"
      curl --fail --silent --show-error --location --retry 6 --retry-delay 10 \
        "https://github.com/$repo/pull/$pr.diff" -o "$patch"
      digest=$(sha256sum < "$patch")
      printf '%s %s %s %s %s\n' "$i" "$spec" "$repo" "$pr" "${digest%% *}" >> "$manifest"
    done
    # Hash the ordered list and actual bytes so PR updates invalidate the cache.
    digest=$(sha256sum < "$manifest")
    namespace=${OGA_CACHE_NAMESPACE:-}
    printf 'dir=%s\nvalue=%swindows-oga-v2-%s-%s-%s\n' \
      "$patch_dir" "${namespace:+$namespace-}" "$OGA_COMMIT" "${digest%% *}" \
      "$ORT_CACHE_KEY" >> "$GITHUB_OUTPUT"
    ;;
  apply)
    patch_dir=$2
    while read -r i spec repo pr digest; do
      if [[ "$repo" != microsoft/onnxruntime-genai ]]; then
        # A fork's PR can have base blobs absent from the upstream checkout.
        git fetch --no-tags "https://github.com/$repo.git" "refs/pull/$pr/head"
      fi
      echo "Applying OGA PR $spec"
      git apply --whitespace=nowarn --3way --exclude='test/*' \
        --exclude='.github/*' --exclude='*.md' "$patch_dir/$i.diff"
    done < "$patch_dir/manifest"
    ;;
  *)
    echo "Expected prepare or apply." >&2
    exit 1
    ;;
esac
