#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Download and SHA-verify the pinned official Instruct checkpoint on CPU."""

from common import MODEL, REVISION, WORK, save, sha
from huggingface_hub import HfApi, snapshot_download


def main():
    api = HfApi()
    info = api.model_info(MODEL, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION
    wanted = [
        f.rfilename
        for f in info.siblings
        if f.rfilename.endswith(".safetensors")
        or f.rfilename
        in [
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
            "LICENSE",
            "NOTICE",
        ]
    ]
    folder = WORK / "base-model"
    snapshot_download(MODEL, revision=REVISION, local_dir=folder, allow_patterns=wanted)
    files = {}
    for entry in info.siblings:
        if entry.rfilename not in wanted:
            continue
        path = folder / entry.rfilename
        digest = sha(path)
        if entry.lfs:
            assert digest == entry.lfs.sha256, (entry.rfilename, digest)
        else:
            import hashlib

            raw = path.read_bytes()
            assert (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                == entry.blob_id
            ), entry.rfilename
        files[entry.rfilename] = dict(
            sha256=digest,
            bytes=path.stat().st_size,
            lfs_sha256=entry.lfs.sha256 if entry.lfs else None,
        )
    save(
        WORK / "source-verification.json",
        dict(
            state="verified",
            repo_id=MODEL,
            revision=REVISION,
            files=files,
            method="exact revision; SHA256 against official Hub LFS metadata for all weight shards",
        ),
    )


if __name__ == "__main__":
    main()
