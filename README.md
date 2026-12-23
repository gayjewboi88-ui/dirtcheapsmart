# Qwen3.5-0.8B

[Official model and license](https://huggingface.co/Qwen/Qwen3.5-0.8B)

To import the checkpoint, open **Actions → Import Qwen3.5-0.8B → Run workflow** on main.
The workflow publishes the model as a GitHub release with the repository's visibility.
Each upstream revision gets its own tag. Reuse the existing release for the same revision.

Download both release files into one directory and run the following on Linux.

```sh
sha256sum -c SHA256SUMS && tar -xf Qwen3.5-0.8B.tar
```

The checkpoint is in `model/`. The file `model/REVISION` records the upstream commit.
