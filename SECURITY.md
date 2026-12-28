# Security

## Reporting a problem

Please do not report security problems in a public issue. Use GitHub's private reporting instead: on the repository page open **Security**, then **Report a vulnerability**. Only the maintainer sees the report.

Please include what you ran, the file or input that shows the problem if you can share it, and what you expected. I answer within 5 working days, and for a confirmed problem I say what I plan to do and when. Once a fix is published, the report is credited in the changelog unless you ask me not to name you.

## Versions that get fixes

Security fixes go into a new release of the latest version. Older versions are not patched, so update with `pip install -U samocr`.

## What SamOCR does with your files

- **Everything is read on your own machine.** SamOCR sends no page, picture, text or result anywhere. It has no telemetry, no usage reports and no update check.
- **The only network use is fetching model files**, once, the first time a model is needed: from this repository's GitHub releases into `~/.cache/samocr`. Nothing else in the package opens a connection.
- **Every downloaded model file is checked** against the SHA-256 fingerprint stored in the package (`src/samocr/models.json`). A file that does not match is deleted and SamOCR stops with an error.
- **Model files cannot run code when loaded.** The networks are loaded with PyTorch's `weights_only=True` and the word lists with NumPy's default `allow_pickle=False`, which read plain numbers only.
- **Output is written only where you ask for it**: beside each input, or into the folder given with `--out`.
- With `--cores`, the worker processes hand pages to each other through the operating system's pipes, never through files or the network.

## Running without internet

You can run SamOCR on a machine with no internet access, or let it fetch models only from a server you control:

- `SAMOCR_MODELS=/path/to/folder`: use the model files in that folder and never download anything. Copy the release's files there yourself (the `models-v8` release on GitHub, or `~/.cache/samocr/models-v8` from a machine that has them). Files in this folder are trusted as they are and are not checked, so check them once: `sha256sum *` against `models.json`.
- `SAMOCR_MODEL_URL=https://your.server/path`: download from your own server instead of GitHub. The fingerprint check still applies.
- `SAMOCR_CACHE=/path`: keep downloaded files somewhere other than `~/.cache`.

Each feature needs its own files: `--quality light` and `large` need their recognizers, and `--html` or `--to` need `roles.pt`, `tables.pt` and `lines.pt`. The README's Models section lists them all.

## How releases are made

- Packages are built and uploaded to PyPI by GitHub Actions from a tagged commit (`.github/workflows/publish.yml`), with PyPI's trusted publishing: no PyPI password or token is stored anywhere.
- The tests run on Linux, Windows and macOS for every push and pull request.
- The package depends only on NumPy, Pillow, PyTorch and pypdfium2.

## Things to know

- SamOCR reads PDFs with pypdfium2 (Google's PDFium) and pictures with Pillow. A problem in a malformed file is most often theirs: keep both up to date. When you read files from people you do not trust, run SamOCR in a container or under a user with no access to anything else, as you would any document reader.
- Very large pages or very many pages take a lot of memory and time. When you take files from the public, limit page counts and sizes before reading.
