# Updating the project

## Code changes

1. Make the change and run the tests: `pytest -q`
2. Commit it: `git add -A` then `git commit -m "Short description of the change"`
3. Upload it: `git push`

GitHub runs the tests again after every push (the "tests" check on the repository page).

## A new version number

1. Raise `__version__` in `src/samocr/__init__.py` and add a section to `CHANGELOG.md`.
2. Commit and push as above.
3. Tag it: `git tag v0.2.0` then `git push --tags`.

The tag starts the "publish" workflow: GitHub runs the tests, builds the package and uploads it to PyPI, so `pip install samocr` gets the new version a few minutes later. The tag must match `__version__`, and a version number can be uploaded only once.

## The diagram

The README shows `docs/architecture.svg` through a link ending in `?v=N`. GitHub keeps images in a cache, so raise N whenever the picture changes.

## New model files

Model files are not stored in the repository. Each set is attached to a GitHub release named `models-vN`, and the package downloads it on first use and checks it against `src/samocr/models.json`.

1. Put all twelve files in a folder and write their checksums into `src/samocr/models.json`: `detector.pt`, `recognizer.pt`, `char_counts.npz` and `words.npz` are downloaded on first use, `edges.pt`, `recognizer_tall.pt`, `recognizer_light.pt`, `recognizer_large.pt`, `recognizer_large_tall.pt`, `roles.pt`, `tables.pt` and `lines.pt` the first time they are needed. Files that did not change still go into the new release.
2. Raise `MODEL_VERSION` in `src/samocr/models.py` (for example to `models-v8`).
3. On GitHub: Releases, Draft a new release, tag `models-v8`, attach the twelve files, Publish.
4. Commit and push `models.json` and `models.py`.

Until the release exists, set `SAMOCR_MODELS` to the local folder to use the new files.
