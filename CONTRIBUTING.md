# Contributing to SamOCR

Thank you for helping. Bug reports, pages that SamOCR reads badly, and fixes are all welcome.

## Reporting a problem

Open an issue with:

- the SamOCR version (`pip show samocr`), your operating system and Python version;
- the command or code you ran, and the size you used (`--quality light`, `standard` or `large`);
- what came out and what you expected;
- the page, if you can share it.

**Only share pages you are allowed to make public.** Anything you attach to an issue is public. Leave out personal details, account numbers, signatures and anything confidential, or make a copy with those parts covered. A page you cannot share can still be described: the kind of document, how it was made (scan, phone photo, PDF from a program) and what went wrong.

Security problems go privately, as `SECURITY.md` describes, not in an issue.

## Sending a change

1. For anything bigger than a small fix, open an issue first and say what you want to change, so we can agree on the approach before you spend time on it.
2. Fork the repository and make your change on a branch.
3. Set up and run the tests:

   ```
   git clone https://github.com/YOUR-NAME/SamOCR
   cd SamOCR
   pip install -e ".[test]"
   pytest -q
   ```

   No GPU is needed. On a machine without one, install the CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
4. Open a pull request. Say what it changes, why, and how you checked it. GitHub runs the tests on Linux, Windows and macOS with Python 3.10 and 3.12; they must pass.

## What a change should look like

- **Small and focused**: one fix or one feature a pull request.
- **Tested**: a new function or rule comes with a test in `tests/`. A fix for a bug comes with a test that failed before it.
- **Readable**: type hints on new functions, a short docstring saying what each does, and the style of the code around it.
- **No new dependencies** without asking first: SamOCR needs only NumPy, Pillow, PyTorch and pypdfium2, and that keeps it easy to install and to approve in companies.
- **Measured, if it changes what is read**: a change to how text, tables or layout are read should say on which pages it was tried and what got better and worse. The README's "How it compares" section shows the kind of measures used. A rule that helps one document but hurts others will not be taken.
- **No network use**: SamOCR reads everything locally, and the only download is the model files. Changes must keep it that way.

## Model files

The trained networks are published as release files, not in the repository, and the training code is not part of it. Pull requests cannot change the models. If SamOCR reads a kind of page badly, an issue with example pages helps most: they show what the next training round needs.

Pages offered for training or testing must be under a licence that allows it (public domain, or a licence such as CC BY or CDLA-Permissive), and must not hold personal details.

## Licence

SamOCR is under the Apache License 2.0. By sending a pull request you agree that your contribution is licensed under the same terms (section 5 of the licence). No separate agreement is needed. Only send code you wrote yourself or that is under a licence that allows this.

## Behaviour

Be kind and patient with each other. Comments are about the work, never the person.
