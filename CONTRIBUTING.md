# Contributing

Open an issue before a large change. A new method needs a source and a simulation, and a new
dependency needs a strong reason; [DESIGN.md](DESIGN.md) says why.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.14 and the tools.

```bash
make setup     # install
make check     # Ruff, Pyrefly, Skylos and the tests: what CI runs
make format    # let Ruff fix the format
make figures   # draw the two figures of docs/guide.md again
make help      # list the other targets
```

Write the test first. The Python and the commands in `README.md` and `docs/guide.md` are tested
too. When a decision rule changes, run `make simulate` and update the tables in `docs/decisions.md`.

## Release

Once, before the first release:

1. Sign in to [PyPI](https://pypi.org) and open *Your account, Publishing*.
2. Under *Add a new pending publisher*, choose GitHub and enter: project `heldfixed`, owner
   `slavadubrov`, repository `heldfixed`, workflow `publish.yml`, environment `pypi`.
3. In the GitHub repository, open *Settings, Environments*, create `pypi`, and add yourself as a
   required reviewer. No password or token is stored anywhere.

For every release:

1. Set the version in `pyproject.toml`, run `uv lock`, and put the date in `CHANGELOG.md`.
2. Merge that to `main`, and wait until CI passes.
3. Create the release: `gh release create vX.Y.Z --title vX.Y.Z --notes "See CHANGELOG.md"`.
4. Approve the `pypi` job in *Actions*. It builds the package, checks that the tag is the version,
   and uploads it.

PyPI never accepts the same version twice. After a mistake, raise the version.
