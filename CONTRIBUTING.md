# Contributing

Read the [documentation](docs/README.md), [support and limitations](docs/support.md)
and [runtime contracts](docs/contracts.md) first.

## Setup and checks

The measured baseline is uv 0.12.10 with CPython 3.13.8 on Linux.

```sh
uv sync --frozen --all-extras --python 3.13.8
uv run --frozen --all-extras python scripts/check_quality.py
uv run --frozen --all-extras python scripts/check_release.py
```

- `check_quality.py` runs lint, type checking of the whole package and the test suite.
- `check_release.py` builds the wheel and sdist, installs core and every extra in
  isolated environments, type-checks a downstream consumer and runs the
  [offline example](examples/offline.py) from the installed package. It downloads
  dependencies.

Tests need no provider credentials and no network beyond loopback. They start local
subprocesses and threads. [CI](.github/workflows/qualification.yml) runs the same checks
on every push.

## Reporting a bug

Give a minimal reproduction that uses the public API, what you expected, what happened,
and your Python, platform and SDK versions. Remove credentials and private data from
anything you attach.

## Changes

- Add a test that fails before the fix or feature and passes after it.
- A change to public behaviour updates the [contracts](docs/contracts.md), the
  [migration notes](docs/migration.md) and the [changelog](CHANGELOG.md).
- Keep source modules focused, at most 200 lines.
- Do not silence type errors with broad ignores.
- Keep a change to one purpose and leave unrelated code as it is.
- Never commit `.env` files, credentials, raw logs or conversation transcripts. The
  [live examples](examples/README.md) are not part of the checks.

Security problems go through [SECURITY.md](SECURITY.md). Versioning and publication are
described in [release guidance](docs/releasing.md) and done by the maintainer.
