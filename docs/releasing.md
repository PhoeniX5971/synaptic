# Releasing

The maintainer chooses versions, creates tags and publishes. Neither the local checks
nor CI publish anything. The current version is 0.1.0; no release has been published.

## Versioning

Synaptic follows semantic versioning.

- During 0.x, an incompatible change to the public API or to a serialized format needs a
  minor-version change and [migration notes](migration.md). Patch versions keep the
  documented contracts.
- From 1.0, incompatible changes need a major version.
- A deprecation is documented, warns where practical and stays for at least one minor
  release before removal. An urgent security fix may be faster; its compatibility impact
  is then documented.
- Each release states which earlier serialized histories and sessions it can read.

## Checklist

1. Review [support and limitations](support.md), [contracts](contracts.md) and the
   [changelog](../CHANGELOG.md). Set the version and update the migration notes.
2. Confirm that private vulnerability reporting, described in [SECURITY.md](../SECURITY.md), is still enabled.
3. On the release revision, run the commands in [CONTRIBUTING.md](../CONTRIBUTING.md):
   `check_quality.py` and `check_release.py`.
4. Push, and wait for CI to pass on that exact revision.
5. Record artifact hashes and the Python, platform and SDK versions in
   [support](support.md). Check the files in the wheel and sdist, and the license.
6. Tag, publish, then install the published artifacts and run the offline example.

## CI

[The workflow](../.github/workflows/qualification.yml) runs on every push with read-only
repository permissions and no provider credentials. Actions are pinned to commits
([checkout v6.0.2](https://github.com/actions/checkout/releases/tag/v6.0.2),
[setup-uv v8.0.0](https://github.com/astral-sh/setup-uv/releases/tag/v8.0.0)).

| Job | Runs |
| --- | --- |
| Linux, CPython 3.13 | lint, typing, tests and the release check |
| Linux, CPython 3.11, 3.12 and 3.14 | lint, typing and tests |
| macOS and Windows, CPython 3.13 | lint, typing and tests |

Other interpreters, SDK versions outside the lockfile, live providers and behaviour at
scale are not measured.
