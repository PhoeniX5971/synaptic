# Security

## Reporting a vulnerability

Please do not put vulnerability details, credentials, transcripts or exploit payloads
in a public issue. Open an issue that asks for a private contact, without technical
details, and the maintainer will arrange one.

A useful report has the affected version or commit, a minimal sanitized reproduction,
the impact and any mitigation you know of. Do not test provider accounts or systems you
are not authorized to test.

Synaptic is pre-1.0 and offers no response-time guarantee or security-maintenance
window. The environments it is measured on are listed in [support](docs/support.md).

## What Synaptic does not do

Synaptic runs the tools your application gives it; it is not a sandbox. Provider
credentials, permission policy, host isolation and recording of external effects are
the application's responsibility. Cancelling a run cannot undo a remote effect that was
already sent, or stop a thread that is already running. See
[runtime contracts](docs/contracts.md) and [limitations](docs/support.md) before
deploying.
