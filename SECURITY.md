# Security Policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[Security Advisories](https://github.com/citizenadam/kingbalancemusic/security/advisories/new)
("Report a vulnerability"). Do not open a public issue for a security problem.

Include what you affected (endpoint, UI action, file), the steps to reproduce and the impact
you expect. You should get an acknowledgement within a few days.

## Notes on the threat model

- The studio binds to `127.0.0.1` by default and has no authentication: treat it as a local
  desktop tool. If you expose it on a network, put an authenticating proxy in front of it.
- It executes the configured Python inference bridge with local file access; the `-python`
  and `-runs` flags decide which interpreter and which directory are used.
- Model weights are downloaded from the Hugging Face repositories listed in the README; only
  use the official repository ids.

## Supported versions

The `main` branch is the supported version.
