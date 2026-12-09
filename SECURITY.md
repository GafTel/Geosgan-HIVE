# Security policy

Report suspected vulnerabilities privately to the repository owner via the
GitHub security advisory interface if private reporting is available. If it is
disabled, use a private channel agreed with the owner. Public issues are
appropriate for non-sensitive defects. Include the affected commit, platform,
configuration boundary and observed impact. Omit credentials, private prompts
and raw user data.

The supported configuration is a local, authenticated server. Its controls
assume a trusted OS account and local application process. Keep external tools
disabled until explicitly authorized. The zero-cost gate uses loopback-only
inference for its bundled profile. An advertised free tier is insufficient
evidence of billing protection. Memory and backups may contain plaintext. See
[the memory storage and disposal notes](docs/persistent-memory-engine-m7.md).

The release maintainer should require CI on main, review security and
dependency alerts, keep repository and CI credentials least-privileged, and
publish artifacts only after reviewing their source, hashes and license terms.
