# Release process

OVOW-authored code is MIT-licensed, but this repository vendors components
under non-commercial and other restricted licenses. The assembled repository
must be described as a **mixed-license, non-commercial research source
release**, not as an OSI-approved open-source distribution.

## Human approval gates

Before making the repository public, maintainers must:

1. obtain organizational/legal approval for the mixed-license distribution;
2. confirm publication rights for `assets/` and the example images/videos;
3. verify that all credentials formerly used during development have been
   revoked or rotated; and
4. review `NOTICE` and `THIRD_PARTY.md` against the exact vendored snapshot.

## Automated gate

Run the static audit from a clean checkout:

```bash
bash scripts/release/check_release.sh
```

Create an optional uploadable source archive from committed files only:

```bash
bash scripts/release/make_source_archive.sh
```

Never package the working directory with a recursive `tar` command. Use
`git archive` through the script above so ignored credentials, outputs,
weights, caches and local configuration cannot enter the release.

For the first public push, use this sanitized repository and its clean Git
history. Do not push a development repository whose historical commits
contain components listed in `configs/restricted_components.tsv`.
