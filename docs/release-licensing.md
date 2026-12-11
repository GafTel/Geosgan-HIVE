# RC1 licensing and redistribution review

The owner conditionally authorized Apache License 2.0 for the GEOSGAN HIVE
core. Approval covers the core code only. Brand and trademarks, separately
licensed models, and future independent commercial modules require their
own terms. The license file and package grant remain pending verification
of the applicable copyright and redistribution rights.

## Core contribution provenance

At RC1 commit `35dff24`, 105 commits are attributed in Git to Arrituta (82),
Vibe Nuage Agent (14), and GafTel (9). The history contains 144 co-author
trailers and zero Signed-off-by trailers. The tracked repository and its
available history show no project license file, contributor agreement, or
Developer Certificate of Origin record. Selected GitHub commit records
corroborate that some commits are associated with GitHub accounts or signed.
Commit attribution, co-author trailers, and signature verification identify
contributions and do not establish a copyright grant.

The owner needs to establish the right to license every incorporated
contribution and imported work. Attribution names can represent aliases,
automation, or assisted authoring. Determine the actual rights holders and
retain any applicable assignment, contribution terms, or permission records
in an access-controlled location. No private contracts or author emails
belong in release artifacts.

After verification, copy the official Apache License 2.0 text without
changes to the root `LICENSE`. Use `Apache-2.0` as the SPDX expression in
`project.license` and include `LICENSE` plus any applicable notice files in
the distribution. Keep any optional copyright application language and
trademark scope statements outside the official text. Verify the built
metadata and packaged files before approval.

[Official legal text](https://www.apache.org/licenses/LICENSE-2.0.txt) ·
[Apache FAQ](https://www.apache.org/foundation/license-faq.html)

## Artifact and dependency findings

| Artifact | Verified contents | Redistribution status |
| --- | --- | --- |
| RC1 core wheel | Pure Python wheel with no compiled libraries or bundled dependency wheels. Runtime dependencies are declared in metadata. | **Blocked pending rights verification** for the core. |
| RC1 source distribution | Project source, docs, config, examples, and synthetic test TLS fixtures. It has no bundled dependency wheels. | **Blocked pending rights verification** for the core and any material incorporated into the source. |
| Linux CPython 3.12 offline bundle | 65 exact registry wheels with SHA-256 integrity. An inventory captured 78 unmodified license or notice entries across these wheels. The original wheels retain their packaging and notices. | **Blocked for public redistribution** pending core rights verification and complete third-party review of native material and notices. The bundle was used for controlled qualification. |
| Native dependency contents | 17 of the selected wheels contain native objects. Distribution metadata describes top-level packages and can omit compiled or bundled components. | **Pending** review of exact binary provenance and applicable notice and source obligations. |
| `tokenizers 0.23.3` | The selected wheel has no detected license file or license expression. The SHA-256-verified source distribution includes the Apache 2.0 license and the Rust dependency lock. | **Pending** matching the selected wheel to its exact build inputs and identifying required notices for compiled components. |

The initial filename scan missed `tqdm`'s British-spelled `LICENCE`. The
corrected inventory includes it and records MPL 2.0 and MIT metadata.
Other observed terms include MIT, BSD, Apache 2.0, and MPL 2.0. Companion
Python packages retain their own licenses. For a public bundle, retain
applicable licenses and copyright notices, satisfy any Apache NOTICE
requirements, and verify any applicable MPL source obligations. Include a
third-party inventory that identifies the exact redistributed artifacts and
notice locations. A project NOTICE must carry applicable attribution from
incorporated material. It cannot grant rights or change license terms.

PyPI returned a publishing attestation for the exact `tokenizers` wheel
whose stated SHA-256 matches the local artifact. The published provenance
identifies the `huggingface/tokenizers` release workflow. The digest check
does not establish the binary's complete component inventory or obligations.

The review covers the selected Linux wheelhouse only. Any Windows or macOS
offline bundle would need its own exact wheel and binary review. Models are
separate and must be obtained under their own license.

Audit evidence is under
`/workspace/hive-mission-evidence/v1-rc1/licensing/`. It includes the
unmodified official Apache text, the hash-pinned upstream tokenizers source
license and Cargo lock, the wheel notice inventory, and unmodified notice
files extracted for review.
