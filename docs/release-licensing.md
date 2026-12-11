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

The project owner confirmed that Arrituta and GafTel are their own
identities, that Vibe Nuage Agent was a development tool they used, and
that they no longer use Vibe or maintain a Pro subscription. They
reaffirmed Apache 2.0 for the core. This resolves the identity question
for the two personal aliases.

### Historical Vibe terms

The 14 author commits and nine additional co-author commits attributed
to Vibe span November 24 through December 4, 2026. Their cumulative
diffs touch 213 paths still present at RC1, including 76 source files
and 87 test files. The affected areas include orchestration, the tool
gateway, quota and provider fallback, web and document operations, MCP,
memory, projects, and conversations. One attributed commit has no
changed paths. These counts describe Git history. They cannot identify
which lines Vibe generated. A scan of source, tests, examples, and
scripts found no explicit copied-code or external-license markers.

The published standard commercial terms effective September 25 and
consumer terms effective October 8 (EEA) and October 12 (rest of world)
predate the attributed commits. They assign Mistral's rights in eligible
output to the customer or user. The reviewed provisions support
redistributing independently distributed generated code to the extent
the applicable terms grant rights in it. Service integration and
third-party content have separate restrictions. The commercial
termination provision ends service access and the consumer provisions
preserve accrued rights. No reviewed clause revokes an eligible output
assignment when a Pro subscription ends.

The historical account agreement and any overrides remain unverified.
The assignment conveys Mistral's rights and cannot clear rights held by
others. If a separate agreement or incorporated third-party material
surfaces, identify the affected files and evaluate the specific grant.
Preserve compatible material with its required notices, or independently
reimplement or remove affected code where permission is unavailable.
Keep account agreements and personal data out of public artifacts.

[Commercial terms](https://legal.mistral.ai/terms/commercial-terms-of-service/) ·
[EEA consumer terms](https://legal.mistral.ai/terms/eu-consumers-terms-of-service/) ·
[Rest-of-world consumer terms](https://legal.mistral.ai/terms/row-consumer-terms/) ·
[Additional terms](https://legal.mistral.ai/terms/additional-terms/)

### Apache packaging qualification

A private offline build from RC1 used the official unmodified Apache 2.0
text and the SPDX expression `Apache-2.0`. The wheel reported
`License-Expression: Apache-2.0` and `License-File: LICENSE` and the
source distribution reported the same expression. Both contained an
exact copy of the official text. The release tree remains pending the
rights gate. Determine whether incorporated material carries attribution
that must be included in NOTICE before distributing the core.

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

PyPI returned provenance statements whose subject filenames and SHA-256
digests matched 12 of the 17 exact native wheels, including the
`tokenizers` wheel published by the Hugging Face release workflow.
The public endpoints returned no statement for `fastuuid`,
`pydantic_core`, `PyYAML`, `regex`, or `tiktoken` for the
selected artifacts. The review compared statement subjects with local
artifacts. Signature verification and complete compiled-component
inventories remain pending. ELF dependency inspection identifies
dynamic library references and cannot enumerate statically linked
components, including Rust crates.

Keep the portable wheelhouse as qualification evidence until binary
component, copyright, notice, and source obligations are documented.
Once core rights are cleared, a viable distribution path is to ship the
pure-Python wheel and source distribution and let users obtain pinned
dependencies directly from the original registry before offline use.

The review covers the selected Linux wheelhouse only. Any Windows or macOS
offline bundle would need its own exact wheel and binary review. Models are
separate and must be obtained under their own license.

Audit evidence is under
`/workspace/hive-mission-evidence/v1-rc1/licensing/`. It includes the
unmodified official Apache text, the hash-pinned upstream tokenizers source
license and Cargo lock, the wheel notice inventory, and unmodified notice
files extracted for review.

## Independent delivery channels

| Channel | Qualification evidence | Remaining release gate |
| --- | --- | --- |
| Standard wheel and sdist | Exact RC1 artifacts match the independently rebuilt checksums. The private standard qualification directory contains both artifacts, their source commit, the hash-pinned API dependency manifest, and SHA-256 sums. | Apply Apache metadata after core rights clearance, rebuild both artifacts reproducibly, and regenerate checksums. Install dependencies directly from PyPI using the hash-pinned requirements and install the verified HIVE artifact with `--no-deps`. |
| Complete offline bundle | Separate locked wheelhouse and prior Fedora offline verification. | Complete notice, attribution, and corresponding-source review for the exact redistributed binaries. Hold this archive until those obligations are satisfied. |

The hash-verified tokenizers sdist contains distinct Rust manifests for
the Python binding and library. Its Maturin configuration selects PyO3
extension-module and ABI3 features. The library manifest declares
Oniguruma and the C++ suffix-array path among its default features.
The source lock contains 151 registry package candidates with
checksums. That candidate set includes optional and platform-specific
dependencies. Match the exact Linux build configuration and native
inputs before treating any subset as the shipped component inventory.
The recorded source build inventory is
`licensing/tokenizers-source-build-inventory.json` in the evidence directory.

The review of author names and import-related commit subjects found
no additional named contribution source at RC1. The source review
cannot verify whether account-specific terms applied or whether any
generated material incorporated unattributed third-party code. If
separate terms or imported material were used, retain the relevant terms
or identify the material privately so its redistribution rights can be
checked.
