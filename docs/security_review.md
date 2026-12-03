# Security review — 2026-12-03

**Fix the unsigned IPA reference-bundle extraction first.** The build currently lets an externally supplied artifact write into the same checkout that supplies its verification code. The consequence is loss of confidence in the resulting IPA even if the build reports successful model parity.

This is a static review of the working tree. It sampled the two iOS workflows, model loading and export, collection, selection, upload and desktop HTTP paths, native dictionary lookup, and their workflow documentation. Severity reflects the prerequisite access as well as impact. Findings describe behavior visible in source. No live service, CI job, external host, or model artifact was exercised. Dependency advisories, repository permission settings, devices, private credentials and historical datasets were outside the review. No incident is established.

| Priority | Finding | Access or condition | Primary impact |
| --- | --- | --- | --- |
| High | Reference archive writes into the checkout | An authorized dispatcher selects an untrusted bundle and its matching digest | Build and verification integrity |
| High, conditional | Full Python deserialization across checkpoint import boundaries | An operator or build imports a checkpoint whose producer is untrusted | Code execution with the loader's privileges |
| Medium | Inspector admission and retention limits do not bound resource use | A client can reach the running loopback tool, or normal use accumulates uploads | Memory, disk, retention of source photos |
| Medium | Tabelog's byte limit applies after download | An allowed upstream serves an oversized response | Collector memory and availability |
| Low on a single-user machine | Selection mutations trust local callers | Another process can reach the loopback review service | Integrity of human selection decisions |

### 1. Protect the IPA build checkout

The functional job accepts a reference URL and its SHA from the same dispatch. It verifies transport integrity, then extracts the archive at the repository root. It immediately imports a Python verifier from that checkout and subsequently runs the parity script there. Even an ordinary relative archive member can collide with a tracked file. This finding does not depend on traversal behavior in the macOS tar implementation. The job requests repository contents write permission for draft asset access, increasing the importance of keeping the privileged download separate. The download helper already restricts bearer authentication to the repository asset API. [Unsigned workflow, functional job](../.github/workflows/stage4_ios_unsigned_ipa.yml)

**Fix and acceptance.** Pin an independently reviewed manifest of release asset identities. Extract under a fresh temporary data root, allow only the expected data paths and regular files/directories, and bound member count and expanded size. Copy verified files individually into designated asset locations. Run verification and compilation with read-only permissions where possible. If draft access requires elevated permissions, isolate retrieval in its own job. Check with a small fixture that an unexpected ordinary filename is rejected, the checkout stays clean, and the approved bundle still passes the existing parity gate.

### 2. Separate model weights from trusted training resume state

`resolve_checkpoint_state` accepts an optional expected digest and calls `torch.load(..., weights_only=False)`. The Stage B resume path also uses unrestricted loading. A Python pickle can execute code during load, before model keys or tensor shapes are checked. The promoted loader is better protected because it checks a workspace-confined file against the repository registry. The L4 export workflow takes its expected checkpoint digest as a dispatch input, so its protection depends on the independent provenance of that input. [Shared checkpoint loader](../src/recognition/checkpointing.py) · [Resume path](../src/recognition/trainer_v2.py) · [Registry loader](../src/recognition/current.py) · [L4 export caller](../scripts/deployment/export_and_verify_l4_coreml.py) · [L4 workflow](../.github/workflows/stage4_ios_l4_ipa.yml)

**Fix and acceptance.** Export tensor-only inference weights plus explicit architecture, vocabulary and normalization metadata. Require trusted manifest digests for imported assets and a restricted loader for inspection/export. Keep legacy full-state resume behind a separate trusted-artifact path. Validate RAW and EMA inference parity and a real full-state resume, including optimizer and random state, before switching formats.

### 3. Bound inspector work before decoding, and bound disk retention

The inspector binds to loopback, enforces 32 MB and 25 million pixels per image, and serializes the crop worker. Its threaded handler reads the body and decodes the image before acquiring the eight-job admission lock. Concurrent requests can therefore allocate memory outside the queue limit. Eviction removes an in-memory entry while the source PNG, crops and generated details stay on disk. This matters even with one trusted user who repeatedly inspects pages. [Inspector, `decode_upload`, `Inspector.submit`, and HTTP handler](../src/recognition/menu_inspector.py)

**Fix and acceptance.** Reserve bounded upload/decode capacity before reading the body, release it on all failure paths, and set a read deadline. Offer explicit retention for review alongside a byte quota for temporary jobs. Confine any expiry operation to owned, completed job directories and preserve pinned reviews. Verify admission order, failed-upload slot release and quota behavior using small fixtures.

### 4. Enforce collection byte limits while reading

`PublicClient.get` restricts hosts, blocks redirects and sets timeouts. Requests still buffers the response before `fetch_image_bytes` checks its 20 MiB limit. HTML responses also pass through the buffered client. An oversized response from an allowed source can exhaust memory before rejection. Retty already has an example of a bounded image read. [Tabelog client and image validator](../src/data/tabelog_collection.py) · [Retty collector](../src/data/retty_collection.py)

**Fix and acceptance.** Stream into a bounded buffer with separate HTML and image budgets. Count decoded response bytes even when the server omits a length, close every response and preserve rate-limit handling. A fake response that exceeds the limit by one byte should stop consumption and produce no accepted image or manifest entry.

### 5. Protect the human-selection write endpoints on shared hosts

The review server requires loopback, rejects foreign browser origins and cross-site requests, and requires JSON. A local non-browser client can omit the browser headers. The decision, bulk, import and mode endpoints then accept changes without a reviewer credential. A local process could alter which pages downstream jobs treat as human-selected. This boundary matters especially on shared agent hosts. [Review server, `create_review_server`](../src/data/menu_selection_review.py)

**Fix and acceptance.** If local processes are separate trust principals, launch the reviewer with a per-session capability conveyed directly to its UI and require it for all writes. Keep the existing browser checks. A credential available from an unauthenticated local bootstrap would also be available to those processes. Verify that an uncredentialed local request cannot change a fixture decision and that normal UI edits and imports still work.

Existing controls worth preserving include checksum and path confinement in the promoted model registry, static-file confinement and session checks in the desktop backend, and bound SQLite parameters for the examined native dictionary lookups. These are specific controls observed in the sampled paths. [Desktop backend](../src/deployment/desktop_backend.py) · [Native dictionary store](../apps/menu_camera_flutter/ios/Runner/Stage4SQLiteStore.swift)
