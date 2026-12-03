# Stage 4 GitHub Actions macOS Core ML Parity & iOS IPA Deployment Guide

## Next Deployment Checklist Notes (2026-12-03 — `decodeMs + lookupMs` Mobile Speedups)

Before triggering the next iOS IPA build (`1.7.0+`), apply these pure-Dart speedups (zero model re-export required; Python-verified `3.11×` beam speedup / `-0.072 pp` CER on `Clean Held-Out v2`, and `93.1×` Trie speedup / `1,261×` fewer node visits on Rank 5):
1. **Confidence-Gated Adaptive `CharLM` Beam Search + fixed top-k scan ([canonical_ctc_decoder.dart](../../apps/menu_camera_flutter/lib/pipeline/canonical_ctc_decoder.dart)):** Replace per-frame `O(2326 log 2326)` `MapEntry` sort with a zero-allocation fixed top-K scan; route crops into Tier 0 greedy skip (`min_prob >= 0.92 & min_margin >= 4.0`), Tier 1 standard `CharLM` beam (`beam=5, topk=6`) with frame-adaptive pruning, and Tier 2 deep `CharLM` beam (`beam=8, topk=10`) on uncertain crops (`min_prob < 0.60 | min_margin < 1.5`) with blank-margin deletion rescue.
2. **3-Stage Top-10 Logit Trie + CTC Pitch Deletion Rescue → `ed = 1` Fallback ([lexicon_lookup.dart](../../apps/menu_camera_flutter/lib/pipeline/lexicon_lookup.dart)):** Keep Stage 1 exact Trie+DP (skip fuzzy on Tier-0 high-confidence crops); run Stage 2 Top-10 logit-constrained Trie (`prob < 0.90`, `skip < 0.70`) with CTC inter-peak pitch-guided deletion rescue (`gap >= 1.5 × P`, blank dip `< 3.5`); fall back to Stage 3 bounded `ed = 1` Levenshtein (`4,000` node cap, reusable row buffers) only when Stage 2 returns 0 hits.
3. **Batched page-level SQLite lookup + Dart cache ([lexicon_lookup.dart](../../apps/menu_camera_flutter/lib/pipeline/lexicon_lookup.dart), [ios_coreml_backend.dart](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart)):** Pre-fetch all page exact terms in a single Swift SQLite MethodChannel call and cache results in Dart across captures.
4. **Persistent `CharLM` cache & zero-thrash beam state ([canonical_ctc_decoder.dart](../../apps/menu_camera_flutter/lib/pipeline/canonical_ctc_decoder.dart)):** Persist bounded `lmCache` across crops and store `(p3, p2, p1)` on `_BeamState` to eliminate per-frame `pref.runes.toList()` allocations.

## Next Deployment Checklist Notes (2026-12-01)

Before triggering the next iOS IPA build, apply these three items (full details in [implementation_plan.md](implementation_plan.md) and [native_tensor_integration_runbook.md](native_tensor_integration_runbook.md)):
1. **Crop tolerance ([ppv6_postprocess.dart](../../apps/menu_camera_flutter/lib/pipeline/ppv6_postprocess.dart)):** Keep detector score thresholds (`thresh = 0.20`, `boxThresh = 0.45`) unchanged, while allowing much longer and thinner crop ratios (relax/remove lines 549–552 `shortSide < 24.0 && longSide / shortSide > 9.5` and lower `minShortPx = 16.0`).
2. **Batched crop inference ([ios_coreml_backend.dart](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart), [Stage4CoreMLInference.swift](../../apps/menu_camera_flutter/ios/Runner/Stage4CoreMLInference.swift)):** Cache `CGImage` per capture in Swift, batch all crop polygons in one `MethodChannel` call, and use Core ML `predictions(fromBatch:)` (plus optional dynamic-batch `RecognizerFeatureExtractor_fp32` bucket batching).
3. **Camera auto-focus & macro ([Stage4NativeCamera.swift](../../apps/menu_camera_flutter/ios/Runner/Stage4NativeCamera.swift)):** Prefer `.builtInTripleCamera` → `.builtInDualWideCamera` → `.builtInWideAngleCamera`, configure `.continuousAutoFocus` + `autoFocusRangeRestriction = .near` + `.continuousAutoExposure`, and add tap-to-focus.

## Security & Release-Asset Staging Contract (2026-12-03)

All Stage 4 iOS release builds (`stage4_ios_l4_ipa.yml` and `stage4_ios_unsigned_ipa.yml`) now enforce a two-job isolation and manifest-verification boundary:
- **Download-only fetch → read-only build:** The reusable [stage4_fetch_release_assets.yml](../../.github/workflows/stage4_fetch_release_assets.yml) job accepts only numeric GitHub release-asset API URLs for this repository, verifies transport SHA-256 digests, and hands opaque archives to the **read-only** macOS build job (`permissions: { contents: read }`).
- **Approved release-asset members:** [src/deployment/release_assets.py](../../src/deployment/release_assets.py) stages archives in temporary storage (never directly into the repo checkout), allows only reviewed regular files, caps archive expansion, verifies every member identity and digest against the checked-in manifest [configs/deployment/ios_release_assets.json](../../configs/deployment/ios_release_assets.json), and then copies named data files to their expected paths. **A dispatch digest alone cannot approve new content** — review and update [configs/deployment/ios_release_assets.json](../../configs/deployment/ios_release_assets.json) whenever shipping a new asset bundle.
- **Published reference archives** retain the member names recorded in the release manifest. After verifying those members, the reference staging command uses [workspace_paths.json](../../workspace_paths.json) to install them under the current deployment and recognition training directories.
- **Restricted checkpoint loading & macOS export runtime:** [src/recognition/checkpointing.py](../../src/recognition/checkpointing.py) uses restricted deserialization for inference and export. Stage 4 Core ML export requires PyTorch 2.6 (within the supported 2.x range) in its macOS export environment ([scripts/deployment/export_requirements_macos_linux.txt](../../scripts/deployment/export_requirements_macos_linux.txt)).
- **Desktop adapter & data-vs-code boundary:** The desktop HTTP adapter lives in [src/deployment/desktop_http.py](../../src/deployment/desktop_http.py) separate from the capture engine. Supported tools import no executable code from `outputs/`, but the desktop runtime and tests still reference frozen model data assets under `outputs/`; preserve those assets and their verified digests until a separate inventory/migration check is completed.

## Current functional-build update — 2026-11-23

The unsigned compile-only iOS build passed. Actual Mac Core ML runtime parity in run 45235938635 passed FP32; FP16 failed strict logit and long-line parity, so the first functional IPA ships FP32 models with matching filenames and runtime metadata. FP32 parity remains mandatory before packaging; FP16 runs only as an explicitly unshipped diagnostic. Asset delivery uses owner-approved unpublished draft releases; only the functional job has contents-write permission for draft visibility, and checkout does not persist credentials. No release is published. Earlier investigation notes below are historical, including claims that native implementation/publication remained unfinished. On-device behavior and speed still require physical iPhone testing.


**User-selected route,2026-11-23:** build an **unsigned release device IPA on GitHub**, then sign/install it on Windows using a free Apple ID in Sideloadly (AltStore Classic alternative). Follow [Windows signing instructions](windows_free_apple_id_installation.md). This supersedes signed-in-CI as the default for the personal trial: no Apple signing secrets or paid-team profile is needed in CI. The unsigned IPA still must be signed locally before installation; native inference/resource/parity gates remain mandatory. Older signed-CI sections below describe an optional alternative, not the chosen route.

Date: 2026-11-23 *(local investigation & workflow draft — zero git push, zero CI trigger, zero public asset release performed)*

## 1. Repository State & Visibility (Read-Only Inspection)
- **Repository:** `https://github.com/ccouu/Tanzaku-OCR`
- **Visibility:** **Public** (`private: false`, default branch `main`, remote size `~102 MB`, last pushed `2026-11-21T06:02:11Z`, `HEAD = cd4c6af`).
- **Local Working Tree Gap:** All Stage 3 2,105 short-recovery results, Lexicon V3 updates, Stage 4 Flutter desktop demo, Core ML export tooling, Colab `.mlpackage` artifacts, and golden fixtures exist **locally only** and have NOT been pushed to `origin/main`.
- **Public-Repo Safety Rule:** Because `ccouu/Tanzaku-OCR` is public, **do not** push restaurant photo datasets, unvetted model weights, or signing credentials. Use `workflow_dispatch` only (never `pull_request` with signing secrets), least-privilege `permissions: { contents: read }`, and explicit checksummed artifact delivery URLs.

## 2. Official GitHub-Hosted macOS Runners & Billing Boundaries
- **Recommended Pinned Runner:** Pin an explicit Apple Silicon macOS runner label (e.g., `macos-15`, `arm64`) rather than floating `macos-latest`, and log `uname -a`, `sw_vers`, and `xcodebuild -version` at job start for reproducibility.
- **Account- and Plan-Dependent Billing (No Hardcoded Rate Guesses):**
  - Standard GitHub-hosted runners are generally free for **public** repositories, whereas **private** repositories consume included monthly compute allowances at higher macOS minute multipliers and incur per-minute overages once exhausted.
  - **Artifact storage** and **Actions cache storage** are billed/quota-limited separately from compute minutes and vary by GitHub account plan (Free, Pro, Team, Enterprise).
  - Verify current runner specs, minute multipliers, and storage quotas directly on GitHub's official billing and runner reference pages before running private or high-volume CI jobs.
- **Cost & Storage Safeguards:** Always set `timeout-minutes` (`45` max), `concurrency: { cancel-in-progress: true }`, and short artifact retention (`retention-days: 1` for intermediate handoff bundles, `7` for parity reports).

## 3. Explicit Asset Delivery & Validated Bundle Handoff (No Assumed Local `outputs/`)
Because `origin/main` does not track the pinned Stage 4 models, vocab, CharLM, Lexicon V3, SQLite DB, or golden fixtures, the draft workflow (`stage4_ios_coreml_parity_and_build.draft.yml`) enforces a strict two-bundle contract:
1. **Job 1 (`macos_coreml_parity_and_unsigned_ios_build`):**
   - Downloads and SHA-256 verifies **both** `coreml_mlpackages_bundle.tar.gz` (Colab-converted FP32/FP16 `.mlpackage` models) **and** `stage4_reference_validation_bundle.tar.gz` (containing ONLY the 6 pinned Stage 4 reference assets, frozen `golden_fixtures/`, and `menu-101.jpg` mapped to their exact repo-relative paths — zero restaurant dataset bulk).
   - Verifies all 6 pinned assets via `verify_pinned_stage4_bundle(strict=True)`.
   - Runs mandatory Mac Core ML `.predict()` parity (`scripts/deployment/verify_coreml_runtime_parity.py` for `fp32` and `fp16`) **BEFORE** `flutter build ios --release --no-codesign`.
   - Stages and uploads a checksummed `stage4-validated-ios-runtime-bundle` handoff artifact (`fp16/*.mlpackage` + 4 non-model runtime assets + parity reports + `validated_handoff_manifest.json`).
2. **Job 2 (`optional_signed_ios_ipa`):**
   - Downloads `stage4-validated-ios-runtime-bundle` from Job 1, verifies `passed == true && runtime_verified == true` and every SHA-256 in `validated_handoff_manifest.json`, and compiles `.mlpackage` → `.mlmodelc` via `xcrun coremlcompiler compile` into `apps/menu_camera_flutter/ios/Runner/Stage4Bundle/`.
   - **Enforces a native-plugin readiness guard:** refuses to produce a functional signed OCR IPA while `CoreMLMenuPlugin.swift` still contains `COREML_RUNTIME_UNVERIFIED` / `unverifiedCoreMLPipeline` (unless explicitly overridden via `allow_ui_only_scaffold_ipa: true`, in which case the uploaded artifact is explicitly named `stage4-ui-only-scaffold-ipa-NOT-FUNCTIONAL-OCR`).

## 4. Unsigned Archive vs Installable Signed IPA (Critical Distinctions)
1. **Unsigned Build (`flutter build ios --no-codesign` / `xcodebuild archive CODE_SIGNING_ALLOWED=NO`):**
   - Proves Swift/Flutter compilation and produces an unsigned `.app` / `.xcarchive`.
   - **NOT installable on a physical iPhone.** Zipping an unsigned `Payload/*.app` as `.ipa` does **not** make it installable.
   - `"ad-hoc code signing"` (`codesign -s -`) is **not** Apple Ad Hoc provisioned distribution.
2. **Installable Signed IPA (Ad Hoc or Development):**
   - Requires:
     1. Apple Distribution (for Ad Hoc) or Apple Development certificate + private key (`.p12` + password),
     2. Explicit App ID / Bundle ID,
     3. Provisioning profile (`.mobileprovision`) containing the target iPhone's **UDID** and matching entitlements,
     4. `ExportOptions.plist` (`method: ad-hoc` or `development`, `teamID`, `signingStyle: manual`, `provisioningProfiles` matching the active Xcode version),
     5. Ephemeral keychain import + `xcodebuild archive` + `xcodebuild -exportArchive` + mandatory cleanup (`if: always()`).
   - **Free Personal Team vs Paid Apple Developer Program:**
     - A **Free Personal Team** is intended for local Xcode development signing on personal devices with shorter profile expiry and stricter device/app quotas, and does not provide Apple Developer portal Ad Hoc `.mobileprovision` export for CI or TestFlight distribution.
     - A **Paid Apple Developer Program** membership is required for portal Ad Hoc `.mobileprovision` profiles, TestFlight, and App Store Connect distribution. Exact fees, expiry windows, and device/app limits are account- and policy-dependent; check Apple's official Developer Program documentation and the user's existing membership before recommending any purchase.

## 5. Windows-to-iPhone Installation Reality (GitHub VM Cannot USB-Attach Local iPhone)
- A GitHub-hosted macOS runner **cannot** attach a user's local iPhone over USB, and Mac Core ML `.predict()` / iOS Simulator **cannot** measure physical iPhone 15 camera stream parity, Neural Engine (ANE) speed, peak RAM, or 10-minute thermal behavior.
- Concrete installation paths from Windows once a **signed `.ipa`** is produced:
  1. **Official Apple TestFlight** (if enrolled in Apple Developer Program): upload signed build to App Store Connect; user installs OTA on iPhone 15 via the official TestFlight app without USB or a local Mac.
  2. **Official Ad Hoc OTA (`itms-services://`) over HTTPS:** host the Ad Hoc signed `.ipa` + manifest `.plist` over HTTPS for a device whose UDID is in the provisioning profile.
  3. **Optional Local Resigning Tools on Windows (e.g., Sideloadly / AltStore):** separate optional route using the user's own Apple ID, USB cable, iPhone Developer Mode, and manual profile trust (subject to Apple's Personal Team signing rules; not a bypass of Apple signing).

## 6. App Native Backend Readiness Honesty
- **Important:** `apps/menu_camera_flutter/ios/Runner/CoreMLMenuPlugin.swift` currently implements manifest verification, ordered resolution parity validation, AVFoundation stream buffer capture, and a serialized `DispatchQueue`, but **intentionally returns structured `COREML_ASSETS_NOT_BUNDLED` / `COREML_RUNTIME_UNVERIFIED` errors** until full Swift inference is wired and parity-gated on macOS.
- Therefore, **even a signed `.ipa` built today would NOT be functional on-device OCR yet** — remaining Swift work:
  1. Load compiled `V5DetectorOBB1024.mlmodelc`, `RecognizerFeatureExtractor.mlmodelc`, and `RecognizerRecurrentHead.mlmodelc` via Core ML `MLModel`.
  2. Port 1024 letterbox + ProbIoU rotated NMS + `line_crops` rectification & H64 bucketing (`128/256/384/512`) + host `valid_T` prefix slicing + `>512px` 100px-overlap window merging to Swift.
  3. Port canonical CTC folding + Unicode-scalar CharLM V2 R1 beam decoder (with 326 expanded-char fallback) + Lexicon V3 Trie/DP + read-only SQLite `culinary_menu.db` lookup to Swift.
  4. Pass `scripts/deployment/verify_coreml_runtime_parity.py` (FP32 + FP16) on macOS before bundling `.mlpackage` assets into Xcode.

## 7. Primary Official References Checked (2026-11-23)
- GitHub-hosted runners: https://docs.github.com/en/actions/reference/runners/github-hosted-runners
- GitHub Actions billing: https://docs.github.com/en/billing/concepts/product-billing/github-actions
- Apple Ad Hoc provisioning profile: https://developer.apple.com/help/account/provisioning-profiles/create-an-ad-hoc-provisioning-profile
- Apple distributing apps to development devices: https://developer.apple.com/documentation/xcode/distributing-apps-to-your-development-devices
- Xcode Organizer / ExportOptions reference: https://help.apple.com/xcode/mac/current/en.lproj/dev60b6fbbc7.html
