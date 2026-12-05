# Token-efficient menu screening and labeling

Required for future scraping-to-evaluation runs (2026-11-26). Implements recommendations 1, 2, 4, 5 and 6 from the token-saving review. Preserve the seven-image collection minimum, PP-OCRv6 crop backend, human selection and frozen restaurant/near-duplicate group splits.

## 1. Content-based caching

Use src/data/vlm_efficiency.py ResultCache and VLMGateway. Keys bind model, task/prompt/schema/policy, inference settings and actual image content. Crop keys also bind geometry, reading orientation, domain and split; screening keys bind EXIF-upright pixels, resolution policy and confidence threshold. Repacking/filenames/display IDs alone do not invalidate an unchanged crop result; pixel, geometry, orientation, prompt, model or split changes do.

Verify cached payload hashes and exact contracts. Do not trust legacy filenames, file size or source IDs. Write cache entries atomically and retain raw responses plus available SDK token-usage metadata. Completely cached labeling runs need no API key. --cache-dir can share compatible work across batches; its source-derived contents follow dataset access rules. Unknown splits are isolated per record; train/val/test do not share cached labels.

## 2. One visual transcription, then text-only enrichment

First obtain faithful full visual transcriptions and validate slots. Deduplicate eligible OK TRAIN strings, then send text-only batches for culinary-term extraction, semantic splitting and translation. Do not resend images for routine dictionary processing. Text cache keys include model/prompt and target language (CLI default en; configurable with --target-language).

term_candidates.jsonl contains full text, exact term/codepoint spans, split components, translation/status, model/cache identity and all contributing crop IDs. Empty term lists are valid for non-culinary lines. Uncertain translations remain provisional. Semantic outputs never rewrite visual labels. Val/test/unassigned records do not enter enrichment/dictionary inputs. Text-enrichment requests contain no image parts.

As implemented2026-11-27, concurrent unique-text batches (workers6, batch_size64 defaults) preserve valid cached results and export unfinished records with enrichment_status=UNRESOLVED, counted by unresolved_enrichment_count. These are not successful empty-term extractions and do not establish dictionary completion; actual billing/transport failures still propagate.

Candidates feed downstream dictionary preparation; they do not activate production assets. CTC inventory still comes from full TRAIN labels before semantic filtering, not extracted terms.

## 3. Repair unresolved crops only

src/data/ppocrv6_vlm_labeler.py validates each response immediately. Missing, duplicate, empty-OK and malformed slots are unresolved; valid slots are persisted. New numbered canvases contain only unresolved crops; do not resend resolved OK/NOISE slots. UNCERTAIN/TRUNCATED crops receive at most the configured repair budget and remain excluded from CTC export if unresolved visually.

Default --repair-rounds 1 permits one repair round after the initial request. --items-per-canvas controls request size; preserve glyph readability. Fail with valid partial results cached if missing/malformed slots remain after the budget; do not silently drop or invent labels. Persist final uncertain/truncated states so completed reruns do not repeatedly spend tokens. Request caching preserves raw responses across interruption. Transport failures have separate bounded retries.

Rule12 now requires high certainty for every character and rejects guessed boilerplate/packed multiline text. crop_contract hashes the prompt, invalidating earlier prompt-dependent cache entries. Changed pixels/geometry/orientation also require fresh identities even if filenames repeat.

Export normalized results through the shared parser, restoring original canvas/crop IDs and aliases. Do not rely on the legacy parser alone to detect duplicate responses.

## 4. Coarse screening and selective zoom

scripts/data/run_retty_batch_ppv6_prep.py delegates to src/data/vlm_page_screening.py. Screen EXIF-upright originals at --screen-low-max-side 768; only REVIEW/ambiguous/low-confidence orientation or malformed responses escalate to --screen-high-max-side 1536. Both are configurable. These views are for VLM screening only; originals and PP/transcription quality remain intact.

At most one high-resolution escalation occurs per policy. Persistent REVIEW remains ineligible. Record the resolution history and final decision. Validate the frozen original SHA before using cached results and preserve source identity plus rotation mappings.

## 5. Deduplicate before paid calls

Hash decoded crop pixels and EXIF-upright page pixels before calling VLM. Identical compatible crops within a split share a result while retaining all source/crop records. Geometry/orientation/prompt/model must match for label reuse. Exact source/crop duplicates spanning frozen splits fail before paid calls so grouping can be repaired.

Perceptual dHash similarity generates review candidates only; near-duplicates never automatically inherit labels, disappear from seven-image collection audits, or change splits. Reports contain at most 1,000 near-duplicate pairs; absence from a capped report is not proof of uniqueness. Keep collection SHA and restaurant-group deduplication.

## Entry points and audits

Run existing page preparation and PP extraction, then:

~~~powershell
.venv-recognition\Scripts\python.exe -m src.data.ppocrv6_vlm_labeler --out-root <pp-crop-root> --domain menu --model gemini-3.8-flash --workers 6 --repair-rounds 1 --target-language en
~~~

Menu mode enables text-only enrichment by default. Magazine mode remains transcription-only unless --enrich-terms is supplied. --no-enrich-terms explicitly runs transcription only; complete required dictionary preparation separately before claiming end-to-end completion.

Audits: vlm_dedup_audit.json; vlm_work request prompt/response/validation files; vlm_responses_normalized.jsonl; labeled_crops.jsonl; ctc_labels.txt; term_candidates.jsonl; vlm_efficiency_summary.json. Screening writes page_screening/dedup_audit.json and per-source vlm_raw records with resolution history. Request cache entries retain SDK usage metadata when available. Measure accepted labels and retries before claiming numeric savings.

These changes do not enable dictionary-lookup shortcuts, Batch API billing discounts or lower-quality pseudo-label acceptance.

## Future Dictionary Refinement & iPhone Deployment Backlog (Marked 2026-12-04)

1. **Structured Full-Dish + Diner Info Extraction (`text_enrichment_v2`, `gemini-3.8-flash`, `thinking_budget=0`):** Save full regional/compound dishes (e.g., `丸干しこまい` with `name_en`, diner `description_en`, and script `aliases` like `丸干しコマイ` / `丸干し氷下魚`) so exact matches provide rich dish context.
2. **Reusable Role-Tagged Components, Explicit Proper Nouns, Notices & Kana/Kanji Aliases:** Save extracted atomic components with `semantic_role` (`dish`, `ingredient`, `preparation`, `sauce_flavor`, `qualifier`, `meta_notice`, `course_modifier`, plus distinct proper-noun roles `proper_origin` for country/prefecture/county/region names like `愛知県産`/`北海道`/`フランス産`/`三崎`, `proper_brand` for sake/wine/drink/food brands like `新政`/`黒霧島`/`獺祭`, and `proper_shop` for brewery/restaurant names like `新政酒造`/`石川亭`, with an explicit `is_proper_noun` flag so the iOS app can badge, preserve original names, or attach tap-to-expand brand/region cards differently), concise `component_en`, `canonical_jp`, and script `aliases` (e.g., `丸干し` as `preparation`, `こまい` ↔ `コマイ` ↔ `氷下魚`, `おもに` ↔ `主に`, `売り切れゴメン` ↔ `売り切れ御免`). In the full `gemini-3.8-flash` refinement batch, also emit an optional `components` array on compound entries (e.g., `丸干しこまい` → `丸干し` + `こまい`, `甘エビの唐揚げ` → `甘エビ` + `唐揚げ`) so missing reusable sub-components are harvested automatically to translate unseen exact terms compositionally; backfill kana/katakana lookup aliases from existing JMdict `reading_hiragana` entries, and clean noisy JMdict glosses (`刺し`, `唐揚げ`, `田楽`, `ピザ`, Latin binomials).
3. **Multi-Sense Disambiguation:** Support context-keyed senses for ~30–50 ambiguous menu terms (`もも`, `モモ`, `バラ`, `生`, `梅`, `かわ`) using whole-line co-occurrence (handling separated tokens like `特選国産和牛とろもも`) plus `item_grouping.py` section context for standalone crops.
4. **Japanese Sake / Shochu / Whisky / Wine Brand Tasting Cards:** Ingest Sakenowa Open Data (with required attribution link to `https://sakenowa.com`, plus ~44-term collision blocklist) + Wikidata/Retty drink brands, paired with ~50 reusable drink style/serving modifiers.
5. **Non-Term Verb Boilerplate & iOS Prose Fallback:**
   - Add a ~60–80 phrase (~150 surface variants) menu boilerplate verb pack (`入ってます`/`入っています`, `使っています`, `付きます`, `ご用意しております`, `お召し上がりください`, `選べます`, etc.) as `role="meta_phrase"`.
   - Guard 1-char verb-stem kanji (`入`, `焼`, `揚`, `煮`, `蒸`, `付`) in DP segmentation when immediately followed by hiragana verb-inflection endings (`っ`, `い`, `え`, `き`, `げ`, `し`, `れ`, `わ`) so `入ってます` never splits into `入` + `[ってます]`.
   - **3-Tier `unknown_jp` Display & User Report Policy (iOS Build):** Never silently delete `unknown_jp` (prevents hiding critical ingredients/modifiers):
     1. `0% < unknown_jp ≤ 35%` (partial dish / regional or shop name): render inline as a subtle muted pill (original JP or romaji + JP, no `[brackets]`) with 1-tap **"Report missing word"** to feed the dictionary improvement loop.
     2. `unknown_jp > 35%` or `unmatched_jp` (marketing prose / store notices): route to Apple's on-device `Translation` framework (iOS 17.4+/18+, offline, $0) with a subtle `Auto` tag (falling back to original JP if language pack is not installed).
     3. Stray 1-char kana / OCR noise (isolated `っ`, `ー`, `て`): hide on the main camera overlay (retain raw OCR in tap-to-inspect detail sheet).
6. **Multi-Language Launch Set (Top 5: `en`, `zh-Hant` + HK overlay, `zh-Hans`, `ko`, `de`; Phase 2: `th`, `es`, `fr`):** Refactor SQLite to `term_translations(term_id, lang, name, component_text, description)` and add lightweight per-language compositional assemblers (`zh-Hans`/`zh-Hant`/`ko` head-final; `en`/`de` hybrid; Phase 2 `th`/`es`/`fr` head-initial), preserving internal `・`/`/` splitters, `(...)` parenthetical sub-clauses, and Arabic + kanji prices/range counters. Generate `zh-Hans` (Mainland) and `zh-Hant` (Taiwan-standard culinary terms) jointly in the same `gemini-3.8-flash` pass (sharing one Chinese assembler), with `zh-Hant-HK` derived via a ~80-term HK culinary override overlay (<5 KB).
7. **Pre-Flight Schema & QA Gate Before Full `gemini-3.8-flash` Batch:**
   - Pre-clean & deduplicate candidate terms (strip trailing prices/unbalanced parens like `コマイ(2本`, enforce split isolation).
   - Capture `reading_hiragana` (for diner pronunciation/ordering) and explicit-ingredient `ingredient_cues` (`pork`, `beef`, `seafood`, `shellfish`, `alcohol`, `raw`, `spicy` — strictly explicit-name cues, never fabricated allergen-free claims) in the same pass.
   - Validate strict role enum, concise gloss length, and zero cross-script leakage before caching; run a 100-term golden QA batch first before launching the full 30k Batch API run (before Dec 31, 2026 intro pricing ends).

## Next iOS Deployment Backlog (`v1.9.0`)

1. **Photo Library Import Stopwatch Bug Fix (`capture_home_screen.dart` + `CoreMLMenuPlugin.swift`):**
   - Start `clientSw` **after** `pickPhotoFromLibrary()` returns (and report real Swift EXIF-upright + JPEG encode latency natively) so `encode`, `uploadAck`, and `Album→Result` no longer include user Photo Library browsing time. Rename `uploadAck` to `queueAck` on iOS.
2. **Neighbor-Contour Overlap Masking on iPhone (`Stage4CoreMLInference.swift`):**
   - Port `src/data/overlap_mask.py` (`neighbor_contour & ~self_contour + Hard Mask + Head/Tail Mean Fill`) into `Stage4CoreMLInference.swift` (`recognizeCropBatch` / `rectifyAndScaleToH64`) using all page polygons so overlapping neighbor text is masked before Core ML recognition.
   - Because `crop_preview_png` is already encoded directly from `stripCG`, the box inspector (`CropDetailPopup`) will automatically display the masked crop image instead of the unmasked original box.
3. **Fix PP-OCRv6 Detection Confidence Settings (`settings_sheet.dart`, `ppv6_postprocess.dart`, `ios_coreml_backend.dart`):**
   - Rename legacy `"YOLO Detection Confidence"` label to **PP-OCRv6 Detection Threshold**.
   - Expose effective DBNet thresholds — both **Box Confidence (`box_thresh`, default `0.45`, range `0.20..0.95`)** and **Pixel Threshold (`thresh`, default `0.20`, range `0.10..0.75`)** — instead of hardcoding `thresh=0.20` (where DBNet box scores cluster at `0.75–0.98`, making `0.10..0.65` barely change detections).
4. **Optional Model Upgrade:** Bundle `l4_v17_overlap_mask` (once trained/verified on masked crops) alongside the Swift overlap-masking implementation.
