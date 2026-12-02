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
.venv-recognition\Scripts\python.exe -m src.data.ppocrv6_vlm_labeler --out-root <pp-crop-root> --domain menu --workers 6 --repair-rounds 1 --target-language en
~~~

Menu mode enables text-only enrichment by default. Magazine mode remains transcription-only unless --enrich-terms is supplied. --no-enrich-terms explicitly runs transcription only; complete required dictionary preparation separately before claiming end-to-end completion.

Audits: vlm_dedup_audit.json; vlm_work request prompt/response/validation files; vlm_responses_normalized.jsonl; labeled_crops.jsonl; ctc_labels.txt; term_candidates.jsonl; vlm_efficiency_summary.json. Screening writes page_screening/dedup_audit.json and per-source vlm_raw records with resolution history. Request cache entries retain SDK usage metadata when available. Measure accepted labels and retries before claiming numeric savings.

These changes do not enable dictionary-lookup shortcuts, Batch API billing discounts or lower-quality pseudo-label acceptance.
