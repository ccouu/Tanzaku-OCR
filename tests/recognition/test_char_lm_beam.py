import json
import math
from pathlib import Path
import torch

from src.recognition.char_lm_beam import CharNGramLM, clean_hotpepper_title, ctc_char_lm_beam_decode


def test_clean_hotpepper_title():
    assert clean_hotpepper_title("【おすすめ】地鶏炭火焼♪", "food") == "地鶏炭火焼"
    assert clean_hotpepper_title("宴会コース 5,000円（税込）", "course") == "宴会コース"
    assert clean_hotpepper_title("ボトルキープが可能", "food") is None


def test_digit_neutral_and_gz_roundtrip(tmp_path: Path):
    char_to_id = {"ニ": 1, "二": 2, "ラ": 3, "人": 4, "前": 5, "0": 6, "8": 7, "1": 8}
    lm_dn = CharNGramLM._from_weighted_strings([("ニラ", 20), ("二人前", 20), ("100", 50)], char_to_id, digit_neutral=True)
    assert math.isclose(
        lm_dn.step_logp("<BOS>", "1", "0", "0"),
        lm_dn.step_logp("<BOS>", "1", "0", "8"),
        rel_tol=1e-9,
    )
    assert lm_dn.step_logp("<BOS>", "<BOS>", "ニ", "0") < math.log(0.1)

    gz_dn = tmp_path / "lm_dn.json.gz"
    lm_dn.save_gz(gz_dn)
    loaded_dn = CharNGramLM.load_gz(gz_dn)
    assert loaded_dn.digit_neutral is True
    assert math.isclose(loaded_dn.step_logp("<BOS>", "<BOS>", "ニ", "ラ"), lm_dn.step_logp("<BOS>", "<BOS>", "ニ", "ラ"))

    # Verify digit_neutral=False is preserved across save_gz/load_gz
    lm_raw = CharNGramLM._from_weighted_strings([("100", 50)], char_to_id, digit_neutral=False)
    gz_raw = tmp_path / "lm_raw.json.gz"
    lm_raw.save_gz(gz_raw)
    loaded_raw = CharNGramLM.load_gz(gz_raw)
    assert loaded_raw.digit_neutral is False
    assert loaded_raw.step_logp("<BOS>", "1", "0", "0") > loaded_raw.step_logp("<BOS>", "1", "0", "8")


def test_oov_breaks_context_without_false_adjacency():
    char_to_id = {"鯖": 1, "味": 2, "噌": 3}
    lm = CharNGramLM._from_weighted_strings([("鯖、味噌", 10)], char_to_id)
    # '、' is OOV: must NOT glue '鯖' -> '味' or treat '味' as <BOS>
    assert "味" not in lm.bi.get("鯖", {})
    assert "味" not in lm.bi.get("<BOS>", {})
    # Valid contiguous bigram '味' -> '噌' IS preserved
    assert lm.bi["味"]["噌"] == 10


def test_beam_decode_resolves_ni_vs_two():
    char_to_id = {"ニ": 1, "二": 2, "ラ": 3}
    id_to_char = {v: k for k, v in char_to_id.items()}
    lm = CharNGramLM._from_weighted_strings([("ニラ", 50)], char_to_id)

    logits = torch.tensor(
        [
            [-5.0, 2.95, 3.00, -5.0],
            [-5.0, -5.0, -5.0, 6.0],
        ],
        dtype=torch.float32,
    )
    logp = torch.log_softmax(logits, dim=-1)
    assert ctc_char_lm_beam_decode(logp, id_to_char, lm, alpha_lm=0.0) == "二ラ"
    assert ctc_char_lm_beam_decode(logp, id_to_char, lm, alpha_lm=0.30, beam_width=4, topk_t=3) == "ニラ"


def test_ctc_collapse_and_repeated_chars():
    char_to_id = {"A": 1, "B": 2}
    id_to_char = {1: "A", 2: "B"}
    lm = CharNGramLM._from_weighted_strings([("AAB", 20)], char_to_id)

    # Sequence: A, A, <blank>, A, B -> CTC collapse must yield "AAB" (not "AAAB" or "AB")
    logits = torch.tensor(
        [
            [-5.0, 6.0, -5.0],  # A
            [-5.0, 6.0, -5.0],  # A (collapsed with previous A)
            [6.0, -5.0, -5.0],  # blank (separates next A)
            [-5.0, 6.0, -5.0],  # A (emits second A)
            [-5.0, -5.0, 6.0],  # B
        ],
        dtype=torch.float32,
    )
    logp = torch.log_softmax(logits, dim=-1)
    assert ctc_char_lm_beam_decode(logp, id_to_char, lm, alpha_lm=0.0) == "AAB"
    assert ctc_char_lm_beam_decode(logp, id_to_char, lm, alpha_lm=0.30, beam_width=5, topk_t=2) == "AAB"


def test_digit_neutral_preserves_price_under_strong_lm_bias():
    char_to_id = {"1": 1, "2": 2, "0": 3, "8": 4, "円": 5}
    id_to_char = {v: k for k, v in char_to_id.items()}
    # Heavy corpus bias toward "120円"
    lm_dn = CharNGramLM._from_weighted_strings([("120円", 500)], char_to_id, digit_neutral=True)
    lm_biased = CharNGramLM._from_weighted_strings([("120円", 500)], char_to_id, digit_neutral=False)

    # Visual logits favor "128円", with '8' only slightly ahead of '0'
    logits = torch.tensor(
        [
            [-5.0, 6.0, -5.0, -5.0, -5.0, -5.0],  # 1
            [-5.0, -5.0, 6.0, -5.0, -5.0, -5.0],  # 2
            [-5.0, -5.0, -5.0, 2.70, 3.00, -5.0],  # 8 slightly ahead of 0
            [-5.0, -5.0, -5.0, -5.0, -5.0, 6.0],  # 円
        ],
        dtype=torch.float32,
    )
    logp = torch.log_softmax(logits, dim=-1)
    assert ctc_char_lm_beam_decode(logp, id_to_char, lm_dn, alpha_lm=0.30, beam_width=5, topk_t=5) == "128円"
    assert ctc_char_lm_beam_decode(logp, id_to_char, lm_biased, alpha_lm=0.30, beam_width=5, topk_t=5) == "120円"


def test_build_from_cleaned_files(tmp_path: Path):
    lex_path = tmp_path / "menu_lexicon.json"
    lex_path.write_text(
        json.dumps(
            {
                "terms_521": ["ラーメン"],
                "approved_terms": ["餃子"],
                "context_phrases": ["1人前"],
                "db_terms": [
                    {"term": "特製味噌ラーメン", "category": "curated_grammar"},
                    {"term": "100歩譲って", "category": "jmdict_food"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    (cleaned_dir / "jmdict_food_cleaned.json").write_text(
        json.dumps({"kept": ["冷やし中華"], "dropped": ["100歩譲って"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (cleaned_dir / "hotpepper_310_cleaned.json").write_text(
        json.dumps({"kept_per_restaurant": ["レモンサワー"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    char_to_id = {c: i + 1 for i, c in enumerate("ラーメン餃子1人前特製味噌冷やし中華レモンサワ")}
    lm = CharNGramLM.build_from_cleaned_files(lex_path, cleaned_dir, char_to_id)
    assert "レ" in lm.uni
    assert "歩" not in lm.uni


def test_adaptive_confidence_charlm_beam_routing():
    from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config

    chars = list("焼餃子塩拉麺")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i + 1: c for i, c in enumerate(chars)}
    lm = ImmutableCharNGramLM.from_weighted_strings([("焼餃子", 50), ("塩拉麺", 50)], c2i, digit_neutral=True)
    cfg = DecodeConfig(
        mode="beam4g_dn",
        alpha_lm=0.30,
        beam_width=5,
        topk_t=6,
        digit_neutral=True,
        routing="r1_short_greedy",
        adaptive_confidence=True,
    )

    # Tier 0: very high confidence -> greedy skip, 0 beam frames expanded
    hi = torch.full((6, len(chars) + 1), -12.0)
    hi[0, 0] = 0.0
    hi[1, c2i["焼"]] = 0.0
    hi[2, c2i["餃"]] = 0.0
    hi[3, c2i["子"]] = 0.0
    hi[4, 0] = 0.0
    hi[5, 0] = 0.0
    hi_lp = torch.log_softmax(hi, dim=-1)
    st0: dict[str, int] = {}
    r0 = decode_with_config(hi_lp, i2c, cfg, lm=lm, stats=st0)
    assert r0["route_used"] == "adaptive_tier0_greedy_skip"
    assert r0["confidence_tier"] == 0
    assert r0["text"] == "焼餃子"
    assert st0.get("frames_expanded", 0) == 0

    # Tier 2: ambiguous character -> deep CharLM beam resolves to LM-supported "焼餃子"
    lo = torch.full((5, len(chars) + 1), -10.0)
    lo[0, 0] = 0.0
    lo[1, c2i["焼"]] = 0.0
    lo[2, c2i["塩"]] = 0.0
    lo[2, c2i["餃"]] = -0.25  # close competitor; CharLM should prefer 焼餃子
    lo[3, c2i["子"]] = 0.0
    lo[4, 0] = 0.0
    lo_lp = torch.log_softmax(lo, dim=-1)
    st2: dict[str, int] = {}
    r2 = decode_with_config(lo_lp, i2c, cfg, lm=lm, stats=st2)
    assert r2["route_used"] == "adaptive_tier2_deep_charlm_beam"
    assert r2["confidence_tier"] == 2
    assert r2["text"] == "焼餃子"
    assert st2.get("frames_skipped", 0) >= 1


def test_confidence_masked_fuzzy_trie_locks_confident_chars():
    from src.recognition.lexicon_lookup import EditPolicyConfig, LexiconEntry, LexiconIndex, search_span_exact_and_fuzzy

    entries = [
        LexiconEntry(0, "焼餃子", "焼餃子", "curated_core", ("t",), "dish", "High", "High", 1, ()),
        LexiconEntry(1, "煮餃子", "煮餃子", "curated_core", ("t",), "dish", "High", "High", 2, ()),
        LexiconEntry(2, "煮豚塩拉麺", "煮豚塩拉麺", "curated_core", ("t",), "dish", "High", "High", 3, ()),
    ]
    idx = LexiconIndex(entries, metadata={})
    policy = EditPolicyConfig(len1_max_edits=0, len2_max_edits=1, len3_5_max_edits=2, len6plus_max_edits=2)
    # Query "焼塩子": char 0 ('焼') & char 2 ('子') are 0.99 confident; char 1 ('塩') is 0.45 uncertain
    hits_masked, visits_masked, _ = search_span_exact_and_fuzzy(
        idx, "焼塩子", max_edits=2, policy=policy, char_probs=[0.99, 0.45, 0.99], lock_prob_threshold=0.95
    )
    hits_unmasked, visits_unmasked, _ = search_span_exact_and_fuzzy(
        idx, "焼塩子", max_edits=2, policy=policy
    )
    masked_terms = [h[0].canonical_term for h in hits_masked]
    assert "焼餃子" in masked_terms
    assert "煮餃子" not in masked_terms  # locked '焼' prevents mutating 焼 -> 煮
    assert visits_masked < visits_unmasked
