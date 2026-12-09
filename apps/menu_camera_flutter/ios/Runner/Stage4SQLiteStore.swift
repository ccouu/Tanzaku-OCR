// Stage 4 Read-Only SQLite Translation Store (`culinary_menu.db`) using Apple's built-in libsqlite3.
// Zero third-party dependencies; opens strictly SQLITE_OPEN_READONLY.

import Foundation
import SQLite3

final class Stage4SQLiteStore {
    private var db: OpaquePointer?
    private let lock = NSLock()

    func open(path: String) throws {
        lock.lock()
        defer { lock.unlock() }
        if db != nil { return }
        var handle: OpaquePointer?
        let rc = sqlite3_open_v2(path, &handle, SQLITE_OPEN_READONLY, nil)
        guard rc == SQLITE_OK, let opened = handle else {
            let msg = handle.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "sqlite3_open_v2 failed (\(rc))"
            if let h = handle { sqlite3_close(h) }
            throw NSError(domain: "Stage4SQLiteStore", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: msg])
        }
        db = opened
    }

    deinit {
        if let handle = db {
            sqlite3_close(handle)
        }
    }

    func lookupTerms(_ terms: [String]) -> [String: [String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        guard let db = db, !terms.isEmpty else { return [:] }

        var out: [String: [String: Any]] = [:]
        let sql = """
            SELECT m.id, m.canonical_jp, m.reading_hiragana,
                   COALESCE(NULLIF(o.curated_name_en, ''), m.name_en) AS effective_en
            FROM menu_dictionary m
            LEFT JOIN curated_menu_overrides o ON o.menu_id = m.id
            WHERE m.canonical_jp = ?1
            LIMIT 1
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let s = stmt else {
            return [:]
        }
        defer { sqlite3_finalize(s) }

        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        for term in terms {
            sqlite3_reset(s)
            sqlite3_clear_bindings(s)
            sqlite3_bind_text(s, 1, (term as NSString).utf8String, -1, transient)
            if sqlite3_step(s) == SQLITE_ROW {
                let dbId = Int(sqlite3_column_int64(s, 0))
                let jp = sqlite3_column_text(s, 1).map { String(cString: $0) } ?? term
                let reading = sqlite3_column_text(s, 2).map { String(cString: $0) } ?? ""
                let en = sqlite3_column_text(s, 3).map { String(cString: $0) } ?? ""
                out[term] = [
                    "db_id": dbId,
                    "canonical_jp": jp,
                    "reading_hiragana": reading,
                    "name_en": en,
                ]
            }
        }
        return out
    }

    func lookupPhrasePlan(_ canonicalPhrase: String) -> [String: Any]? {
        lock.lock()
        defer { lock.unlock() }
        guard let db = db, !canonicalPhrase.isEmpty else { return nil }

        let sql = """
            SELECT canonical_phrase, phrase_en, provenance_source
            FROM curated_phrase_components
            WHERE canonical_phrase = ?1
            LIMIT 1
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let s = stmt else {
            return nil
        }
        defer { sqlite3_finalize(s) }

        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        sqlite3_bind_text(s, 1, (canonicalPhrase as NSString).utf8String, -1, transient)
        if sqlite3_step(s) == SQLITE_ROW {
            let phrase = sqlite3_column_text(s, 0).map { String(cString: $0) } ?? canonicalPhrase
            let en = sqlite3_column_text(s, 1).map { String(cString: $0) } ?? ""
            let prov = sqlite3_column_text(s, 2).map { String(cString: $0) } ?? ""
            return [
                "canonical_phrase": phrase,
                "phrase_en": en,
                "provenance_source": prov,
            ]
        }
        return nil
    }

    func lookupTermsV6(_ terms: [String], lang: String) -> [String: [String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        guard let db = db, !terms.isEmpty else { return [:] }

        let targetLang = lang.isEmpty ? "en" : lang
        var out: [String: [String: Any]] = [:]

        let directSql = """
            SELECT t.term_id, t.canonical_jp, COALESCE(t.reading_hiragana, ''),
                   COALESCE(NULLIF(tr_lang.name, ''), tr_en.name, ''),
                   COALESCE(NULLIF(tr_lang.description, ''), tr_en.description, ''),
                   COALESCE(t.semantic_role, 'dish'),
                   COALESCE(t.is_proper_noun, 0),
                   COALESCE(t.is_exact_dish, 0),
                   COALESCE(t.is_notable_specialty, 0),
                   COALESCE(t.region, ''),
                   COALESCE(t.season, ''),
                   COALESCE(t.ingredient_cues_json, '[]')
            FROM terms t
            LEFT JOIN term_translations tr_lang
              ON tr_lang.term_id = t.term_id AND tr_lang.lang = ?2
            LEFT JOIN term_translations tr_en
              ON tr_en.term_id = t.term_id AND tr_en.lang = 'en'
            WHERE t.canonical_jp = ?1
            LIMIT 1
            """

        let aliasSql = """
            SELECT t.term_id, t.canonical_jp, COALESCE(t.reading_hiragana, ''),
                   COALESCE(NULLIF(tr_lang.name, ''), tr_en.name, ''),
                   COALESCE(NULLIF(tr_lang.description, ''), tr_en.description, ''),
                   COALESCE(t.semantic_role, 'dish'),
                   COALESCE(t.is_proper_noun, 0),
                   COALESCE(t.is_exact_dish, 0),
                   COALESCE(t.is_notable_specialty, 0),
                   COALESCE(t.region, ''),
                   COALESCE(t.season, ''),
                   COALESCE(t.ingredient_cues_json, '[]')
            FROM term_aliases a
            JOIN terms t ON t.term_id = a.term_id
            LEFT JOIN term_translations tr_lang
              ON tr_lang.term_id = t.term_id AND tr_lang.lang = ?2
            LEFT JOIN term_translations tr_en
              ON tr_en.term_id = t.term_id AND tr_en.lang = 'en'
            WHERE a.alias_jp = ?1
            LIMIT 1
            """

        var directStmt: OpaquePointer?
        var aliasStmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, directSql, -1, &directStmt, nil) == SQLITE_OK,
              let ds = directStmt else {
            // Fall back to legacy v5 schema if v6 tables do not exist
            return lookupTermsUnlocked(terms, db: db)
        }
        defer { sqlite3_finalize(ds) }
        _ = sqlite3_prepare_v2(db, aliasSql, -1, &aliasStmt, nil)
        defer { if let a = aliasStmt { sqlite3_finalize(a) } }

        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        func readRow(_ s: OpaquePointer, fallbackTerm: String) -> [String: Any] {
            let dbId = Int(sqlite3_column_int64(s, 0))
            let jp = sqlite3_column_text(s, 1).map { String(cString: $0) } ?? fallbackTerm
            let reading = sqlite3_column_text(s, 2).map { String(cString: $0) } ?? ""
            let name = sqlite3_column_text(s, 3).map { String(cString: $0) } ?? ""
            let desc = sqlite3_column_text(s, 4).map { String(cString: $0) } ?? ""
            let role = sqlite3_column_text(s, 5).map { String(cString: $0) } ?? "dish"
            let isProper = sqlite3_column_int(s, 6) != 0
            let isExactDish = sqlite3_column_int(s, 7) != 0
            let isSpecialty = sqlite3_column_int(s, 8) != 0
            let region = sqlite3_column_text(s, 9).map { String(cString: $0) } ?? ""
            let season = sqlite3_column_text(s, 10).map { String(cString: $0) } ?? ""
            let cuesJson = sqlite3_column_text(s, 11).map { String(cString: $0) } ?? "[]"
            return [
                "db_id": dbId,
                "canonical_jp": jp,
                "reading_hiragana": reading,
                "name_en": name,
                "description": desc,
                "semantic_role": role,
                "is_proper_noun": isProper,
                "is_exact_dish": isExactDish,
                "is_notable_specialty": isSpecialty,
                "region": region,
                "season": season,
                "ingredient_cues_json": cuesJson,
            ]
        }

        for term in terms {
            sqlite3_reset(ds)
            sqlite3_clear_bindings(ds)
            sqlite3_bind_text(ds, 1, (term as NSString).utf8String, -1, transient)
            sqlite3_bind_text(ds, 2, (targetLang as NSString).utf8String, -1, transient)
            if sqlite3_step(ds) == SQLITE_ROW {
                out[term] = readRow(ds, fallbackTerm: term)
                continue
            }
            if let asStmt = aliasStmt {
                sqlite3_reset(asStmt)
                sqlite3_clear_bindings(asStmt)
                sqlite3_bind_text(asStmt, 1, (term as NSString).utf8String, -1, transient)
                sqlite3_bind_text(asStmt, 2, (targetLang as NSString).utf8String, -1, transient)
                if sqlite3_step(asStmt) == SQLITE_ROW {
                    out[term] = readRow(asStmt, fallbackTerm: term)
                }
            }
        }
        return out
    }

    private func lookupTermsUnlocked(_ terms: [String], db: OpaquePointer) -> [String: [String: Any]] {
        var out: [String: [String: Any]] = [:]
        let sql = """
            SELECT m.id, m.canonical_jp, m.reading_hiragana,
                   COALESCE(NULLIF(o.curated_name_en, ''), m.name_en) AS effective_en
            FROM menu_dictionary m
            LEFT JOIN curated_menu_overrides o ON o.menu_id = m.id
            WHERE m.canonical_jp = ?1
            LIMIT 1
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let s = stmt else {
            return [:]
        }
        defer { sqlite3_finalize(s) }
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        for term in terms {
            sqlite3_reset(s)
            sqlite3_clear_bindings(s)
            sqlite3_bind_text(s, 1, (term as NSString).utf8String, -1, transient)
            if sqlite3_step(s) == SQLITE_ROW {
                out[term] = [
                    "db_id": Int(sqlite3_column_int64(s, 0)),
                    "canonical_jp": sqlite3_column_text(s, 1).map { String(cString: $0) } ?? term,
                    "reading_hiragana": sqlite3_column_text(s, 2).map { String(cString: $0) } ?? "",
                    "name_en": sqlite3_column_text(s, 3).map { String(cString: $0) } ?? "",
                ]
            }
        }
        return out
    }

    func lookupSakeBrands(_ names: [String], lang: String) -> [String: [String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        guard let db = db, !names.isEmpty else { return [:] }

        let targetLang = lang.isEmpty ? "en" : lang
        let sql = """
            SELECT b.brand_jp, COALESCE(b.brewery_jp, ''), COALESCE(b.area_jp, ''),
                   COALESCE(NULLIF(a_lang.label, ''), a_en.label, COALESCE(b.area_jp, '')),
                   b.overall_rank,
                   b.f1_floral, b.f2_mellow, b.f3_heavy, b.f4_mild, b.f5_dry, b.f6_light,
                   COALESCE(b.flavor_tags_jp_json, '[]')
            FROM sake_brands b
            LEFT JOIN sake_areas a_lang ON a_lang.area_jp = b.area_jp AND a_lang.lang = ?2
            LEFT JOIN sake_areas a_en ON a_en.area_jp = b.area_jp AND a_en.lang = 'en'
            WHERE b.brand_jp = ?1
            LIMIT 1
            """
        let tagSql = """
            SELECT COALESCE(NULLIF(t_lang.label, ''), t_en.label, ?1)
            FROM (SELECT 1)
            LEFT JOIN sake_flavor_tags t_lang ON t_lang.tag_jp = ?1 AND t_lang.lang = ?2
            LEFT JOIN sake_flavor_tags t_en ON t_en.tag_jp = ?1 AND t_en.lang = 'en'
            LIMIT 1
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let s = stmt else {
            return [:]
        }
        defer { sqlite3_finalize(s) }
        var tagStmt: OpaquePointer?
        _ = sqlite3_prepare_v2(db, tagSql, -1, &tagStmt, nil)
        defer { if let ts = tagStmt { sqlite3_finalize(ts) } }

        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        var out: [String: [String: Any]] = [:]

        for name in names {
            sqlite3_reset(s)
            sqlite3_clear_bindings(s)
            sqlite3_bind_text(s, 1, (name as NSString).utf8String, -1, transient)
            sqlite3_bind_text(s, 2, (targetLang as NSString).utf8String, -1, transient)
            if sqlite3_step(s) == SQLITE_ROW {
                let brandJp = sqlite3_column_text(s, 0).map { String(cString: $0) } ?? name
                let breweryJp = sqlite3_column_text(s, 1).map { String(cString: $0) } ?? ""
                let areaJp = sqlite3_column_text(s, 2).map { String(cString: $0) } ?? ""
                let areaLabel = sqlite3_column_text(s, 3).map { String(cString: $0) } ?? areaJp
                let rank: Any = sqlite3_column_type(s, 4) == SQLITE_NULL ? NSNull() : Int(sqlite3_column_int64(s, 4))
                let hasFlavor = sqlite3_column_type(s, 5) != SQLITE_NULL
                let tagsJson = sqlite3_column_text(s, 11).map { String(cString: $0) } ?? "[]"

                var translatedTags: [String] = []
                if let data = tagsJson.data(using: .utf8),
                   let rawTags = try? JSONSerialization.jsonObject(with: data) as? [String] {
                    for rawTag in rawTags.prefix(6) {
                        if let ts = tagStmt {
                            sqlite3_reset(ts)
                            sqlite3_clear_bindings(ts)
                            sqlite3_bind_text(ts, 1, (rawTag as NSString).utf8String, -1, transient)
                            sqlite3_bind_text(ts, 2, (targetLang as NSString).utf8String, -1, transient)
                            if sqlite3_step(ts) == SQLITE_ROW,
                               let lbl = sqlite3_column_text(ts, 0).map({ String(cString: $0) }),
                               !lbl.isEmpty {
                                translatedTags.append(lbl)
                                continue
                            }
                        }
                        translatedTags.append(rawTag)
                    }
                }

                var entry: [String: Any] = [
                    "brand_jp": brandJp,
                    "brewery_jp": breweryJp,
                    "area_jp": areaJp,
                    "area_label": areaLabel,
                    "flavor_tags": translatedTags,
                ]
                if !(rank is NSNull) {
                    entry["overall_rank"] = rank
                }
                if hasFlavor {
                    entry["f1_floral"] = sqlite3_column_double(s, 5)
                    entry["f2_mellow"] = sqlite3_column_double(s, 6)
                    entry["f3_heavy"] = sqlite3_column_double(s, 7)
                    entry["f4_mild"] = sqlite3_column_double(s, 8)
                    entry["f5_dry"] = sqlite3_column_double(s, 9)
                    entry["f6_light"] = sqlite3_column_double(s, 10)
                }
                out[name] = entry
            }
        }
        return out
    }

    func lookupFishProfiles(_ names: [String]) -> [String: [String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        guard let db = db, !names.isEmpty else { return [:] }

        let sql = """
            SELECT canonical_jp, COALESCE(name_en, ''), COALESCE(season, ''),
                   COALESCE(taste_texture, ''), COALESCE(origin_regions, ''),
                   COALESCE(best_served, ''), COALESCE(enrichment_status, 'placeholder')
            FROM fish_profiles
            WHERE canonical_jp = ?1
            LIMIT 1
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let s = stmt else {
            return [:]
        }
        defer { sqlite3_finalize(s) }

        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        var out: [String: [String: Any]] = [:]
        for name in names {
            sqlite3_reset(s)
            sqlite3_clear_bindings(s)
            sqlite3_bind_text(s, 1, (name as NSString).utf8String, -1, transient)
            if sqlite3_step(s) == SQLITE_ROW {
                out[name] = [
                    "canonical_jp": sqlite3_column_text(s, 0).map { String(cString: $0) } ?? name,
                    "name_en": sqlite3_column_text(s, 1).map { String(cString: $0) } ?? "",
                    "season": sqlite3_column_text(s, 2).map { String(cString: $0) } ?? "",
                    "taste_texture": sqlite3_column_text(s, 3).map { String(cString: $0) } ?? "",
                    "origin_regions": sqlite3_column_text(s, 4).map { String(cString: $0) } ?? "",
                    "best_served": sqlite3_column_text(s, 5).map { String(cString: $0) } ?? "",
                    "enrichment_status": sqlite3_column_text(s, 6).map { String(cString: $0) } ?? "placeholder",
                ]
            }
        }
        return out
    }

    func loadAmbiguousSenses() -> [String: [String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        guard let db = db else { return [:] }

        let sql = "SELECT term_jp, COALESCE(default_en, ''), COALESCE(senses_json, '[]') FROM ambiguous_senses"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let s = stmt else {
            return [:]
        }
        defer { sqlite3_finalize(s) }

        var out: [String: [String: Any]] = [:]
        while sqlite3_step(s) == SQLITE_ROW {
            guard let termPtr = sqlite3_column_text(s, 0) else { continue }
            let termJp = String(cString: termPtr)
            let defaultEn = sqlite3_column_text(s, 1).map { String(cString: $0) } ?? ""
            let sensesJson = sqlite3_column_text(s, 2).map { String(cString: $0) } ?? "[]"
            out[termJp] = [
                "default_en": defaultEn,
                "senses_json": sensesJson,
            ]
        }
        return out
    }
}
