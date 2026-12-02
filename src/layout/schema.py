"""Data contracts and 3-layer storage helpers for menu layout grouping & confirmed labels.

Layer 1: Immutable OCR crop records (referenced strictly by `crop_id`, never mutated).
Layer 2: Candidate-only per-page layout suggestions (`layout_suggestions_v1.jsonl`).
Layer 3: User-confirmed layout & labels (`menu_layout_confirmed.json` + append-only audit JSONL).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

LAYOUT_SCHEMA_VERSION = "menu_layout_v1"

MENU_CATEGORIES: tuple[str, ...] = (
    "sashimi_seafood",
    "yakitori_grill",
    "fried_tempura",
    "noodles",
    "rice_donburi",
    "soup_nabe",
    "appetizer_salad",
    "alcohol_sake_shochu",
    "alcohol_beer_cocktail",
    "soft_drink_cafe",
    "dessert",
    "course_set_modifier",
    "other",
)

# Curated high-precision Japanese menu section headings -> canonical category
SECTION_HEADING_KEYWORDS: dict[str, str] = {
    "刺身": "sashimi_seafood",
    "お造り": "sashimi_seafood",
    "造り": "sashimi_seafood",
    "鮮魚": "sashimi_seafood",
    "海鮮": "sashimi_seafood",
    "寿司": "sashimi_seafood",
    "鮨": "sashimi_seafood",
    "握り": "sashimi_seafood",
    "焼き物": "yakitori_grill",
    "焼物": "yakitori_grill",
    "串焼き": "yakitori_grill",
    "串焼": "yakitori_grill",
    "焼き鳥": "yakitori_grill",
    "焼鳥": "yakitori_grill",
    "炭火焼": "yakitori_grill",
    "焼肉": "yakitori_grill",
    "鉄板": "yakitori_grill",
    "揚げ物": "fried_tempura",
    "揚物": "fried_tempura",
    "天ぷら": "fried_tempura",
    "天婦羅": "fried_tempura",
    "フライ": "fried_tempura",
    "唐揚げ": "fried_tempura",
    "麺": "noodles",
    "麺類": "noodles",
    "ラーメン": "noodles",
    "らーめん": "noodles",
    "うどん": "noodles",
    "そば": "noodles",
    "蕎麦": "noodles",
    "パスタ": "noodles",
    "ご飯": "rice_donburi",
    "ご飯物": "rice_donburi",
    "御飯": "rice_donburi",
    "丼": "rice_donburi",
    "丼物": "rice_donburi",
    "お食事": "rice_donburi",
    "食事": "rice_donburi",
    "鍋": "soup_nabe",
    "鍋物": "soup_nabe",
    "おでん": "soup_nabe",
    "煮物": "soup_nabe",
    "汁物": "soup_nabe",
    "スープ": "soup_nabe",
    "前菜": "appetizer_salad",
    "先付": "appetizer_salad",
    "一品": "appetizer_salad",
    "一品料理": "appetizer_salad",
    "おつまみ": "appetizer_salad",
    "つまみ": "appetizer_salad",
    "肴": "appetizer_salad",
    "酒の肴": "appetizer_salad",
    "サラダ": "appetizer_salad",
    "冷菜": "appetizer_salad",
    "日本酒": "alcohol_sake_shochu",
    "地酒": "alcohol_sake_shochu",
    "清酒": "alcohol_sake_shochu",
    "焼酎": "alcohol_sake_shochu",
    "梅酒": "alcohol_sake_shochu",
    "果実酒": "alcohol_sake_shochu",
    "ビール": "alcohol_beer_cocktail",
    "生ビール": "alcohol_beer_cocktail",
    "サワー": "alcohol_beer_cocktail",
    "チューハイ": "alcohol_beer_cocktail",
    "ハイボール": "alcohol_beer_cocktail",
    "カクテル": "alcohol_beer_cocktail",
    "ワイン": "alcohol_beer_cocktail",
    "お酒": "alcohol_beer_cocktail",
    "ドリンク": "alcohol_beer_cocktail",
    "お飲み物": "alcohol_beer_cocktail",
    "飲み物": "alcohol_beer_cocktail",
    "ソフトドリンク": "soft_drink_cafe",
    "ノンアルコール": "soft_drink_cafe",
    "お茶": "soft_drink_cafe",
    "コーヒー": "soft_drink_cafe",
    "カフェ": "soft_drink_cafe",
    "紅茶": "soft_drink_cafe",
    "デザート": "dessert",
    "甘味": "dessert",
    "スイーツ": "dessert",
    "アイス": "dessert",
    "コース": "course_set_modifier",
    "定食": "course_set_modifier",
    "セット": "course_set_modifier",
    "ランチ": "course_set_modifier",
    "トッピング": "course_set_modifier",
    "追加": "course_set_modifier",
}

CONFIRMATION_SOURCES: tuple[str, ...] = (
    "visual_typed",
    "accepted_greedy",
    "accepted_charlm",
    "accepted_context_suggestion",
    "accepted_fuzzy_suggestion",
)


@dataclass(frozen=True)
class RegionInput:
    """Immutable OCR crop geometry & text supplied to layout grouping."""

    crop_id: str
    polygon: list[list[float]]  # 4 corners [[x, y], ...]
    orientation_flag: int = 0   # 0 = horizontal, 1 = vertical
    text: str = ""
    confidence: float = 1.0
    logits_ref: str | None = None


@dataclass
class RegionRole:
    role: str  # heading | dish_name | description | price | tier_token | other
    conf: float
    source: str


@dataclass
class ItemGroup:
    item_id: str
    section_id: str | None
    name_ids: list[str]
    desc_ids: list[str] = field(default_factory=list)
    price_ids: list[str] = field(default_factory=list)
    tier_map: dict[str, str] = field(default_factory=dict)
    edge_margin: float = 0.0
    needs_review: bool = False
    source: str = "geometry_bipartite_v1"


@dataclass
class SectionGroup:
    section_id: str
    heading_ids: list[str]
    category: str
    item_ids: list[str] = field(default_factory=list)
    category_candidates: list[dict[str, Any]] = field(default_factory=list)
    uniform_price_ids: list[str] = field(default_factory=list)
    source: str = "geometry_section_v1"


@dataclass
class LayoutSuggestionPage:
    """Layer 2: candidate-only per-page layout & grouping suggestions."""

    page_id: str
    split: str
    crop_policy_version: str
    provenance: dict[str, Any]
    region_roles: dict[str, RegionRole]
    sections: list[SectionGroup]
    item_groups: list[ItemGroup]
    schema_version: str = LAYOUT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "page_id": self.page_id,
            "split": self.split,
            "crop_policy_version": self.crop_policy_version,
            "provenance": dict(self.provenance),
            "region_roles": {k: asdict(v) for k, v in self.region_roles.items()},
            "sections": [asdict(s) for s in self.sections],
            "item_groups": [asdict(g) for g in self.item_groups],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class ConfirmedLayoutStore:
    """Layer 3: user-confirmed layout & text labels with append-only audit log.

    Strictly separate from candidate suggestions so unverified suggestions never
    contaminate ground-truth training sets.
    """

    def __init__(self, confirmed_json: Path, audit_jsonl: Path) -> None:
        self.confirmed_json = Path(confirmed_json)
        self.audit_jsonl = Path(audit_jsonl)

    def load_all(self) -> dict[str, Any]:
        if not self.confirmed_json.is_file():
            return {"schema_version": LAYOUT_SCHEMA_VERSION, "pages": {}}
        return json.loads(self.confirmed_json.read_text(encoding="utf-8"))

    def save_page_confirmation(
        self,
        *,
        page_id: str,
        split: str,
        confirmed_items: list[dict[str, Any]],
        confirmed_sections: list[dict[str, Any]],
        confirmed_texts: dict[str, dict[str, str]],
        reviewer: str = "user",
        suggestion_ref: str | None = None,
    ) -> dict[str, Any]:
        for cid, entry in confirmed_texts.items():
            src = str(entry.get("confirmation_source", ""))
            if src not in CONFIRMATION_SOURCES:
                raise ValueError(
                    f"Invalid confirmation_source={src!r} for {cid}; expected one of {CONFIRMATION_SOURCES}"
                )

        ts = datetime.now(timezone.utc).isoformat()
        record = {
            "page_id": page_id,
            "split": split,
            "reviewer": reviewer,
            "updated_utc": ts,
            "suggestion_ref": suggestion_ref,
            "confirmed_items": confirmed_items,
            "confirmed_sections": confirmed_sections,
            "confirmed_texts": confirmed_texts,
        }

        state = self.load_all()
        state.setdefault("pages", {})[page_id] = record
        self.confirmed_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.confirmed_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.confirmed_json)

        self.audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "confirm_page", **record}, ensure_ascii=False) + "\n")
        return record
