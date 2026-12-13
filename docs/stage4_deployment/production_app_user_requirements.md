# Tanzaku OCR — Production Mobile App User Requirements

> **Interactive Visual Reference:** `outputs/deployment/ios_app_prototype/tanzaku_ocr_app_prototype.html`

---

## 1. Camera, Capture & Gallery Import

1. **Live Shutter (Default ON) & Auto-Detection Trigger Conditions:**
   - Live viewfinder shutter is **ON** by default and can be toggled on/off from the top HUD (`LIVE` / `PAUSED`) or in Settings.
   - **Hold-Steady Dwell (`~0.5 s`):** Automatic detection triggers only after the camera is held steady within the stillness tolerance (default `6%` frame drift, adjustable in Settings) for **`500 ms`**, showing a subtle hold-steady progress hint (`"Hold steady... XX%"`).
   - **Sharpness / Blur Gate:** Skips blurry or out-of-focus frames and waits for a sharp frame before starting detection.
   - **Motion Pause & New-Target Reset:** If the phone moves while translating, queued recognition pauses and resumes if the user settles back on the same menu; if the user moves to a new menu/section (tracking lost or drift exceeded), stale results clear and a fresh `500 ms` hold-steady dwell is required before re-detecting.
   - **No Redundant Re-Detection:** Once a menu is completely detected and translated and the camera remains steady on the same target, Live Shutter does not re-run detection unnecessarily.
   - **Auto-Freeze on Tap or Zoom:** As soon as the user taps any bounding box or pinch-zooms the menu, Live Shutter automatically freezes on the current frame so boxes never shift under the user's finger; closing the panel / resetting zoom or tapping `LIVE` resumes Live Shutter.
   - **Manual Shutter Override:** Tapping the Shutter button triggers immediate capture & detection at any time without waiting for the `500 ms` dwell.
2. **Gallery Import:**
   - Users can import any menu photo from their device photo library via the Gallery button in the bottom camera bar.
3. **Pinch-to-Zoom & Pan:**
   - Users can pinch to zoom in/out and pan across the menu image smoothly while keeping all bounding boxes and overlays aligned (zero drift when panels slide in or out).

---

## 2. Scanning Feedback & Bounding Boxes

1. **Show All Detected Menu Boxes:**
   - Display as many valid menu item bounding boxes as possible across the menu.
   - Default (unselected) bounding boxes must have high contrast (crisp white outline with dark outer shadow) so they remain clearly visible on both light paper and dark backgrounds without clashing with highlight colors.
2. **Cyan Scan & First-Detection Shine Animation:**
   - **While processing:** A glowing cyan line scans across the screen from top to bottom.
   - **First menu detection only:** Once processing finishes, a staggered top-to-bottom cyan shine effect ripples across all bounding boxes to signal that detection is complete and every box is clickable.
   - **Subsequent shutter / live-shutter re-detections:** Show **only** the cyan scanning line (no box shine effect).

---

## 3. On-Menu Translation Overlay & Language Selection

1. **Multi-Language Support:**
   - Support English (`en`), Simplified Chinese (`zh-Hans`), Traditional Chinese (`zh-Hant`), Korean (`ko`), and German (`de`), using natural reordered dish translations from the offline dictionary.
2. **On-Menu Translation Overlay:**
   - **Default ON** when target language is **Chinese (`zh-Hans`, `zh-Hant`) or Korean (`ko`)**.
   - **Default OFF** when target language is **English (`en`) or German (`de`)**.
   - Users can toggle **Overlay ON / OFF** directly from the main screen top bar next to the Language button.

---

## 4. 40% Slide-Up Translation Panel & Color Linking

1. **Slide-In Panel Behavior:**
   - Clicking any bounding box on the menu slides up a **40%-height** translation panel at the bottom showing **all** menu items.
   - Clicking any other bounding box on the menu automatically scrolls and jumps the panel directly to that item.
2. **Dynamic 5-Color Viewport Linking (+ Colorblind Accessibility Mode):**
   - Track which translation items the user is currently viewing in the 40% panel (typically 3–5 items depending on screen height).
   - Assign up to **5 distinct, high-contrast highlight colors** across the visible items and dynamically update the **matching bounding boxes on the menu** to those exact colors so users can immediately see which translation corresponds to which box.
   - **Colorblind Accessibility Setting (Default OFF):** When enabled, switches to a colorblind-safe 5-color palette, adds **matching numbered badges (`1`–`5`)** on both each linked bounding box corner and its corresponding card in the panel, and applies distinct border dash patterns — providing unambiguous 1:1 matching without cluttering the menu with crossing lines.
   - **Snap-to-Top Alignment (No Half-Clipped Card #1):** Scrolling snaps so the top card aligns cleanly from its top edge, tapping any bounding box scrolls that card to the very top of the panel, and badge **`1`** only starts on cards that are clearly readable (`≥ 55%` visible) — never on a `20–30%` peeking edge.
3. **Compact Card Layout (Show ≥ 3 Items Simultaneously):**
   - Tight padding and compact spacing so at least 3 items fit on screen at once.
   - **Romaji pronunciation** shown above the Japanese text so users know how to pronounce the dish.
   - **Japanese detected** + separator + **Translation** on a single line whenever it fits cleanly.
   - Small **ingredient / allergen icons** (e.g., seafood, beef, pork, chicken, shellfish, alcohol, spicy, egg, dairy, wheat, raw).
   - **Conditional `ⓘ` Info Button:** Shown **only** when the item has a description (hidden if no description exists). Tapping `ⓘ` expands the card in-place to show the full description.
4. **Low-Confidence Alert:**
   - Low-confidence OCR items display a compact alert prompting the user to double-check whether the detected Japanese text is correct.
5. **Offline Dictionary Fallback (`> 40%` Missing):**
   - If more than `40%` of a phrase is missing from the offline dictionary, display a button: **"Not found in dict · Use Apple Translation"** so the user can trigger on-device Apple Translation.

---

## 5. Experimental Features

### 5.1 Character Masking & Dictionary Re-Search (`Mask / Fix`)
- **Visibility:**
  - By default, the **`Mask / Fix`** button appears on **low-confidence items** and **`Not in dict` items**.
  - A Settings toggle (**`Always Show Mask / Fix Button`**, default **OFF**) lets users also show it on high-confidence dictionary matches.
- **Interaction:**
  - Tapping **`Mask / Fix`** opens tappable character tiles for the item (no keyboard required).
  - Users can tap a misread character to **mask it as a wildcard (`？`)**, tap again to **delete it**, or tap again to restore it.
  - Live dictionary suggestions update immediately; tapping a suggestion applies it to the item.
  - Tapping **`Done`** updates the item's displayed Japanese text and re-runs translation on the surviving unmasked text (clearing any stale pre-mask translation).

### 5.2 Individual Price Boxes, Currency Conversion & Order Tracker
1. **Individual Price Boxes:**
   - All prices (Arabic 3+ digits, `¥`/`￥`/`円`/`YEN`, Kanji numerals, and prices containing `,` / `、` / `.` separators) are split into their own clickable price boxes separate from dish boxes (digits-only boxes are not shown in the dish translation panel).
2. **Preferred Currency Overwrite (Offline Cached + Auto-Refresh):**
   - A currency selector in the top HUD lets users choose their preferred currency (`JPY`, `USD`, `HKD`, `TWD`, `CNY`, `KRW`, `EUR`, `GBP`).
   - Exchange rates auto-refresh when online and cache locally for offline use, showing a **tiny last-updated timestamp** inside the currency selector.
   - Selected foreign currency automatically overwrites price boxes on the menu **only when price digit confidence is `> 90%`**.
3. **Order & Spending Tracker + "Show Waiter" Mode:**
   - A dedicated **Order** sheet tracks total spending in both JPY and preferred currency (with optional `+10% Tax` toggle).
   - Users can manually add items, adjust quantities, edit prices, or delete items.
   - **Experimental "Show Waiter" Mode (`🙋 Show Waiter`):**
     - Whenever a user adds an order item from the menu (tap/pairing), cache a **`+10%`-padded crop** of that dish from the menu photo (preventing chopped strokes).
     - Tapping **`🙋 Show Waiter`** opens a clean, high-contrast full-screen ordering view with a polite Japanese greeting (*「すみません、こちらをお願いします。」*) and a gentle note for staff (*「※文字がメニューと異なる場合は、下の写真をご確認ください。」*), displaying **large clean Japanese text + quantities** with the **`+10%`-padded menu crop photo** directly underneath each item.
4. **Adding Items to Order (From Translation Panel Only):**
   - Tapping a price tag directly on the menu does **not** initiate ordering (prevents accidental popups); price boxes are only tapped when actively pairing a price from the **`+ Order`** sheet.
   - Tapping **`+ Order`** on any dish in the 40% translation panel opens the Dish Order sheet showing:
     - **Finalized Japanese text** (e.g. `おまかせ 5種握り`, updated live if merged) with its **combined translation directly underneath** so the user can immediately verify the dish makes sense.
     - **`🎯 Tap Price Tag`** (tap a gold price box on the menu; does **not** add directly — shows the detected price text above the editable `¥` input box and pre-fills the JPY amount so the user can double-check/edit before clicking **`Add`**).
     - **`＋ Merge Another Box`** (tap an adjacent box on the menu to merge both Japanese texts, combined translation, and unioned `+10%`-padded Waiter crop).
     - **Manual `¥` JPY input + `Add` button**.
   - **Auto Price–Dish Pair (Settings Toggle, Default OFF):** When enabled, opening **`+ Order`** on a dish automatically pre-fills its aligned high-confidence (`> 90%`) price into the editable manual input box for 1-tap confirmation.
   - **Automatic Pre-Merge (`semantic_role` + Price Anchor):** Pure modifier lines (`おまかせ`, `特選`, `天然`, `本日の`, `北海道産`) that have **no price of their own** and sit immediately adjacent to a main dish with an aligned price are automatically merged into one dish (while never merging section headers like `お椀もの` or modifiers that have their own price).

---

## 6. Settings, Legal T&C, Report & Support

1. **Settings Menu:**
   - Target Language selector
   - **Apple Offline Translation Pack Check & Pre-Download:** Linked to the currently selected Target Language (`JP → [Target Language]`), showing whether the on-device Apple Translation pack is downloaded and providing a button to download it beforehand (e.g. on Wi-Fi).
   - Live Shutter (Default **ON**)
   - **Colorblind Accessibility** toggle (Default **OFF**)
   - Always Show Mask / Fix Button (Default **OFF**)
   - Auto Price–Dish Pair (Experimental, Default **OFF**)
   - Report Misread / Missing Dish
   - Terms, Privacy & Allergy Disclaimer (T&C)
   - *(No detector-internal split settings exposed to users.)*
2. **Draft Terms, Privacy & Allergy Disclaimer (T&C):**
   - Clearly states that handwritten OCR & translations may contain errors, ingredient icons are automated estimates that **cannot guarantee absence of allergens/hidden ingredients** (users with allergies must confirm with restaurant staff), **cached exchange rates are indicative estimates only** (actual card FX rates, bank fees, and restaurant tax/service charges may differ), processing is on-device, and the app is provided "as is".
3. **Report Button:**
   - Placed unobtrusively in the **40% panel header** (next to `✕`, blocking zero content) and in **Settings**, pre-filling the selected item so users can flag OCR, translation, dictionary, or box-split issues.
4. **Buy Me a Coffee (In-App Purchase — Settings Only):**
   - Removed from the main camera screen to keep the viewfinder clean; presented as a subtle, friendly support banner inside **Settings**.
   - Implemented as a one-time In-App Purchase: **once purchased, the support banner turns into a subtle thank-you note and stays hidden permanently** (with a Restore Purchases option in Settings).
