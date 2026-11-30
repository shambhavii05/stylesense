"""Complete-the-Look — a RULE-BASED outfit recommender.

Steps:
 1. Map the query's article type to an outfit group (Topwear, Bottomwear, Dress, Footwear, Bags, Accessories).
 2. Keep only gallery items from COMPLEMENTARY groups (e.g. Topwear -> Bottomwear + Footwear).
 3. Filter by same gender (or Unisex), compatible usage and season, and colour harmony.
 4. Rank the survivors by embedding cosine similarity + a small colour-harmony bonus.

Future work: replace these hand-written rules with a learned compatibility model
(e.g. a siamese network trained on co-purchase / outfit data such as the H&M dataset).
"""
from collections import Counter

import numpy as np

GROUPS = {
    "Topwear": ["Tshirts", "Shirts", "Tops", "Kurtas", "Kurtis", "Tunics", "Sweatshirts", "Sweaters", "Jackets", "Blazers"],
    "Bottomwear": ["Jeans", "Trousers", "Shorts", "Track Pants", "Skirts", "Leggings", "Capris"],
    "Dress": ["Dresses", "Jumpsuit", "Sarees"],
    "Footwear": ["Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals", "Flip Flops", "Sports Sandals"],
    "Bags": ["Handbags", "Backpacks", "Clutches", "Laptop Bag", "Messenger Bag"],
    "Accessories": ["Watches", "Sunglasses", "Belts", "Wallets", "Caps", "Ties", "Jewellery Set", "Earrings"],
}
TYPE2GROUP = {t: g for g, ts in GROUPS.items() for t in ts}

COMPLEMENT = {
    "Topwear": ["Bottomwear", "Footwear", "Accessories"],
    "Bottomwear": ["Topwear", "Footwear", "Accessories"],
    "Dress": ["Footwear", "Bags", "Accessories"],
    "Footwear": ["Topwear", "Bottomwear", "Accessories"],
    "Bags": ["Topwear", "Bottomwear", "Footwear"],
    "Accessories": ["Topwear", "Bottomwear", "Footwear"],
}

NEUTRALS = {"Black", "White", "Grey", "Navy Blue", "Beige", "Brown", "Silver", "Cream", "Off White",
            "Charcoal", "Tan", "Khaki", "Grey Melange", "Steel", "Skin", "Nude", "Gold"}
CLASHES = {frozenset(p) for p in [("Red", "Pink"), ("Red", "Orange"), ("Red", "Green"), ("Orange", "Pink"),
                                  ("Orange", "Purple"), ("Purple", "Yellow"), ("Green", "Orange"),
                                  ("Maroon", "Red"), ("Magenta", "Red")]}

SEASON_OK = {"Summer": {"Summer", "Spring"}, "Spring": {"Spring", "Summer", "Fall"},
             "Fall": {"Fall", "Winter", "Spring"}, "Winter": {"Winter", "Fall"}}
USAGE_OK = {"Casual": {"Casual", "Smart Casual", "Travel", "Sports"}, "Smart Casual": {"Smart Casual", "Casual", "Formal"},
            "Formal": {"Formal", "Smart Casual"}, "Sports": {"Sports", "Casual"},
            "Ethnic": {"Ethnic", "Casual"}, "Party": {"Party", "Smart Casual", "Casual"}, "Travel": {"Travel", "Casual"}}


def group_of(article_type: str) -> str:
    return TYPE2GROUP.get(article_type, "Accessories")


def colour_score(query_colour: str, cand_colour: str, cand_group: str, query_group: str = ""):
    """Return a bonus (higher = better match) or None if the colours clash."""
    if frozenset((query_colour, cand_colour)) in CLASHES:
        return None
    if cand_colour in NEUTRALS or query_colour in NEUTRALS:
        return 0.10                     # neutrals go with anything
    if (cand_group == "Bottomwear" and cand_colour == "Blue") or (query_group == "Bottomwear" and query_colour == "Blue"):
        return 0.10                     # blue denim behaves like a neutral
    return -0.05                        # two strong colours (same or different): allowed, slight penalty


def gender_ok(q, c):
    return q in ("Unknown", "Unisex") or c in (q, "Unisex")


def infer_context(gallery, neighbour_idx, k: int = 10):
    """Guess gender / usage / season of an uploaded image from its visually nearest gallery items."""
    nb = gallery.meta.iloc[list(neighbour_idx[:k])]
    ctx = {}
    for col in ["gender", "usage", "season"]:
        vals = [v for v in nb[col] if v != "Unknown"]
        ctx[col] = Counter(vals).most_common(1)[0][0] if vals else "Unknown"
    return ctx


def complete_the_look(gallery, query_emb, query_type, query_colour, ctx, n: int = 3, exclude=()):
    """Return up to n suggestions [{idx, group, score, reason}], one per complementary group where possible."""
    meta = gallery.meta
    q_group = group_of(query_type)
    targets = COMPLEMENT[q_group]
    sims = gallery.all_similarities(query_emb)          # cosine similarity to every gallery item (FAISS)
    groups = meta.articleType.map(group_of).values
    exclude = set(int(i) for i in exclude)

    per_group = {}
    for g in targets:
        base = np.where(groups == g)[0]
        base = [i for i in base if i not in exclude and gender_ok(ctx["gender"], meta.gender.iat[i])]
        # Strict rules first; relax season, then usage, if nothing survives.
        for relax in ([], ["season"], ["season", "usage"]):
            scored = []
            for i in base:
                if "usage" not in relax and ctx["usage"] in USAGE_OK and meta.usage.iat[i] not in USAGE_OK[ctx["usage"]]:
                    continue
                if "season" not in relax and ctx["season"] in SEASON_OK and meta.season.iat[i] not in SEASON_OK[ctx["season"]]:
                    continue
                bonus = colour_score(query_colour, meta.baseColour.iat[i], g, q_group)
                if bonus is None:
                    continue
                scored.append((float(sims[i]) + bonus, i, bonus))
            if scored:
                scored.sort(reverse=True)
                per_group[g] = (scored, relax)
                break

    # Round-robin over target groups so the outfit is varied (e.g. bottom + shoes + accessory).
    picks, rank = [], 0
    while len(picks) < n and any(rank < len(v[0]) for v in per_group.values()):
        for g in targets:
            if g in per_group and rank < len(per_group[g][0]) and len(picks) < n:
                score, i, bonus = per_group[g][0][rank]
                r = meta.iloc[i]
                colour_note = "neutral pairing" if bonus > 0 else ("same colour" if r.baseColour == query_colour else "contrast")
                relaxed = per_group[g][1]
                reason = (f"{g} · {r.baseColour} ({colour_note}) · {r.gender} · {r.usage} · {r.season}"
                          + (f" · relaxed: {', '.join(relaxed)}" if relaxed else ""))
                picks.append({"idx": int(i), "group": g, "score": score, "reason": reason})
        rank += 1
    return picks
