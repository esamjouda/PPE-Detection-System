"""Per-source annotation vocabulary: which region classes a dataset actually labels.

The corpus is block-diagonal. SHWD annotates heads and nothing else; CHVG has no
hands; facemask_detection has only heads. So a `hand` detection on a SHWD image
cannot be checked against ground truth at all -- the absence of a GT hand box
there is a fact about SHWD's label schema, not about the image.

Everything that treats "no GT match" as "false positive" inherits this:
`mine_negatives` (which never consulted it), mAP, threshold selection, and the
charged end-to-end accounting. This module makes the vocabulary explicit so those
can be corrected.

Derived from `regions.yaml` rather than hard-coded, so it cannot drift from the
config the builders use.
"""
from __future__ import annotations

from functools import lru_cache

from ppe.assemble import REGION_IDS, load_configs
from ppe.labels import REGION_ITEMS


@lru_cache(maxsize=1)
def region_vocabulary() -> dict[str, set[str]]:
    """{source: {region, ...}} for regions the source emits detect-role boxes for."""
    _, regions_cfg = load_configs()
    out: dict[str, set[str]] = {}
    for name, spec in (regions_cfg.get("sources") or {}).items():
        if spec.get("exclude") or spec.get("crop_only"):
            continue
        got = set()
        for entry in (spec.get("classes") or {}).values():
            if entry.get("role") == "detect" and entry.get("region") in REGION_IDS:
                got.add(entry["region"])
        out[name] = got
    return out


@lru_cache(maxsize=1)
def item_vocabulary() -> dict[str, set[str]]:
    """{source: {item, ...}} for items the source can state at all.

    An item is in vocabulary if some class asserts it (either polarity) or the
    source is declared dense for it -- dense means absence is a real negative,
    which is itself a statement.
    """
    _, regions_cfg = load_configs()
    out: dict[str, set[str]] = {}
    for name, spec in (regions_cfg.get("sources") or {}).items():
        if spec.get("exclude"):
            continue
        got = set(spec.get("dense_items") or [])
        for entry in (spec.get("classes") or {}).values():
            got.update((entry.get("item") or {}).keys())
        for lab in (spec.get("labels") or {}).values():
            got.update(lab.keys())
        out[name] = {i for i in got
                     if any(i in v for v in REGION_ITEMS.values())}
    return out


def source_of(uid_or_stem: str) -> str:
    """`sh17__0001234` -> `sh17`. Dataset filenames encode their source."""
    return uid_or_stem.split("__")[0]


def annotates_region(source: str, region: str) -> bool:
    return region in region_vocabulary().get(source, set())


def annotates_item(source: str, item: str) -> bool:
    return item in item_vocabulary().get(source, set())


def main() -> None:
    rv, iv = region_vocabulary(), item_vocabulary()
    regions = [k for k, _ in sorted(REGION_IDS.items(), key=lambda t: t[1])]
    items = [i for v in REGION_ITEMS.values() for i in v]
    print(f"{'source':<24}" + "".join(f"{r:>9}" for r in regions)
          + "  |" + "".join(f"{i[:9]:>11}" for i in items))
    for s in sorted(rv):
        print(f"{s:<24}"
              + "".join(f"{('yes' if r in rv[s] else '-'):>9}" for r in regions)
              + "  |"
              + "".join(f"{('yes' if i in iv.get(s, set()) else '-'):>11}"
                        for i in items))
    print(f"\nregion coverage: a source with '-' cannot falsify a detection of "
          f"that class,\nso every 'no GT match' on such an image is unverifiable, "
          f"not a false positive.")


if __name__ == "__main__":
    main()
