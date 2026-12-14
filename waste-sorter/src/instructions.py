"""Per-class disposal guidance shown in the demo.

Kept deliberately general: recycling rules differ by city, so the app says so.
"""

from __future__ import annotations

INFO = {
    "cardboard": {
        "stream": "Dry recyclable",
        "bin": "Blue / dry-waste bin",
        "steps": [
            "Flatten the box so it takes less space.",
            "Remove tape, staples and plastic windows.",
            "Keep it dry — wet or greasy cardboard is not recyclable.",
        ],
        "tip": "Greasy pizza boxes go in general waste, not recycling.",
    },
    "glass": {
        "stream": "Dry recyclable",
        "bin": "Green / glass bin",
        "steps": [
            "Empty and rinse the bottle or jar.",
            "Remove metal lids (recycle them separately as metal).",
            "Wrap broken glass in paper before disposal.",
        ],
        "tip": "Mirrors, window glass and ceramics are not container glass.",
    },
    "metal": {
        "stream": "Dry recyclable",
        "bin": "Blue / dry-waste bin",
        "steps": [
            "Empty and rinse cans, tins and foil.",
            "Crush cans to save space if your collector allows it.",
            "Keep sharp lids inside a tin and pinch it shut.",
        ],
        "tip": "Aerosol cans must be fully empty before recycling.",
    },
    "paper": {
        "stream": "Dry recyclable",
        "bin": "Blue / dry-waste bin",
        "steps": [
            "Keep paper clean and dry.",
            "Flatten envelopes and remove plastic windows.",
            "Shredded paper goes in a paper bag so it doesn't scatter.",
        ],
        "tip": "Tissues, paper towels and laminated paper are not recyclable.",
    },
    "plastic": {
        "stream": "Dry recyclable (check the resin code)",
        "bin": "Blue / dry-waste bin",
        "steps": [
            "Empty and rinse the container.",
            "Check the resin code (1 PET and 2 HDPE are most widely accepted).",
            "Leave the cap on bottles where your city accepts it.",
        ],
        "tip": "Thin bags and cling film usually jam sorting machines — drop them at a store bin.",
    },
    "trash": {
        "stream": "Non-recyclable",
        "bin": "General waste / landfill bin",
        "steps": [
            "Bag it so it doesn't contaminate recyclables.",
            "Check whether your city has a separate hazardous-waste drop-off.",
            "Prefer reusable alternatives next time.",
        ],
        "tip": "Batteries, e-waste and medicines need special drop-off points.",
    },
    # --- categories only the open-vocabulary fallback can name -----------------
    # The trained head knows the six materials above. These are the things that
    # used to be silently forced into "trash"; giving them their own advice is
    # the point of the fallback, so each one needs a real stream and real steps.
    "battery": {
        "stream": "Hazardous",
        "bin": "Battery drop-off (never kerbside)",
        "steps": [
            "Tape over the terminals so the cells can't short-circuit.",
            "Keep it out of general waste — lithium cells ignite in collection trucks.",
            "Supermarkets and council sites take domestic batteries free.",
        ],
        "tip": "Swollen or damaged cells go to a hazardous-waste point, not a shop bin.",
    },
    "e_waste": {
        "stream": "Electronic waste",
        "bin": "E-waste drop-off",
        "steps": [
            "Wipe personal data before handing over phones, drives or laptops.",
            "Remove and recycle any batteries separately.",
            "Send cables and chargers with it — they are e-waste too.",
        ],
        "tip": "Anything with a plug, cell or circuit board is e-waste, not landfill.",
    },
    "textile": {
        "stream": "Reusable / textile",
        "bin": "Textile bank or charity shop",
        "steps": [
            "Wash and dry items first — damp clothing gets rejected.",
            "Bag shoes in pairs so they stay matched.",
            "Worn-out fabric still goes to a textile bank, not the recycling bin.",
        ],
        "tip": "Oil-stained or wet textiles usually end up in general waste.",
    },
    "organic": {
        "stream": "Organic / compost",
        "bin": "Green / food-waste bin",
        "steps": [
            "Strip plastic film, stickers and elastic bands.",
            "Drain excess liquid so the bin stays light.",
            "Wrap loose scraps in newspaper or a certified compostable liner.",
        ],
        "tip": "Meat and cooked food only go in if your city's scheme accepts them.",
    },
    "ceramics": {
        "stream": "Non-recyclable",
        "bin": "General waste (or rubble point)",
        "steps": [
            "Wrap broken pieces in newspaper before binning them.",
            "Keep ceramics out of glass recycling — they melt at a different temperature.",
            "Whole tiles and pots may go to a construction-waste site.",
        ],
        "tip": "One ceramic mug can spoil a whole batch of recycled glass.",
    },
    "wood": {
        "stream": "Bulky / garden",
        "bin": "Bulky-waste or compost site",
        "steps": [
            "Pull out nails and screws where you can.",
            "Untreated timber can be chipped or composted.",
            "Painted or treated wood needs a household waste site.",
        ],
        "tip": "Flat-pack furniture is usually wood plus fittings — separate them.",
    },
    "styrofoam": {
        "stream": "Non-recyclable",
        "bin": "General waste",
        "steps": [
            "Break it into smaller pieces so it doesn't jam the bin.",
            "Keep it out of recycling — most cities cannot process polystyrene.",
            "Ask about a specialist drop-off for large amounts.",
        ],
        "tip": "Expanded polystyrene is mostly air; bag it so it doesn't blow away.",
    },
    "light_bulb": {
        "stream": "Hazardous",
        "bin": "Bulb / hazardous drop-off",
        "steps": [
            "Wrap the bulb so it can't break in transit.",
            "Fluorescent tubes and CFLs contain mercury — never bin them.",
            "LED and halogen bulbs count as e-waste.",
        ],
        "tip": "A broken CFL needs ventilating and careful clean-up, not a vacuum.",
    },
    "aerosol": {
        "stream": "Hazardous while pressurised",
        "bin": "Hazardous drop-off, or metal recycling once empty",
        "steps": [
            "Make sure the can is completely empty before recycling it.",
            "Never puncture or crush it.",
            "Part-full cans go to a hazardous-waste point.",
        ],
        "tip": "Aerosols can explode in a collection compactor.",
    },
    "medication": {
        "stream": "Hazardous (pharmaceutical)",
        "bin": "Pharmacy take-back",
        "steps": [
            "Keep tablets in their blister packs.",
            "Leave the label on so the pharmacist can identify them.",
            "Never flush medicines or put them in the bin.",
        ],
        "tip": "Most pharmacies take unwanted medicines back free of charge.",
    },
    "rubber": {
        "stream": "Non-recyclable / specialist",
        "bin": "General waste or tyre centre",
        "steps": [
            "Take tyres and tubes to a tyre centre or household waste site.",
            "Small rubber items go in general waste.",
            "Check for a local rubber-recycling scheme first.",
        ],
        "tip": "Tyres are banned from most kerbside collections.",
    },
    "garden": {
        "stream": "Organic / green waste",
        "bin": "Green / garden bin",
        "steps": [
            "Cut branches down so the lid still closes.",
            "Keep soil, stones and plastic bags out.",
            "Check whether your city takes branches or only soft cuttings.",
        ],
        "tip": "Invasive weeds may need the household waste site instead.",
    },
    "hygiene": {
        "stream": "Non-recyclable",
        "bin": "General waste",
        "steps": [
            "Bag it securely — never put it in recycling.",
            "Use a dedicated sanitary bin where one is provided.",
            "Wash your hands after handling.",
        ],
        "tip": "Nappies and sanitary products are never recyclable, whatever the packaging says.",
    },
    "composite_cup": {
        "stream": "Non-recyclable (mixed material)",
        "bin": "General waste, or a cup-return scheme",
        "steps": [
            "Empty out any liquid first.",
            "The plastic lining means most paper mills reject these cups.",
            "Use a retailer's cup-return scheme where one exists.",
        ],
        "tip": "A 'compostable' cup usually needs an industrial composter, not a home bin.",
    },
    "paint": {
        "stream": "Hazardous",
        "bin": "Household hazardous-waste point",
        "steps": [
            "Keep it in the original container with the lid on.",
            "Let small amounts dry out with the lid off, then bin the solid paint.",
            "Never pour it down a drain.",
        ],
        "tip": "A tin that is completely dry and empty can often go as metal.",
    },
}

# Display names for the labels above (the fallback's keys are snake_case).
DISPLAY = {
    "e_waste": "E-waste",
    "light_bulb": "Light bulb",
    "composite_cup": "Disposable cup",
    "styrofoam": "Styrofoam",
}


def display_name(label: str) -> str:
    return DISPLAY.get(label, label.replace("_", " ").title())


def advice_markdown(
    class_name: str,
    confidence: float,
    abstain_threshold: float,
    source: str = "closed",
) -> str:
    """Disposal guidance for a label from either stage of the pipeline.

    `source` says where the label came from: the trained head ("closed"), the
    zero-shot catalogue ("open") or neither ("none"). The banner is the only
    thing that changes -- the advice itself is the same table.
    """
    info = INFO[class_name]
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(info["steps"], 1))

    if source == "open":
        banner = (
            f"> 🔎 **Matched outside the trained six ({confidence:.0%})** — this label "
            "comes from a zero-shot image-text model, not the fine-tuned classifier. "
            "Confirm it by eye before acting.\n\n"
        )
    elif source == "none":
        banner = (
            "> ⚠️ **No confident match** — neither model recognises this item. "
            "Sort it by hand.\n\n"
        )
    elif confidence < abstain_threshold:
        banner = (
            f"> ⚠️ **Low confidence ({confidence:.0%})** — this prediction is below the "
            f"{abstain_threshold:.0%} threshold, so a human should confirm before acting.\n\n"
        )
    else:
        banner = f"> ✅ **Confidence {confidence:.0%}**\n\n"

    return (
        f"{banner}### {display_name(class_name)}\n\n"
        f"**Stream:** {info['stream']}  \n"
        f"**Bin:** {info['bin']}\n\n"
        f"**Steps**\n\n{steps}\n\n"
        f"💡 {info['tip']}"
    )
