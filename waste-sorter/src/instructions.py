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
}


def advice_markdown(class_name: str, confidence: float, abstain_threshold: float) -> str:
    info = INFO[class_name]
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(info["steps"], 1))

    if confidence < abstain_threshold:
        banner = (
            f"> ⚠️ **Low confidence ({confidence:.0%})** — this prediction is below the "
            f"{abstain_threshold:.0%} threshold, so a human should confirm before acting.\n\n"
        )
    else:
        banner = f"> ✅ **Confidence {confidence:.0%}**\n\n"

    return (
        f"{banner}### {class_name.title()}\n\n"
        f"**Stream:** {info['stream']}  \n"
        f"**Bin:** {info['bin']}\n\n"
        f"**Steps**\n\n{steps}\n\n"
        f"💡 {info['tip']}"
    )
