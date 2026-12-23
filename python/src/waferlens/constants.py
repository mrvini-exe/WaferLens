"""Names and sizes shared by every stage. Class order defines logit order."""

KNOWN_CLASSES: tuple[str, ...] = (
    "none",
    "Center",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
)
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(KNOWN_CLASSES)}

# Never trained on: the open-set class (CLAUDE.md, invariant 1).
OOD_CLASS = "Donut"

IMAGE_SIZE = 64

DIE_NONE, DIE_PASS, DIE_FAIL = 0, 1, 2
