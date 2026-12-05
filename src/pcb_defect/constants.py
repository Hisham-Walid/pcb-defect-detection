"""Shared dataset metadata."""

CLASS_NAMES = (
    "open_circuit",
    "short_circuit",
    "mouse_bite",
    "spur",
    "spurious_copper",
    "missing_hole",
)

# DeepPCB uses IDs 1..6. YOLO uses zero-based IDs.
DEEPCB_TO_YOLO = {source_id: source_id - 1 for source_id in range(1, 7)}

