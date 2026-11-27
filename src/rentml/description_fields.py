"""Shared field names and types for RentLens listing-description extraction."""

ENUM_VALUES = {
    "view": ("none", "lake", "mountain", "city", "other"),
    "parking": ("none", "outdoor", "garage"),
    "rent_regime": ("market", "cooperative", "cost_based_or_subsidised", "shared_flat"),
}
ATTRIBUTE_FIELDS = {
    "floor": "integer",
    "has_lift": "boolean",
    "has_balcony_or_terrace": "boolean",
    "view": "enum",
    "renovation_year": "integer",
    "is_furnished": "boolean",
    "is_temporary": "boolean",
    "parking": "enum",
    "is_minergie": "boolean",
    "pets_allowed": "boolean",
    "has_garden": "boolean",
    "has_own_washer": "boolean",
    "is_new_build": "boolean",
    "is_attic": "boolean",
    "area_sqm": "number",
    "rooms": "number",
    "rent_regime": "enum",
}
