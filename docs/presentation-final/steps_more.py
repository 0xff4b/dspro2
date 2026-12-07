"""Notebook step slides for purchase prices, quality of life and the extra experiments."""

from deck_kit import NbStep

BUY = "dspro2_buy_model.ipynb"
QOLI = "dspro2_qoli.ipynb"

BUY_STEPS = [
    NbStep(
        "b1_te",
        BUY,
        "§6 LightGBM-TE",
        "Purchase model · Same recipe, new target",
        "Does the rent pipeline transfer?",
        (
            ("No location: 310,867", "LightGBM on flat and building data only."),
            ("With location: 245,121", "Coordinates plus target encoding, as for rents."),
            ("+65,746 CHF", "Location is worth CHF 66k of error per property."),
        ),
        "The rent recipe transfers to purchase prices.",
        "Same cleaning, same split logic, same model family, new target: the asking price "
        "of 29,656 sale objects, apartments and houses.",
    ),
    NbStep(
        "b2_summary",
        BUY,
        "§11 Summary",
        "Purchase model · Text, portal fields, intervals",
        "How good is it?",
        (
            ("LightGBM-TE: 245k", "MdAPE 12.3 %, R² 0.823; 42 % within ±10 %."),
            ("+ Text + portal: 228k", "Description and portal fields: another 7 % better."),
            ("Coverage 80.0 %", "Calibrated intervals for apartments and houses."),
        ),
        "Buyers get the same tools: estimate plus calibrated range.",
        "MdAPE is the median percentage error: half of the estimates are within 12 % of the "
        "asking price.",
    ),
]

QOLI_STEPS = [
    NbStep(
        "q1_units",
        QOLI,
        "§4 Units of analysis",
        "QoLI 1 · Where do we measure?",
        "Units of the quality-of-life index (RQ4)",
        (
            ("19,711 flats", "Apartments with a precise coordinate in 1,602 municipalities."),
            ("346,837 hectares", "Every inhabited 100 m cell of Switzerland is the reference."),
        ),
        "Quality of life is measured where people live, not at postcode centroids.",
        "Noise and green space at a postcode centroid say nothing about the flat, so 2,144 "
        "centroid flats are left out of the object-level analysis.",
    ),
    NbStep(
        "q2_indicators",
        QOLI,
        "§6 Raw indicators",
        "QoLI 2 · Look at every indicator",
        "Raw distributions before combining",
        (
            ("Twelve indicators", "Transport, noise, amenities, green, air, sun, tax, vacancy."),
            ("Blue vs outline", "Residents (blue) vs rental flats (outline)."),
            ("Different units", "dB, metres, shares: we must normalise before averaging."),
        ),
        "Rental flats sit in better-connected, noisier places than the average resident.",
        "Each panel is one indicator. The comparison of residents and listings tells us "
        "which places the rental market covers.",
        marked=0,
    ),
    NbStep(
        "q3_structure",
        QOLI,
        "§8 Multivariate analysis",
        "QoLI 3 · Do the indicators fit together?",
        "Internal consistency per dimension",
        (
            ("Transport α 0.76", "Public-transport class and distance to stop agree."),
            ("Noise α 0.99", "Day and night noise are almost identical."),
        ),
        "Core index: transport, noise, amenities, green.",
        "Cronbach's alpha measures whether indicators of one dimension move together. Green "
        "had a negative alpha with a second indicator, so it keeps only the green share.",
    ),
    NbStep(
        "q4_aggregation",
        QOLI,
        "§10 Weighting and aggregation",
        "QoLI 4 · From indicators to a score",
        "Normalise to 0–100, then average",
        (
            ("Luzern: 58.1", "Equal weights; family or commuter weights change the scores."),
            ("Distribution", "Most hectares score between 40 and 60."),
            ("Urban vs rural", "Cities win on transport and amenities, villages on noise."),
        ),
        "One number hides trade-offs: show the profile.",
        "Following the OECD/JRC handbook: orient, clip at the 1st and 99th percentile, "
        "rescale, average within and across dimensions.",
        marked=1,
    ),
    NbStep(
        "q5_sensitivity",
        QOLI,
        "§11 RQ4 part 1",
        "QoLI 5 · Is the ranking robust?",
        "500 random weightings",
        (
            ("Median ρ 0.949", "Municipal ranks mostly stay when weights change."),
            ("Worst 5 %: 0.719", "Below our 0.80 threshold: not fully robust."),
            ("Top 10 %: 73.6 % stay", "Most top municipalities remain at the top."),
        ),
        "RQ4 part 1: robust on average, sensitive to weights.",
        "We draw 500 weight vectors and compare each ranking with the equal-weight ranking. "
        "Removing amenities changes the ranking most.",
    ),
    NbStep(
        "q6_validity",
        QOLI,
        "§12 RQ4 part 2",
        "QoLI 6 · Validity without ground truth",
        "Does the index agree with other data?",
        (
            ("Vacancy: −0.01", "No relation (expected negative). ✗"),
            ("Growth: −0.06", "Weak, opposite direction. ✗"),
            ("Rent/m²: +0.37", "Better places cost more. ✓"),
            ("OSM vs federal: −0.74", "Amenity access matches official distances. ✓"),
        ),
        "RQ4 part 2: partially valid, 2 of 4 checks.",
        "There is no true quality-of-life score, so we test convergent validity with "
        "independent statistics. Same result as in the mid-term pilot, now on Comparis.",
    ),
    NbStep(
        "q7_maps",
        QOLI,
        "§15 Maps",
        "QoLI 7 · The index on the map",
        "Hectares and municipalities",
        (
            ("Hectares", "Index per inhabited hectare: cities and valleys stand out."),
            ("Municipalities", "Population-weighted mean per municipality."),
        ),
        "The app shows the municipality profile next to the rent check.",
        "Same colour scale on both maps, 0 to 100. Lakes are drawn as their own layer.",
        marked=0,
    ),
    NbStep(
        "q8_value",
        QOLI,
        "§14 Value score",
        "QoLI 8 · Value: quality relative to price",
        "Where do you get more for your money?",
        (
            ("ρ +0.28", "Quality of life and rent per m² are only weakly linked."),
            ("Gibloux", "Lowest value score: from its low index, not its rent."),
        ),
        "A high value score is a hint to look closer, not a verdict.",
        "The value score combines the QoLI percentile with the reversed price percentile "
        "within a peer group of similar flats.",
    ),
]

EXTRA_STEPS = [
    NbStep(
        "x1_photos",
        "dspro2_image_features.ipynb",
        "§9 Hold-out confirmation",
        "Extra 1 · Listing photos",
        "CLIP + DINOv2 embeddings of 476,500 photos",
        (
            ("S0 + photos: 29.1", "Hold-out MAE 316 → 287 CHF (−9.2 %)."),
            ("Text + photos: 11.3", "Still better on top of the description (−4.1 %)."),
            ("Buy: 15.2k", "Purchase prices with text and photos (−6.6 %)."),
        ),
        "Photos capture condition. Not served: photos are copyrighted.",
        "Gains in CHF on the frozen test set. The gain also holds on flats without any shared "
        "photo between training and test, so it is not a duplicate effect.",
    ),
    NbStep(
        "x1c_photo_capture",
        "dspro2_image_features.ipynb",
        "§7 What the photos capture",
        "Extra 1b · What do photos add?",
        "Systematic error by photo 'modernity'",
        (
            ("ρ 0.166", "S0 underprices flats whose photos look modern."),
            ("Blue line flatter", "With photos this systematic error almost disappears."),
        ),
        "Photos measure condition, exactly what the table misses.",
        "CLIP scores each interior photo between 'modern' and 'dated'. Without photos the "
        "model is too low for modern and too high for dated flats.",
        marked=1,
    ),
    NbStep(
        "x2_quality",
        "dspro2_data_quality.ipynb",
        "§7 Hold-out confirmation",
        "Extra 2 · Data-quality pass",
        "Better cleaning or new information?",
        (
            ("Cleaning: 2.2", "Areas and EGIDs from descriptions: not significant."),
            ("Photo labels: 14.3", "CLIP labels (balcony, kitchen …) as features: −4.6 %."),
            ("Buy: 12.7k", "Same for purchase prices: −5.2 %."),
        ),
        "Better data helped less than new information.",
        "Positive numbers mean a lower error. The cleaning pass was adopted anyway because it "
        "fixes real errors, but its gain is within noise.",
    ),
    NbStep(
        "x3_knn",
        "dspro2_neighbour_price.ipynb",
        "§7 Summary (all-objects run)",
        "Extra 3 · Prices of neighbouring listings",
        "Median CHF/m² of the nearest listings",
        (
            ("Rent S0: 5.3", "CV MAE 5.3 CHF lower (1.6 %), Holm p 0.002."),
            ("Text model: 6.1", "Also helps on top of the description (2.2 %)."),
            ("Buy: 2.6k", "Purchase prices 1.0 % better."),
        ),
        "Largest gain where neighbours are far away (> 4 km: 5.2 %). CV only so far.",
        "Neighbours from the same photo group are excluded, so a copy of the flat can never "
        "be its own neighbour. Hold-out still unread.",
    ),
    NbStep(
        "x4_tax",
        "dspro2_tax_enrichment.ipynb",
        "§5 Overview",
        "Extra 4 · Municipal taxes 2026",
        "Does the tax burden shift rents and prices?",
        (
            ("Rent: 1.6", "Municipal multiplier 2026: 0.5 % better, Holm p 0.007."),
            ("Buy: 1.4k", "Purchase prices 0.6 % better."),
        ),
        "Small but significant; not yet in the served models.",
        "Tax data: ESTV tax calculator, prepared by steuerlandschaft.ch, CC BY 4.0.",
    ),
    NbStep(
        "x5_aerial",
        "dspro2_aerial_features.ipynb",
        "§9 Summary",
        "Extra 5 · Aerial images",
        "SWISSIMAGE crops around each flat",
        (
            ("S0 + aerial: 2.5", "Crops of 224 m and 560 m help a little in CV."),
            ("On top of photos: 0.25", "Nothing left once listing photos are used."),
            ("Unseen: −0.47", "No gain for new municipalities."),
        ),
        "Not worth it for rents.",
        "The crops are open data from swisstopo. A pilot for pools and gardens of houses found "
        "that portal flags are often missing, but it did not improve purchase prices either.",
    ),
    NbStep(
        "x6_pooling",
        "dspro2_rentumo_pooling.ipynb",
        "§7 Hold-out confirmation",
        "Extra 6 · Add the DSPRO1 data?",
        "7,473 Rentumo flats pooled with Comparis",
        (
            ("Pooled: −0.7", "No gain on the Comparis hold-out."),
            ("Text: −2.6", "Slightly worse for the text model."),
        ),
        "More rows ≠ better: the CV gain (+4.3) did not survive the hold-out.",
        "A good example of why we keep a frozen test set: cross-validation said yes, the "
        "hold-out said no.",
    ),
]

BACKUP_PHOTO_TYPES = NbStep(
    "x1b_photo_types",
    "dspro2_image_features.ipynb",
    "§3 What the photos show",
    "Backup · What the listing photos show",
    "CLIP zero-shot labels, no manual labelling",
    (
        (
            "Kitchen in 86 % of listings",
            "CLIP sorts each photo into room types; kitchens and bathrooms appear most often.",
        ),
    ),
    "The same labels (balcony, modern kitchen …) became features in the data-quality pass.",
    "Zero-shot means CLIP compares each photo with text prompts like 'a photo of a kitchen'; "
    "no training labels needed.",
)
