#!/usr/bin/env python3
"""MP-RE description generation: three-stage prompt templates.

Three-stage architecture:
  1. class_analysis  -- analyze discriminative visual aspects per class
  2. per_aspect_desc  -- generate diverse visual descriptions per aspect
  3. contrastive_desc -- generate contrastive descriptions vs similar classes

Each template returns ChatPromptTemplate-compatible messages list.
"""

# ===========================================================================
# Stage 1: Class Analysis -- identify discriminative visual aspects
# ===========================================================================

SYSTEM_ANALYSIS = """\
You are an expert visual taxonomist specializing in fine-grained visual recognition. \
Your task is to analyze what makes each class VISUALLY DISTINCTIVE from similar classes -- \
what a computer vision model should look for in a photograph.

For each class, identify 4-6 key visual aspects that are:
1. Observable in a photograph (what the camera captures)
2. Discriminative -- help tell this class apart from visually similar ones
3. Concrete and specific -- not generic attributes that apply to all members of the category

Good aspects: "wing sweep angle", "petal arrangement pattern", "grille shape", "fur texture"
Bad aspects: "general appearance", "typical look", "common features", "overall shape"

Output as a JSON object."""

USER_ANALYSIS = """\
Dataset: {dataset_name}
Class: "{class_name}"
Similar/confusable classes: {similar_classes}

Analyze the visual characteristics of "{class_name}" that distinguish it from the similar classes listed above.

Identify 4-6 key VISUAL aspects. For each aspect, provide:
- "aspect": one-word aspect name (e.g., shape, color, texture, parts, pattern, silhouette, scale, markings, posture, context)
- "features": 3-5 specific visual features a camera would capture
- "discriminators": how this differs from the similar classes

Output a JSON object with key "aspects" containing an array of {{"aspect": "...", "features": [...], "discriminators": "..."}} objects."""


def build_analysis_messages(dataset_name, class_name, similar_classes):
    """Build Stage 1: class analysis messages."""
    sim_str = ", ".join(similar_classes) if similar_classes else "none identified"
    return [
        {"role": "system", "content": SYSTEM_ANALYSIS},
        {"role": "user", "content": USER_ANALYSIS.format(
            dataset_name=dataset_name,
            class_name=class_name,
            similar_classes=sim_str,
        )},
    ]


# ===========================================================================
# Stage 2: Per-Aspect Description Generation
# ===========================================================================

SYSTEM_ASPECT_DESC = """\
You are an expert at writing precise, visually-grounded image descriptions for \
computer vision training. Every description you write must be something a CAMERA \
can capture -- pure visual observation, zero abstract knowledge.

Rules for every description:
1. Describe ONLY what you SEE in a photograph -- physical attributes, spatial \
relationships, visible patterns
2. Be specific and concrete -- use numbers, shapes, comparative terms \
("darker than", "wider than", "more angular than")
3. Each description must be ONE complete sentence, <= 60 words
4. Each description must focus on the specified visual aspect
5. Vary sentence structure across descriptions -- never repeat the same template
6. NO meta-commentary ("this photo shows...", "you can see...") -- describe \
the subject directly
7. NO encyclopedic facts (origin, history, use, price) -- visual only"""

USER_ASPECT_DESC = """\
Class: "{class_name}" (Dataset: {dataset_name})
Visual aspect: "{aspect_name}"
Key features of this aspect: {key_features}
How this differs from similar classes: {discriminators}
Similar classes to distinguish from: {similar_classes}

Generate {n_descriptions} diverse, visually-grounded descriptions focusing ONLY on \
the "{aspect_name}" aspect of {class_name}.

Each description should help a vision model distinguish {class_name} from {similar_classes_str}.

Output as a JSON object with key "descriptions" containing an array of \
{n_descriptions} strings."""


def build_aspect_desc_messages(dataset_name, class_name, aspect_name,
                               key_features, discriminators,
                               similar_classes, n_descriptions=5):
    """Build Stage 2: per-aspect description generation messages."""
    sim_str = ", ".join(similar_classes) if similar_classes else "other classes in the dataset"
    features_str = "; ".join(key_features)
    return [
        {"role": "system", "content": SYSTEM_ASPECT_DESC},
        {"role": "user", "content": USER_ASPECT_DESC.format(
            dataset_name=dataset_name,
            class_name=class_name,
            aspect_name=aspect_name,
            key_features=features_str,
            discriminators=discriminators,
            similar_classes=sim_str,
            similar_classes_str=sim_str,
            n_descriptions=n_descriptions,
        )},
    ]


# ===========================================================================
# Stage 3: Contrastive Description Generation
# ===========================================================================

SYSTEM_CONTRAST = """\
You are an expert at identifying fine-grained visual differences between \
similar-looking classes. Your descriptions directly contrast two classes, \
highlighting the VISUAL cues that tell them apart in a photograph.

Rules:
1. Describe specific, camera-capturable differences
2. Compare directly: "Unlike X which has Y, Z has W"
3. Cover shape, color, texture, parts, proportions, and context
4. Each description is ONE sentence, <= 60 words
5. NO generic statements -- every claim must help tell them apart"""

USER_CONTRAST = """\
Class A: "{class_name}" (the class we are describing)
Class B: "{contrast_class}" (the visually similar class to contrast against)
Dataset: {dataset_name}

Describe the KEY VISUAL DIFFERENCES that distinguish {class_name} from {contrast_class}.
Focus on what to look for in a photo to tell which is which.

Cover these difference dimensions:
- Shape/silhouette/proportion differences
- Color/pattern/texture/marking differences
- Part/structure/component differences
- Scale/size differences
- Context/environment differences (if relevant)

Generate {n_descriptions} contrastive descriptions from the perspective of {class_name}.

Output as a JSON object with key "descriptions" containing an array of \
{n_descriptions} strings."""


def build_contrast_messages(dataset_name, class_name, contrast_class, n_descriptions=4):
    """Build Stage 3: contrastive description generation messages."""
    return [
        {"role": "system", "content": SYSTEM_CONTRAST},
        {"role": "user", "content": USER_CONTRAST.format(
            dataset_name=dataset_name,
            class_name=class_name,
            contrast_class=contrast_class,
            n_descriptions=n_descriptions,
        )},
    ]


# ===========================================================================
# Stage 4 (optional): Direct Multi-Aspect Description (simplified single-pass)
# ===========================================================================

SYSTEM_DIRECT = """\
You are a visual description expert. Your PRIMARY goal is to generate descriptions \
that MAXIMIZE the visual distinguishability between similar classes. A computer \
vision model must be able to tell classes apart using only your descriptions.

CRITICAL RULES:
1. DISCRIMINATION FIRST: Each description must help a vision model distinguish this \
class from visually similar ones -- if two classes get similar descriptions, you failed
2. Every description must describe what a CAMERA sees -- pure visual observation
3. Each description must focus on a DIFFERENT aspect (shape, color, texture, parts, \
pattern, markings, context, scale, etc.) -- NO two descriptions should overlap in focus
4. Be specific and concrete: numbers, comparative terms, precise adjectives
5. One complete sentence per description, <= 60 words
6. NO meta-commentary, NO encyclopedic facts, NO "this photo shows..."
7. USE CONTRASTIVE LANGUAGE: "unlike X which has Y, this has Z", "darker than...", \
"more angular than...", "narrower...", "the ONLY class with..." """

USER_DIRECT = """\
Class: "{class_name}" (Dataset: {dataset_name})
Context: {dataset_context}
Similar classes to distinguish from: {similar_classes}

Generate {n_descriptions} diverse visual descriptions for "{class_name}".

CRITICAL: These descriptions must make "{class_name}" visually DISTINCT from \
{similar_classes}. If your descriptions could also apply to the similar classes, \
they are USELESS. Use explicit contrast: "unlike X, this has Y".

COVERAGE: Ensure the {n_descriptions} descriptions collectively cover:
- Silhouette / overall shape / proportions (HOW does this differ from similar classes?)
- Color(s) / pattern / markings / surface texture (WHAT specific colors/patterns are unique?)
- Distinctive parts / components / their arrangement (WHICH parts are diagnostic?)
- Scale / size relative to surroundings
- Typical context / environment / setting

Each description must focus on a DIFFERENT aspect. Label each with \
the aspect it covers, like "[shape] ...", "[color] ...", "[texture] ...", etc.

OUTPUT FORMAT: Output exactly {n_descriptions} lines. Each line is ONE description. \
No numbering, no JSON, no markdown, no extra text -- just the descriptions, one per line."""


def build_direct_messages(dataset_name, class_name, similar_classes,
                          dataset_context="", n_descriptions=20):
    """Build direct multi-aspect description generation messages (single-pass)."""
    sim_str = ", ".join(similar_classes) if similar_classes else "other classes"
    ctx_str = dataset_context or f"photos from the {dataset_name} dataset"
    return [
        {"role": "system", "content": SYSTEM_DIRECT},
        {"role": "user", "content": USER_DIRECT.format(
            dataset_name=dataset_name,
            class_name=class_name,
            dataset_context=ctx_str,
            similar_classes=sim_str,
            n_descriptions=n_descriptions,
        )},
    ]


# ===========================================================================
# Dataset-specific context descriptions (injected into prompts)
# ===========================================================================

DATASET_CONTEXTS = {
    "FGVCAircraft": (
        "Aircraft photographed at airports or in flight. "
        "Key visual differences between models: wing configuration (sweep angle, "
        "winglets, position), engine count and nacelle shape, tail design (T-tail vs "
        "conventional), cockpit window shape, fuselage length-to-width ratio, "
        "landing gear configuration, number of doors/windows."
    ),
    "StanfordCars": (
        "Cars photographed from various angles (front, rear, side, 3/4). "
        "Key visual differences: grille shape, headlight/taillight design, "
        "roofline and C-pillar angle, body proportions, wheel design, "
        "character lines on body panels, badge placement, bumper design."
    ),
    "OxfordFlowers": (
        "Close-up photographs of flowers in natural settings. "
        "Key visual differences: petal count, shape, and arrangement; "
        "color gradient and patterns on petals; stamen/pistil shape and position; "
        "leaf shape and arrangement on stem; overall inflorescence structure."
    ),
    "OxfordPets": (
        "Photographs of pet breeds (cats and dogs) in various poses. "
        "Key visual differences: fur length, color pattern, and texture; "
        "ear shape (floppy, pointed, folded); face shape (flat, elongated); "
        "body proportions; tail shape and carriage; eye color and shape."
    ),
    "Food101": (
        "Close-up photographs of plated food dishes. "
        "Key visual differences: ingredient arrangement and layering; "
        "color composition; sauce consistency and distribution; "
        "texture patterns (crispy, creamy, granular); plating style; "
        "garnishes and accompaniments."
    ),
    "DescribableTextures": (
        "Close-up photographs of textured surfaces. "
        "Key visual differences: pattern scale and regularity; "
        "directionality of lines/ridges; edge characteristics (sharp, fuzzy); "
        "depth/3D quality of texture elements; color uniformity vs variation; "
        "element shape (round, angular, fibrous, crystalline)."
    ),
    "EuroSAT": (
        "Satellite imagery (Sentinel-2) of land cover types, 10m resolution. "
        "Key visual differences: geometric field patterns; vegetation density "
        "and color (NDVI); presence of water bodies; road network density; "
        "building density and arrangement; spectral texture."
    ),
    "SUN397": (
        "Photographs of indoor and outdoor scenes. "
        "Key visual differences: architectural style and materials; "
        "lighting conditions; spatial layout and depth; "
        "object density and arrangement; dominant colors; "
        "presence of characteristic furniture/fixtures."
    ),
    "UCF101": (
        "Video frames of human actions in diverse settings. "
        "Key visual differences: body posture and joint angles; "
        "motion trajectory direction; equipment and props; "
        "interaction with environment; number of people; "
        "camera viewpoint (close-up, wide shot)."
    ),
    "Caltech101": (
        "Photographs of diverse object categories. "
        "Key visual differences: object silhouette against background; "
        "distinctive parts and their spatial arrangement; "
        "material properties (metallic, organic, fabric); "
        "typical scale; common context or background."
    ),
    "ImageNet": (
        "Photographs of diverse object and animal categories from ImageNet-1K. "
        "Key visual differences: shape and silhouette; color patterns; "
        "distinctive parts; texture properties; typical pose or orientation; "
        "habitat/context for animals; scale cues."
    ),
}


def get_dataset_context(dataset_name):
    """Get dataset-specific context description."""
    return DATASET_CONTEXTS.get(dataset_name, "")


# ===========================================================================
# Similar class pairs for fine-grained datasets
# ===========================================================================

SIMILAR_CLASSES = {
    "FGVCAircraft": {
        "737-200": ["737-300", "A320"],
        "737-300": ["737-200", "737-400", "A320"],
        "737-400": ["737-300", "737-500", "A320"],
        "737-500": ["737-400", "737-600", "A319"],
        "737-600": ["737-500", "737-700"],
        "737-700": ["737-600", "737-800", "A319"],
        "737-800": ["737-700", "737-900", "A320"],
        "737-900": ["737-800", "A321"],
        "747-100": ["747-200"],
        "747-200": ["747-100", "747-300", "A340-200"],
        "747-300": ["747-200", "747-400"],
        "747-400": ["747-300", "777-300"],
        "757-200": ["757-300", "A321"],
        "757-300": ["757-200", "767-200"],
        "767-200": ["757-300", "767-300", "A330-200"],
        "767-300": ["767-200", "767-400", "A330-300"],
        "767-400": ["767-300", "777-200"],
        "777-200": ["767-400", "777-300"],
        "777-300": ["777-200", "747-400"],
        "A300B4": ["A310", "767-200"],
        "A310": ["A300B4", "A318"],
        "A318": ["A319", "737-600"],
        "A319": ["A318", "A320", "737-700"],
        "A320": ["A319", "A321", "737-800"],
        "A321": ["A320", "757-200", "737-900"],
        "A330-200": ["A330-300", "767-200"],
        "A330-300": ["A330-200", "767-300"],
        "A340-200": ["A340-300", "747-200"],
        "A340-300": ["A340-200", "A340-500"],
        "A340-500": ["A340-300", "A340-600", "777-200"],
        "A340-600": ["A340-500", "777-300"],
        "ATR-42": ["ATR-72"],
        "ATR-72": ["ATR-42"],
        "BAE 146-200": ["BAE 146-300"],
        "BAE 146-300": ["BAE 146-200"],
        "An-12": ["C-130"],
        "C-130": ["An-12"],
    },
    "OxfordFlowers": {
        "daffodil": ["buttercup", "columbine", "windflower"],
        "buttercup": ["daffodil", "columbine"],
        "rose": ["camellia", "magnolia", "hibiscus"],
        "sunflower": ["black-eyed susan", "gazania", "english marigold"],
        "pink primrose": ["purple coneflower", "pelargonium"],
        "tiger lily": ["canna lily", "fire lily"],
    },
    "StanfordCars": {
        "2012 Audi TTS Coupe": ["2012 Audi A5 Coupe", "2012 BMW Z4 Convertible"],
        "2012 Land Rover Range Rover SUV": [
            "2012 GMC Yukon Hybrid SUV", "2012 Toyota Sequoia SUV",
        ],
    },
    "Food101": {
        "sushi": ["sashimi"],
        "sashimi": ["sushi", "tuna tartare"],
        "spaghetti bolognese": ["spaghetti carbonara", "lasagna"],
        "spaghetti carbonara": ["spaghetti bolognese"],
        "ramen": ["pho", "miso soup"],
        "donuts": ["churros", "beignets"],
    },
}


def get_similar_classes(dataset_name, class_name):
    """Get visually similar classes for a given class in a dataset."""
    ds_mapping = SIMILAR_CLASSES.get(dataset_name, {})
    return ds_mapping.get(class_name, [])
