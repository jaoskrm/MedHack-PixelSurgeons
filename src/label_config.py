# src/label_config.py

"""
Unified label mapping for GynSurg + Dresden datasets
Optimized for gynecologic laparoscopy (uterine fibroid surgery)
"""

# Unified classes across both datasets
LABEL_MAP = {
    'background': 0,
    'ureter': 1,              # Dresden only (CRITICAL!)
    'uterus': 2,              # GynSurg only
    'ovary': 3,               # GynSurg only
    'fallopian_tube': 4,      # GynSurg only
    'vessels': 5,             # Dresden (arteries, veins)
    'liver': 6,               # Dresden
    'colon': 7,               # Dresden
    'small_intestine': 8,     # Dresden
    'stomach': 9,             # Dresden
    'pancreas': 10,           # Dresden
    'spleen': 11,             # Dresden
    'abdominal_wall': 12,     # Dresden
}

NUM_CLASSES = len(LABEL_MAP)

# BGR colors for visualization (OpenCV uses BGR, not RGB)
COLOR_MAP = {
    0: (0, 0, 0),           # background - black
    1: (0, 255, 0),         # ureter - BRIGHT GREEN (CRITICAL!)
    2: (255, 100, 100),     # uterus - light blue
    3: (255, 165, 0),       # ovary - orange
    4: (128, 255, 0),       # fallopian tube - lime
    5: (0, 128, 128),       # vessels - olive
    6: (0, 0, 255),         # liver - red
    7: (0, 255, 255),       # colon - yellow
    8: (255, 0, 255),       # small intestine - magenta
    9: (255, 255, 0),       # stomach - cyan
    10: (128, 128, 0),      # pancreas - teal
    11: (128, 0, 128),      # spleen - purple
    12: (128, 128, 128),    # abdominal wall - gray
}

# Dresden NPZ class mapping (0-10 in dataset → unified IDs)
DSAD_TO_UNIFIED = {
    0: 12,  # abdominal_wall
    1: 7,   # colon
    2: 5,   # inferior_mesenteric_artery → vessels
    3: 5,   # intestinal_veins → vessels
    4: 6,   # liver
    5: 10,  # pancreas
    6: 8,   # small_intestine
    7: 11,  # spleen
    8: 9,   # stomach
    9: 1,   # ureter (MOST IMPORTANT!)
    10: 5,  # vesicular_glands → vessels
}

# ==========================================
#  CORRECTED GYNSURG MAPPING (FIXED!)
# ==========================================
# Values found: [0, 85, 170, 255]
GYNSURG_TO_UNIFIED = {
    0: 0,    # Background
    85: 2,   # Uterus
    170: 3,  # Ovary
    255: 0,  # Instrument -> Map to Background (Ignore tools)
}
