"""
Default tunables for funscript generation.

Ported from the Funscript Haven Stash plugin's own config file. Kept as a
real module (not flattened into the request model's own hardcoded defaults)
because these are meant to become real stash-sense2 Settings entries later --
the request model in funscript_router.py reads its per-field defaults from
here, so wiring that up later is a small addition, not a rebuild.
"""

import os

# Tag names that indicate a VR scene (case-insensitive) -- used only if a
# caller wants server-side VR detection; the "Funscript Scene Trigger"
# Stash plugin currently computes this client-side from tags/title it
# already has and passes vr_mode explicitly instead.
VR_TAG_NAMES = ["VR", "Virtual Reality", "180°", "360°"]

# ----------------- Processing Settings -----------------

# Deliberately not os.cpu_count(). Benchmarked live on the reference
# deployment (32-core host): isolated the per-pair optical-flow compute
# phase (Pool(processes=N).starmap(precompute_wrapper, ...)) on one real
# 3000-frame chunk, reused across every N to isolate exactly what
# `threads` controls --
#
#   threads=1:  24.45s ( 122.7 pairs/sec)
#   threads=2:  12.69s ( 236.3 pairs/sec)
#   threads=4:   6.68s ( 448.7 pairs/sec)
#   threads=8:   3.92s ( 764.4 pairs/sec)
#   threads=16:  2.92s (1028.4 pairs/sec)  <- best
#   threads=24:  2.98s (1007.0 pairs/sec)  <- *slower* than 16
#
# 16 is the real sweet spot, not just "more is better capped somewhere
# reasonable": 24 processes actually underperformed 16, most likely IPC
# overhead (each worker pickles a full flow field, ~512KB, back to the
# main process -- more concurrent workers means more of that competing
# for the same pipe/memory bandwidth) outweighing the added parallelism
# past that point. min() still protects a smaller host from asking for
# more processes than it has cores.
THREADS = min(os.cpu_count() or 4, 16)
DETREND_WINDOW = 2          # seconds; integer 1-10 in the old plugin UI
NORM_WINDOW = 4             # seconds; integer 1-10 in the old plugin UI
BATCH_SIZE = 3000           # frames per chunk
KEYFRAME_REDUCTION = True

# NOTE: no OVERWRITE default here -- generation never touches disk (see
# funscript_generator.generate_funscript()'s own docstring), so "does a
# funscript already exist, should it be replaced" is the concern of
# whatever actually writes the result (the "Funscript Scene Trigger"
# plugin's own backend script), not this module.

# ----------------- Mode Settings -----------------

POV_MODE = False
BALANCE_GLOBAL = True

# ----------------- Multi-Axis Settings -----------------

MULTI_AXIS = False
MULTI_AXIS_INTENSITY = 0.5   # 0.0-1.0 (was a 0-10 UI slider upstream)
RANDOM_SPEED = 0.3           # 0.0-1.0 (was a 0-10 UI slider upstream)
AUTO_HOME_DELAY = 1.0        # seconds
AUTO_HOME_DURATION = 1.0     # seconds
SMART_LIMIT = True

# ----------------- Marker Settings -----------------

ADD_MARKER = True
