"""Limits of the v6 tool set (T30, 2026-12-24). They come from ONE person's choices on FOUR photos (H1, styles a and b: every chosen edit was called satisfying), not from a study: provisional, to be redone when more people have answered.
COS_MIN 0.86: just below the lowest identity they accepted (0.867).
DL_CAP 8.5: the heaviest brightening they chose in style b is 8.0, plus the 0.5 the tone tool may miss its target by (first run of T30 with 8.0: the chosen edit was refused at 8.05).
TEX_KEEP_MIN 0.78: the lowest finished picture they accepted in styles a/b has 0.809, but the evening step alone, before brightening, reads 0.800 at the level they chose, so 0.80 left no margin.
Colour limits unchanged."""
CAPS_V6 = dict(DL_CAP=8.5, DA_CAP=1.0, DB_CAP=1.0, TEX_KEEP_MIN=0.78, COS_MIN=0.86)
