"""Uniform 25-class scheme (Robert 2026-12-12 "make it uniform"): the 25 ARCADE / SYNTAX segment categories (= production
deepcoro/models.py classes 1-25, index = ARCADE category id), each with a colour from the uniform RGB grid {0,128,255}^3
(26 non-black points; mid-grey (128,128,128) unused). Nearest-palette decode; minimum pairwise distance 128."""
import itertools
CATS = [(1, "1", "proximal right coronary artery"), (2, "2", "mid right coronary artery"), (3, "3", "distal right coronary artery"),
        (4, "4", "right posterior descending artery"), (5, "5", "left main"), (6, "6", "proximal left anterior descending"),
        (7, "7", "mid left anterior descending"), (8, "8", "apical (distal) left anterior descending"), (9, "9", "first diagonal"),
        (10, "9a", "first diagonal a (additional first diagonal)"), (11, "10", "second diagonal"), (12, "10a", "second diagonal a"),
        (13, "11", "proximal circumflex"), (14, "12", "intermediate / anterolateral branch"), (15, "12a", "first obtuse marginal"),
        (16, "13", "distal circumflex"), (17, "14", "left posterolateral branch"), (18, "14a", "left posterolateral branch a"),
        (19, "15", "left posterior descending artery"), (20, "16", "right posterolateral branch from the RCA"),
        (21, "16a", "posterolateral branch a"), (22, "16b", "posterolateral branch b"), (23, "16c", "posterolateral branch c"),
        (24, "12b", "second obtuse marginal"), (25, "14b", "left posterolateral branch b")]
GRID = [c for c in itertools.product((0, 128, 255), repeat=3) if c not in ((0, 0, 0), (128, 128, 128))]
PAL = {cid: GRID[i] for i, (cid, _, _) in enumerate(CATS)}
PROMPT = ("This is an X-ray coronary angiogram frame. Produce a colour segmentation map of the coronary artery segments using the SYNTAX "
          "score segment definitions, same size and alignment as the input, black (0,0,0) background, flat colours, no shading, no text, "
          "no outlines. Colour each visible segment with exactly its colour: "
          + "; ".join(f"segment {n} {d} = RGB{PAL[cid]}" for cid, n, d in CATS)
          + ". Leave catheters, wires, ribs, the spine and any non-coronary structure black.")

# View-aware prompt (Robert 2026-12-12: failures are LAD / LCx inversions because the model does not know the view; put the view in the
# prompt with his orientation rules). view = MHI view_class (e.g. "RAO Caudal"), angles = (primary, secondary) in degrees if known.
VIEW_RULES = ("Orientation rules for the left coronary system: in CRANIAL projections the LAD runs diagonally down across the heart "
              "toward the apex and the circumflex runs to the top right of the image; in CAUDAL projections the LAD is at the top of the "
              "image and the circumflex is at the bottom. Do not swap the LAD and the circumflex.")
def prompt_for(view=None, angles=None):
    v = ""
    if view:
        v = f"This frame is a {view} projection"
        if angles is not None and all(a == a for a in angles):
            v += f" (primary angle {angles[0]:+.0f} degrees, secondary angle {angles[1]:+.0f} degrees; positive secondary = cranial)"
        v += ". "
    return v + VIEW_RULES + " " + PROMPT
