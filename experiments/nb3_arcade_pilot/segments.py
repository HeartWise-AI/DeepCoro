"""Arm E: SYNTAX segment map (Robert 2026-12-11: 'actually segments such as prox/mid/distal LCx'). 13 segment classes, one flat colour each.
ARCADE uses SYNTAX numbering: LCx has proximal (11) and distal (13) only (no SYNTAX 'mid LCx'); OM = 12/12a/12b."""
SEGS = {  # name: (SYNTAX ids in ARCADE, RGB, prompt description)
 "prox_rca": ({"1"}, (255, 0, 0), "proximal right coronary artery"),
 "mid_rca": ({"2"}, (255, 128, 0), "mid right coronary artery"),
 "dist_rca": ({"3"}, (128, 0, 0), "distal right coronary artery"),
 "pda": ({"4"}, (255, 0, 255), "right posterior descending artery"),
 "left_main": ({"5"}, (255, 255, 0), "left main"),
 "prox_lad": ({"6"}, (0, 255, 0), "proximal left anterior descending"),
 "mid_lad": ({"7"}, (0, 128, 0), "mid left anterior descending"),
 "dist_lad": ({"8"}, (128, 255, 128), "distal left anterior descending"),
 "d1": ({"9", "9a"}, (0, 255, 255), "first diagonal"),
 "d2": ({"10", "10a"}, (0, 128, 128), "second diagonal"),
 "prox_lcx": ({"11"}, (0, 0, 255), "proximal left circumflex"),
 "om": ({"12", "12a", "12b"}, (128, 128, 255), "obtuse marginal branches"),
 "dist_lcx": ({"13"}, (128, 0, 255), "distal left circumflex"),
}
PROMPT = ("This is an X-ray coronary angiogram frame. Produce a colour segmentation map of the coronary artery segments (SYNTAX score definitions), "
          "same size and alignment as the input, black (0,0,0) background, flat colours, no shading, no text. Use exactly these colours: "
          + "; ".join(f"{d} = RGB{c}" for _, c, d in SEGS.values())
          + ". Leave any other vessel, catheters, ribs and the spine black.")
