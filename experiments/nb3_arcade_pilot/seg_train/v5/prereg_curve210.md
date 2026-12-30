# Does adding more of Robert's images help? Performance versus number of images, 210 images (written 2026-12-23 08:31 ET, before any batch 3 label was exported or scored)
Robert 2026-12-23: "correct and prove that adding more data helps, and create like a performance versus number of data chart".
Images: the 110 of prereg_own_curve.md plus batch 3 (100). 5 folds by patient, balanced over the batches. From each training part 0, 21, 42, 84 or all 168 images, nested, seeds 0-2. Recipe unchanged (start A3, 400 steps, 4 of 8 images per batch are Robert's), so only the number of images changes.
Score on left-out images: share of pixels with the right name, all vessels and side branches, on vessel that every arm draws; bootstrap by patient 5,000.
"More data helps" is confirmed only if both hold for all vessels: 168 minus 84 has a 95% interval above 0, and the slope per doubling from 21 to 168 has a 95% interval above 0. The same two checks are reported for side branches. If one fails, say so.
This is a new test on 100 more images; the first curve (44 to about 88 images) is not reused as evidence.
Also shown: ARCADE VAL Dice per size (outside data), each segment, and the 30 blind-read frames alone.
Limits: batch 3 and batch 2 were corrected from names40_A3 pre-fills, so part of a gain there can be likeness to the pre-fill; the blind-read frames (not pre-filled by it) are the check. One reader. Nothing here shows that DeepCORO itself improves.
Figure: x axis = number of images, with model version, date and number of training images in the title.
