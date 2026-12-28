# ARCADE test set, masks only (written 2026-12-28 14:39 ET, before scoring)
Robert, 2026-12-28: "run it on arcade". The 200 ARCADE validation images picked the training round of the refitted mask part, so the 300 public ARCADE test images are the cleaner check.
Models: production v19.2, merged A with old masks, merged A with new masks, v24. Same loader, size and score as mask_compare_v1; loader checked on validation first. Read-out: Dice of 17 segments, distal, branches, new minus old masks, paired image bootstrap 2,000.
Nothing is chosen or refitted from it. Not the DeepCORO study test set, which stays unread. Mask networks of this project, including the line of the new masks' teacher, were compared on ARCADE test before, so it is not an untouched set.
