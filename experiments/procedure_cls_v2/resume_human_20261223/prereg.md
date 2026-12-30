# Quick test: do the unused human labels improve the procedure and view classifier? (written 2026-12-23 before any fit)
Asked by Robert 2026-12-23: resume the view classifier with the additional examples, see if it is worth it; IVUS and OCT merged into one output under device.
- Start: classifier v2 (NAS DeepCORO_ProcedureView_JEPA/v2/best.pt). Same losses and augmentation; last 6 encoder blocks + heads; lr = half of stage C.
- New labels: (a) deepcoro-procedure-phase-v1 TRAIN batch, first human read (phase, structure, contrast, old stent); (b) IVUS/OCT finder project
  (imaging catheter = oct, ivus, imaging_uncertain; no = other_device, none; not_interpretable dropped). Patients or studies in the classifier's val/test, or in the 567 human test, are removed.
- New heads: `imaging` (IVUS or OCT catheter, yes/no) and `old_stent` (yes/no). Trained only where a human label exists.
- Arms: BASE = v2 untouched. CTL = resume on 6,000 random videos of v2's own training set. NEW = the same 6,000 videos, order and steps, plus human labels repeated 3x.
- Read-out: 5 folds by study; every human-labelled video is scored by a model that did not train on its study. CTL is one run. The 567 human test videos are NOT read. No-harm check on 3,000 random videos of v2's validation split.
- Worth it (phase): NEW minus CTL on held-out human labels: phase accuracy (3 classes) >= +.020 with a 95% interval (bootstrap by study) above 0, and validation phase balanced accuracy, structure and
  contrast not worse than CTL by more than .005.
- Worth it (imaging): held-out AUROC >= .90 AND recall >= .80 at a false-call rate of 5% among other-device runs. IVUS alone cannot be judged (1 example); say so.
- old_stent: descriptive (v2 .59 on the human test via the stent head).
- Caveat fixed in advance: part of the phase labels were pre-filled by an earlier build of this classifier, which favours BASE and CTL; reported separately for labels made before and after 2026-12-18 12:00 ET.
- Limits: GPU 1 or 3, <= 14 GB, <= 8 loader workers. Never GPU 0 or 2.

Added before any fit (label counts seen, no result seen):
- Videos of the classifier's TEST patients: not used at all. Videos of its VAL patients and videos whose patient cannot be identified: scored, never trained on.
- Batches: 8 replay videos in both arms; NEW adds 2 human-labelled videos to each batch, so both arms take the same steps on the same replay videos.
- Imaging read-out: other-device runs are the negatives for recall at 5% false calls; AUROC against other-device + none.
- Counts after matching patients (no result seen): most labels belong to patients of the classifier's automatic-label test split. Those stay out of the main NEW arm, but a second arm ALL trains on them too
  (never on patients of the 567 human test). ALL answers "would it help if we redrew the automatic split"; same rule, reported next to NEW. Held-out scoring uses every non-dropped human-labelled video.
- Correction before any fit: the first matching treated missing patient IDs ("nan") as one patient and dropped far too many labels. Fixed; counts are in build output.
- Before any fit: the ALL arm is dropped. With the corrected patient matching it would add only 14 phase labels, and as coded it would also have trained on validation patients.
- Usable counts: NEW trains on 189 phase labels and 549 imaging labels (about 4/5 of them per fold); scored on 312 and 734. 72 phase videos without a patient ID are scored only.
