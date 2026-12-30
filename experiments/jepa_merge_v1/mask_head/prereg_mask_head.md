# New masks as a second output of merged model A (written 2026-12-28 13:05 ET, before any fit)
Robert, 2026-12-28: "Can we keep them v24 masks in model A the masks are clearly better".
- The locked merged model A is not changed. Its own mask decoder (= v19.2's) keeps placing the crops, so every reading (stenosis, FFR / iFR, CTO, calcification, thrombus, blocked artery) stays identical and the running test read stays valid.
- A second mask decoder is added for the masks shown or exported. Same recipe, images and teacher masks as v24's (9,590 training images, longW: branch weight 3, 30 epochs, lr 1e-4, seed as in train_w.py); only the encoder tokens are recomputed with merged model A's encoder. Encoder frozen.
- Accepted if, against merged model A's own masks on ARCADE validation (200): 17-segment and branch Dice both higher with 95% intervals above 0, and distal Dice not lower than -.02; and on the 70 MHI frames corrected by Robert the share of right names is not lower than -.01.
- Also shown: v24's own masks, and v24's decoder put on merged model A's encoder without refitting.
- Limits: ARCADE validation also picks the epoch and has been used before; the teacher had seen the 70 MHI frames; left posterolateral not measured. ARCADE test not read. Using the new masks for the crops would change the readings and is not part of this.
