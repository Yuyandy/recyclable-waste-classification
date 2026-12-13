# Recyclable Waste Classification: speaker script

EE P 596 final presentation. About 6 minutes of talk, then 2 minutes of Q&A.

| Speaker | Slides | Target time | Words | At 150 words/min |
|---|---|---|---|---|
| Yuyan | 1–5 | 3:00 | 447 | 2:59 |
| Mingzhen | 6–10 | 3:10 | 468 | 3:07 |
| **Total** | 10 slides | 6:10 | 915 | 6:06 |

Generated from the speaker notes in `RecyclableWasteClassification_Final.pptx`. To change the wording, edit `deck/slides_content.py`, rebuild the deck, then rerun `python3 deck/export_script.py`.

---

## Slide 1 · Title slide

**Yuyan** · about 15 s · 34 words

Hi everyone, we're Yuyan Ding and Mingzhen Cai. Our project classifies photos of recyclable waste into six classes.

Headline result: a fine-tuned ResNet-18 reaches 93.8% test accuracy, versus 65.1% for the best classical baseline.

---

## Slide 2 · One photo in, one of six recycling classes out

**Yuyan** · about 35 s · 94 words

The task: given one photo of a single item, predict one of six classes: cardboard, glass, metal, paper, plastic or trash.

Why it matters: one wrong item can contaminate a whole recycling batch, and sorting by hand is slow, expensive and unpleasant. A classifier like this could sit in a smart bin, on a sorting line, or in a phone app.

In our proposal feedback, Hariharan pointed out that the HOG + SVM baseline is a good way to check whether deep learning is worth its cost. That question runs through the whole talk.

---

## Slide 3 · TrashNet: 2,527 photos, 6 imbalanced classes

**Yuyan** · about 45 s · 99 words

We used TrashNet: 2,527 phone photos, one object on a white posterboard, in six classes. It's imbalanced: trash has only 137 photos, about 5%, so we use a class-weighted loss and report macro-F1.

Before training we audited the data. Three photos are byte-for-byte identical but filed under two different classes, like this bottle, labelled both glass and metal. We dropped all six copies. We also found six near-identical pairs and kept each pair on the same side of the split, so no test photo has a near-copy in training.

That leaves 2,521 photos, split 70/15/15 and stratified by class.

---

## Slide 4 · ResNet-18 transfer learning vs. two baselines

**Yuyan** · about 45 s · 108 words

Our main model is ResNet-18 pretrained on ImageNet. We replace its 1000-way classifier with a new 512-to-6 layer.

Training has two stages. First, five epochs where only the new head learns and the backbone is frozen; that alone gives 72.8%. Then we unfreeze everything and fine-tune for 25 epochs at a low learning rate, which brings it to 93.8%. We pick the checkpoint by validation macro-F1; the test set is never used for any choice.

We compare against two baselines, a small CNN trained from scratch and HOG features with an SVM, plus three ablations: the same ResNet from scratch, the linear probe alone, and no class weights.

---

## Slide 5 · HOG describes an image by its edge directions

**Yuyan** · about 40 s · 112 words

Jimin asked us to clarify what HOG features are, so here is the pipeline on one bottle.

One: convert to grayscale, 128 by 96. Two: at every pixel, compute the gradient, how strongly and in which direction brightness changes. Three: in each 8-by-8-pixel cell, build a 9-bin histogram of gradient directions; the glyphs show the dominant edges, and you can see the bottle outline. Four: normalise blocks of cells for lighting and stack everything into 5,940 numbers for an RBF-kernel SVM.

The weakness: HOG keeps shape but throws away colour, gloss and transparency, the cues that separate glass, plastic and metal. Adding a colour histogram only moves it from 61.6% to 65.1%.

> *Hand over to Mingzhen.*

---

## Slide 6 · ResNet-18 clears 90% and beats both baselines

**Mingzhen** · about 50 s · 115 words

These are the 378 test photos; CNNs are averaged over three seeds.

Fine-tuned ResNet-18 reaches 93.8% plus or minus 0.6, macro-F1 0.93, above our 90% goal. The small CNN gets 79.0%, the same ResNet-18 from scratch 83.4%, the linear probe 72.8%, and HOG + SVM 61.6 to 65.1%. So pretraining plus fine-tuning makes the difference.

Is it worth the cost? Training takes about 6 minutes on a laptop GPU versus 25 seconds for the SVM. On one CPU thread, ResNet-18 needs 25 ms per photo and HOG + SVM 12 ms, so it is about 2 times slower, but still 40 photos a second. For 29 more points of accuracy, that is clearly worth it.

---

## Slide 7 · Errors: look-alike materials and ‘trash’

**Mingzhen** · about 35 s · 91 words

Where are the remaining errors? Pooling the three seeds, every class except trash has recall of at least 92%. Trash is the weakest at 84%, and gets confused with paper, glass and metal.

The off-diagonal cells are look-alike pairs: clear plastic predicted as glass, metal as glass, and printed cardboard as paper.

HOG + SVM is far behind on every class except paper.

Finally, class weights move trash recall from 78% to 84%, only about one of 21 trash photos, and accuracy is 93.8% versus 93.7%. So the effect is small.

---

## Slide 8 · Grad-CAM: it looks at the object, not the board

**Mingzhen** · about 30 s · 84 words

To check that the model isn't using a shortcut such as the white background, we used Grad-CAM, which highlights the regions that drive a prediction. In the top row, the heat sits on the object itself.

The bottom row shows the most confident mistakes, and many are understandable: a clear plastic bottle called glass, a foil wrapper labelled trash that the model calls metal, a snack wrapper labelled plastic that it calls trash. Several of these are as much label ambiguity as model error.

---

## Slide 9 · On unseen web photos, accuracy falls to 57%

**Mingzhen** · about 45 s · 114 words

Jimin suggested testing on photos from outside our dataset. We used a second public dataset, Kaggle Garbage Classification, and removed every TrashNet copy it contains, leaving 3,929 web photos the models have never seen.

ResNet-18 drops from 93.8% to 57%; always guessing glass would give 39%. Every model without pretraining falls below that: the ResNet from scratch 29%, the small CNN 34%, HOG + colour 15%. So pretraining matters even more on new photos.

Two causes. Kaggle's ‘trash’ means masks and toothbrushes, not wrappers, so trash recall is 4%; without trash, accuracy is 68%. And studio product shots look different from phone photos, so a real sorter needs training photos from its own camera.

---

## Slide 10 · Takeaways and next steps

**Mingzhen** · about 30 s · 64 words

To sum up: fine-tuned ResNet-18 reaches 93.8% accuracy and 0.93 macro-F1, meeting our goal, and ImageNet pretraining is the key ingredient. Its weak spot is new kinds of photos.

Next steps: fine-tune on a mix of datasets, test on our own phone photos of cluttered scenes as Jimin suggested, and agree on a clearer definition of trash.

Thank you, we're happy to take questions.
