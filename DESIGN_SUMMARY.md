# Design notes

**Evaluating a VLM for driving-scene description on nuScenes v1.0-mini** · Maor Nave · December 2026

These notes explain how I scoped the evaluation and why I made each decision. The numbers come from analyses I ran
on the local copy of nuScenes v1.0-mini before writing the pipeline; sections 11 and 13 also quote the final run.

## The starting point

The mini split has 10 scenes of about 20 seconds, 404 annotated keyframes (39–41 per scene) with six cameras each,
and about 18,500 3D boxes with attributes. The only human text is one tag-style line per scene, such as "Parked truck,
construction, intersection, turn left, following a van". So there is no reference text per frame, but there is a very
rich ground truth per frame in the annotations. Two more facts shaped the design. A car is present in 98% of
front-camera frames, so a model that always says "car" looks good on naive metrics. And with only 10 scenes, frames
from the same scene are strongly correlated, so the scene, not the frame, is the real unit of evidence.

## 1. A derived evaluation set

One build step reads nuScenes through the official devkit and writes a small, flat folder: the selected images
resized for the models, one record per frame with its ground truth, one record per visible object with its raw facts,
one record per scene, and a manifest with the selection rule, the thresholds and the row counts. Everything downstream
reads only this folder. This keeps the nuScenes schema in one module, guarantees that each model is scored on exactly
what it saw, and lets me change thresholds without reading 5 GB of data again.

## 2. Which frames and which camera

For every scene I use one camera, chosen among the three front cameras, which share the same lens. The rule picks the
camera that shows the most distinct salient object classes over the 10 frames of each scene, then the one with the most
class-by-visibility combinations, and falls back to CAM_FRONT. I left out the rear cameras because the human description
of each scene is written from the front view, and the clip path is scored against that description, so each scene is
evaluated on the view its writer described. CAM_BACK would also win the coverage rule by its wider lens rather than by
its content. The rule kept CAM_FRONT for six scenes and moved four to a side camera, which raised coverage from 48 to 53
(scene, class) pairs; switching cameras frame by frame would not add more.

For the scene description I take a clip of 10 keyframes per scene, about 2 seconds apart, and for the per-frame checks
every second one of them: 5 frames per scene, about 4 seconds apart, 50 in all. Frames of one scene are correlated
(median ICC 0.24), so 50 frames are worth about 25 independent ones, 100 would be worth about 32, and no number of
frames could pass about 42; the comparisons count scenes, and there are 10 either way. The 10-frame clip already
contains 53 of the 55 (scene, class) pairs of the full clip, and small open models often stop gaining beyond 16–24
frames. One limitation, accepted in advance as part of the trade-off between the fact check and the clip path: the
camera with the best coverage is not always the one the human description talks about. The camera is chosen to give the
fact check the most objects, and only the clip path pays for it. Scene-0757 is the clear case, and I report it per
scene.

## 3. A standing representativeness check

I could also have chosen the frames by how different they look from each other (see "What I would add with more time"),
but I decided in advance not to: the evaluation is scored against the annotated objects, and evenly spaced frames use
them as they come, without favoring frames only because they look different. So for this assignment I took evenly spaced
frames, and I check statistically that they are not an unusually easy or hard slice of the data. Every build compares
the set's distributions of visibility, depth and class with the pool of all front-camera keyframes, using total
variation distance, and against 300 random draws with the same structure (one camera and 5 frames per scene). On the
clip frames, from which the 50 frames are taken, the visibility mix (28% / 8% / 10% / 54% across the four visibility
bins) is closer to the pool than 74% of the random draws, and close to the whole database (30% / 9% / 11% / 51%); the
build reports the same check for the 50 frames. Depth leans slightly far, because CAM_FRONT looks down the road, but it
stays inside the random range. Recall is also broken down by visibility rather than filtered: easy, partly hidden and
hard cases are reported separately.

## 4. Ground truth in three tiers

nuScenes annotates objects that nobody could see in the image, so a single present-or-absent label would punish the
model unfairly. Each object in each frame is salient (in the image, at least 40% visible, within 50 m, at least 30 px
tall, with LiDAR support), visible (in the image but not salient) or absent. Missing a salient class is an omission,
mentioning an absent class is a hallucination, and the visible tier is neutral. A count is correct if it falls between
the salient and the visible count. Because the raw facts are kept, the tiers can be recomputed with stricter or looser
thresholds to check that the conclusions do not depend on them. I run this sensitivity analysis on pedestrians, to
show what it does on the class that is most costly to miss: pedestrians are the most vulnerable road users, with
nothing around them to protect them in traffic. The hallucination rate cannot change with these thresholds, because
it compares mentions with what is in the image; recall and counts can. A full system should run the same analysis
for every class.

## 5. Matching text to the taxonomy

A phrase like "a cyclist next to a van" has to map to the right classes. I built a small synonym table from the
category definitions in the dataset itself: a scooter can be a motorcycle or a person on a kick scooter, a cyclist is
a bicycle rather than an extra pedestrian, a van can be a car or a truck, and fences, cranes and traffic lights are
unverifiable rather than wrong. A word with two possible classes is correct if either of them is in the image. Bicycles seen at
a bike rack are unverifiable too: nuScenes puts racked bikes inside the rack's box, which also covers empty racks, so
the annotation cannot say whether bikes are there. Negated mentions such as "no pedestrians" do not count.

## 6. People as one class

The seven pedestrian subtypes are merged into one class. Even on all the clip frames they are too rare to measure apart
(155 salient adults against 7 construction workers, 2 personal-mobility riders and 1 child), and missing a person
matters more than naming the subtype. Pedestrian recall is reported as a headline number.

## 7. Level 1: is each object there?

For every frame I compare the classes the model mentions with the tiered ground truth. Hallucination is measured with
CHAIR (the share of mentioned classes that are absent, and the share of frames with any hallucination), omission with
salient recall per class, and counts with the share that fall inside the allowed range. I chose fact matching over
text similarity because it is objective, it uses the ground truth the dataset provides, and it names the exact object
that was invented or missed.

I also measure whether the model looks at the image at all. For each class I take the share of frames in which the
model names it when it is there, minus the share in which it names it when it is not in the image (Youden's J),
count a negative value as 0 and average over the classes. An answer that ignores the image scores 0, whatever it
says, and the ground truth scores 1. This catches a failure that the other metrics can hide: a model that lists
almost every class gets a high recall, and one that lists nothing gets no hallucinations. The main results table also
shows the share of empty answers, and a system whose answers are all empty is reported as such, with its hallucination rate
marked as not applicable.

## 8. Level 2: is each object's state right?

nuScenes gives every vehicle, pedestrian and cycle an attribute, so I also check the states the model describes:
parked or in traffic, walking, standing or sitting, ridden or parked. I report how many of the stated states are
right, and how many of the salient objects' states the model got right, where an object it never mentioned also
counts as a miss. Moving and stopped vehicles are merged, because a single image cannot show the difference. Every state appears in at least two scenes of the set; the rarest, a
sitting pedestrian (3 frames), is reported as indicative.

## 9. Scene level: embeddings in a retrieval test

The scene description from the clip is compared with the human line through embeddings, but not as a raw similarity
score: sentence embeddings are weak at negation, and similarity metrics do not track hallucination. Instead I ask
whether a model's description is closer to its own scene's line than to the other nine (top-1 accuracy, mean rank and
margin; chance is 10%), and I run the same test on a generic sentence to see what a description that ignores the
images gets. For the embeddings I compared Qwen3-Embedding 0.6B with BGE-M3 and chose Qwen: it scores higher on the
multilingual MTEB benchmark (64.3 against 59.6, and 76.2 against 74.1 on semantic similarity), and BGE-M3's
distinctive sparse and multi-vector modes are not available through llama.cpp anyway. Because the
test ranks scenes rather than reading raw similarities, the choice matters less than the design.

## 10. Two inference paths

Each frame goes to the model alone, which is the cleanest test of "what is in this picture" and carries the statistics
(200 calls). Each scene also goes in as one 10-image clip, which is the natural input for "describe this scene" (20
calls). All 50 frames run first as one batch and the clips after them; every answer is cached, so a stopped run
resumes where it stopped.

## 11. Two models

I compare `LFM2.5-VL-450M` from Liquid AI with `SmolVLM2-500M-Video-Instruct` from Hugging Face: two free models of
about half a billion parameters, from different families, downloaded as files without registration. The assignment
says that a small VLM is fine and that GPU inference is not needed, so I chose models that run the whole study on a
laptop CPU in well under an hour, which lets a reviewer reproduce every number. Because they are close in size, a
difference between them comes from behavior rather than scale, which makes them a fair test of the evaluation: if it
could not separate them, it would be suspect. In the final run it does separate them, and they fail in different
ways. In free text, SmolVLM2 names fewer of the clearly visible classes than LFM2.5 (47% against 71%). In the JSON
lists, SmolVLM2 names nearly every class on every frame (image-dependence score 0.04), while LFM2.5 follows the image
only in part (0.24): it lists a car, a traffic cone and a barrier on every frame.

## 12. Prompts

For the frame path I compare a free-text prompt with a structured one that returns JSON through a schema the server
enforces as a grammar, with counts and states per class first and a short description last. This tests a real question: a closed
list of classes is easier to score, but it may push the model to report classes it does not see. Free text is turned
into facts with the same taxonomy table, as in CHAIR: a negation cancels a mention, a count is read only from an
explicit number, and a state word next to a mention gives its state. The clip prompt asks for a short tag-style line
like the human ones, with no examples, because examples from the dataset would leak the ground truth and small models
tend to copy them. All prompts were fixed before the evaluation and checked on five development frames outside the
set, for format only. Decoding is greedy and the same for both models, with no repetition penalty: such a penalty
works token by token, and would push a correct repeated value, such as a second "in traffic", towards one not yet
written. Each model uses its official chat template. The rule for naming the better
prompt was also fixed in advance: the
hallucination rate decides, and salient recall is the guard, so a prompt that hallucinates less but loses recall in
most scenes is a trade-off, not a win.

## 13. Docker on CPU

A reviewer only needs Docker: one compose file runs llama.cpp's server, the pipeline and the app. All three models,
the two VLMs and the embedding model, run on llama.cpp, so a difference between the models is never a difference
between runtimes, and every setting is explicit: the model files are pinned by hash, each chat template is a file,
and the sampling settings, output limits and context size are sent with every request and read back from the server.
On a Mac, Docker cannot use the GPU, so inference runs on CPU; an NVIDIA GPU could be passed to the container on
Linux, but I did not implement it. The 220 model calls take about 32 minutes on an Apple M1 Pro CPU, and the README
gives the time of the whole run. The number of tokens processed is checked for every answer, so a
prompt that was cut is caught.

## 14. Input size

Frames are resized from 1600×900 to 768×432 before inference. Both models read images with SigLIP-family encoders
that cut them into 16×16-pixel patches, so an object of at least 16 px is about one patch. On the clip frames, 96% of
the salient objects, and 97% of the salient pedestrians, are still at least 16 px at this size, and 9 of 10 objects
that become too small are in the neutral tier. Each model then turns the frame into its own number of image tokens:
254 for LFM2.5 with its default settings and 200 for SmolVLM2. The annotations themselves are not resized:
the evaluation compares classes, counts and states, and the resize keeps the whole field of view.

## 15. Comparing models and prompts

All systems run on the same frames and are reported side by side in one table. Because the scene is the unit, each
comparison also says in how many of the 10 scenes one system beat the other: 9 or 10 is a consistent difference, 8 is
a trend, and fewer is no conclusion. Two reference points make the scores readable. A blind answer that says "car" for
every frame is the floor (35% salient recall, 10% hallucination and an image-dependence score of 0), and the ground
truth fed in as an answer must score 100%. When a system names no class at all in a scene, its hallucination rate
there is undefined, so the scene counts as a tie for hallucination, and recall and the image-dependence score decide.
Results are sliced by visibility and class, with day and night as a descriptive line, and every system's latency,
output length, loop rate and share of empty answers are reported. With 10 scenes only clear differences can be detected, and the report says
so.

## 16. Storage, app and tests

Results are plain files (JSONL, CSV and a Markdown report), and a snapshot of the final run is committed, so the
report can be read without running anything. A Streamlit app on localhost shows each frame with its ground truth,
runs a model live with the extracted facts flagged, and holds the result dashboards. I wrote five tests where an error
would hurt the evaluation most: the taxonomy rules and free-text extraction, the ground truth against an independent
implementation of the projection, the metrics on hand-computed cases, an end-to-end run with a fake model in which the ground truth must score 100%, and a
smoke check of the pipeline against the real models, which confirms that every image was read and nothing was cut but
does not judge how an answer ends.

## 17. Repetition loops and the outcome of every answer

Small models decoded greedily sometimes fall into a loop, repeating a few words until they reach the output limit. I
treat a loop as a finding, not a crash. An answer is a loop when a block of two or more words repeats back to back
at least three times up to its end and the answer stopped at its limit; both conditions are needed, because a list
can repeat a pattern and still end by itself. The loop is cut after its first copy. In the structured answer the
object list and the time of day come before the description, so they are still scored; in a clip answer the
repeated tags are dropped before the embedding test. The loop rate is reported for every model, prompt and path.
Every structured answer also falls into one of three groups: ended by itself with valid JSON, cut at the limit, or
ended by itself but invalid, and only the last is a format failure.

## Mistakes and how they are caught

The evaluation is built around the mistakes a VLM makes. An invented object shows up as a hallucinated class, a
missed one as an omission in its visibility group, a wrong number as a count outside the allowed range, a wrong state
in the state check, and "daytime" at night in the condition check. Generic text that would fit any scene is caught by
the retrieval test and by the blind baseline. A model that ignores the image scores 0 on the image-dependence score,
an empty answer shows up in the share of empty answers, and a loop in the loop rate. Invalid output is tracked by
the three outcomes of every structured answer, and the taxonomy test is there for my own matching errors.

## What I would add with more time

At scale I would keep the evaluation in Elasticsearch, with Kibana for the dashboards. One index would hold the
ground-truth frames with all their features (scene, camera, time, image path, resolution, scene description, classes,
counts, states and visibility); a second would hold one document per frame, model, prompt and run, with the output,
the extracted facts, every per-frame metric and a copy of the ground-truth fields used for slicing, since
Elasticsearch has no joins; a third would hold the scene-level results. Per-class values would be flattened rather
than nested, because Kibana cannot visualize nested fields, the files would stay the source of truth with fixed
document ids, and the dashboards would be versioned with the code.

I would also add more tests: tier consistency, the evaluation-set contract, a golden frame with hand-checked values,
parsing of broken JSON, and the retrieval metric on synthetic embeddings. Beyond that, I would use the ego vehicle's
own motion from `ego_pose` as an objective reference for tags such as "turn left", run on a GPU, turn my manual review
into a formal audit with an agreement rate, calibrate an LLM judge on that audit, and run the models without the image
to measure language priors directly.

For the data that goes into the models, I would choose frames by their content rather than by time. The full flow: embed
every keyframe of each scene with an image encoder such as CLIP or SigLIP; split the keyframes of each scene into k
groups by how different their embeddings are, where k is the number of frames wanted (10 for the clip); and take one
frame at random from each group, with a fixed seed, so that each distinct moment of the scene appears once. The frame
path would take 5 of the 10 in the same way. The clips would keep their frames in time order, and the clip prompt would
say so instead of giving a fixed interval. Before using the new set, I would run the check of section 3 on it and
compare its coverage of the annotated classes with uniform sampling at the same number of frames.

For loops I would compare other detectors: the share of repeated n-grams in an answer (seq-rep-n) and the compression
ratio that Whisper uses to flag degenerate output. Loops could also be prevented at decoding time with a repetition
penalty or llama.cpp's DRY sampler, at the cost of the distortions described in section 12.
