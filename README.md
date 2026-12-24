# How well do two small vision-language models describe driving scenes?

This project runs two small vision-language models (VLMs), LFM2.5-VL-450M and SmolVLM2-500M-Video-Instruct, on the 10
scenes of nuScenes v1.0-mini, and measures how good their descriptions are. Everything runs in Docker, on a CPU.

## What it does

1. **Load.** For each scene, one front camera and 10 images about two seconds apart.
2. **Describe.** Each model describes every scene from its 10 images in one line. It also describes 50 single images
   with two prompts: P1 asks for free text, P2 for a JSON list of the objects with a count and a state.
3. **Store.** One JSON entry per scene and model, and one per image, model and prompt.
4. **Evaluate.** The answers on single images are checked against the annotated objects, the scene descriptions against
   the human ones. The result is [results/report.md](results/report.md). The same results can also be browsed in an app,
   where a model can also be asked live; `./run.sh app` starts it (see Getting started).
   [DESIGN_SUMMARY.md](DESIGN_SUMMARY.md), in the root of the repository, explains every decision.

## Getting started

You need Docker and a Bash shell, and nothing else.

```bash
./run.sh all     # download everything, run both models, write results/report.md
./run.sh app     # browse the frames and the results, and ask a model live: http://localhost:8501
./run.sh test    # the tests that need no model
./run.sh stop    # stop the llama.cpp server and the app; the next step that needs the server starts it again
./run.sh clean   # remove what the project created in Docker (asks first); data/ and results/ stay
```

`all` runs the steps `setup`, `data`, `build`, `smoke`, `infer` and `eval` in this order, and each of them also runs
alone. Every answer is stored as soon as it arrives, so a run that was stopped goes on where it stopped.

The llama.cpp server keeps running after a step ends, so that the next step finds it ready. `stop` stops it and the app,
and any step that needs the server starts it again. `clean` removes what the project created in Docker: its containers
and network, the volume with the model files, and the two images (llama.cpp and the Python code). It asks before
removing anything and keeps the dataset, the cached answers and `results/`. After it, start again with `./run.sh setup`,
which downloads the models and the llama.cpp image again.

The results of my run are in `results/`: you can read the report without running anything. To browse them in the app
without running the models, use `./run.sh setup`, `./run.sh data` and `./run.sh build`, then `./run.sh app`.

`data` downloads nuScenes v1.0-mini from its website. If you already have it, or if the download asks for a login, put
it into `data/sets/nuscenes/v1.0-mini/`, so that `data/sets/nuscenes/v1.0-mini/v1.0-mini/scene.json` exists.

**Requirements**

- Docker with at least 6 GB of memory. No GPU is needed.
- About 10 GB of free disk during the setup, and about 5 GB afterwards: the nuScenes archive (4.2 GB, deleted once it
  is unpacked), the unpacked dataset (0.8 GB), the models (1.7 GB), the llama.cpp image (1.2 GB) and the image with
  the Python code (1.4 GB).

**Run time**

`./run.sh all` took about 44 minutes on an Apple M1 Pro with 10 CPU cores and 12.5 GB of memory for Docker, without
the downloads of nuScenes, the models and the llama.cpp image. The 220 model calls of the evaluation took 32 of these
minutes, the smoke test about 6, and installing the Python packages 4.

The time depends on the machine. The smoke test prints an estimate for yours before the long part starts. The server
uses 10 threads; if Docker has another number of cores, `setup` says so, and you should set `server.threads` in
`config.yaml` to that number and run `setup` again. There is no quick mode: every run covers the complete evaluation
set.

## What you get

| File | Content |
|---|---|
| `results/report.md` | The full report |
| `results/predictions/clips.jsonl` | The scene descriptions: one entry per scene and model, next to the human description |
| `results/predictions/frames.jsonl` | The answers on single images, with the facts read from them and a verdict for each |
| `results/tables/*.csv` | Every table of the report |
| `results/run_meta.json` | Model files, prompts and settings with their hashes, and the machine |
| `data/eval_set/` | The evaluation set, built from nuScenes and not in the repository: images, ground truth, manifest |

## How well did the models do?

**In free text, both models rarely invent anything, but they leave a lot out. In a JSON list, more than half of what
they name is not there. Even the combination that follows the images best, LFM2.5 with free text, does not mention the
pedestrians in about a third of the images that clearly show one.** The numbers are from the
[report](results/report.md), on 50 images:

| | Hallucination rate ↓ | Recall ↑ | Pedestrian recall ↑ | Image dependence ↑ | Right counts ↑ | Right states ↑ |
|---|---|---|---|---|---|---|
| Blind: always "car" | 10.0% | 35.3% | 0.0% | 0.00 | n/a | n/a |
| LFM2.5, P1 free text | 4.3% | 71.4% | 68.0% | 0.50 | 50.0% | 93.8% |
| LFM2.5, P2 JSON list | 54.3% | 85.7% | 72.0% | 0.24 | 27.9% | 48.4% |
| SmolVLM2, P1 free text | 5.0% | 47.1% | 20.0% | 0.23 | 47.8% | 80.4% |
| SmolVLM2, P2 JSON list | 64.0% | 95.8% | 96.0% | 0.04 | 21.2% | 33.7% |

- **Hallucination rate**: of the classes that the answers name, the share that is not in the image.
- **Recall**: of the classes that are clearly visible, the share that the answers name.
- **Image dependence**: 0 for any answer that ignores the image, 1 for a perfect one.
- **Blind** is the floor: it says "car" for every image.

What the numbers say:

- **Free text.** Only 4 to 5% of the named classes are not in the image. LFM2.5 names more of what is clearly visible
  than SmolVLM2 in 8 of the 10 scenes, and less in none (a trend).
- **JSON list.** More than half of the listed classes are not in the image. SmolVLM2 lists nearly every class on every
  image. That gives it a recall of 96%, but its image dependence is close to 0, the score of an answer that ignores
  the image. LFM2.5 invents less than SmolVLM2 in all 10 scenes, yet it lists a traffic cone and a barrier on every
  image.
- **Pedestrians**, the class that is most costly to miss. 25 images clearly show one. In free text, LFM2.5 mentions
  them in 17 of these images and SmolVLM2 in 5.
- **Counts and states.** At best half of the counts are right. The states are mostly right in free text and mostly
  wrong in the lists.
- **Scene descriptions.** Both models get day and night right in all 10 scenes, but their descriptions are generic:
  the human description of the right scene comes first for 1 scene in 10, as often as by chance. Its mean rank is 4.9
  for LFM2.5 and 4.0 for SmolVLM2, where chance gives 5.5. SmolVLM2 repeats itself up to the output limit on 9 of the
  10 clips.

## Which prompt is better?

Both prompts were fixed before the run, on five images that are not in the evaluation set. So was the rule: the
hallucination rate decides, and the recall is the guard. A prompt that invents less but loses recall in most scenes is
a trade-off, not a winner.

**The verdict is a trade-off for both models.** The free text (P1) invents less in 10 of 10 scenes. The list (P2)
names more of the clearly visible classes in most scenes: in all 10 for SmolVLM2, and in 7 for LFM2.5, a gain that is
too weak for a conclusion on its own. The image dependence suggests where the extra recall comes from: it falls from
0.50 to 0.24 for LFM2.5 and from 0.23 to 0.04 for SmolVLM2. The lists seem to find more mainly because they name more,
not because the models see more.

## Do the thresholds matter?

"Clearly visible" rests on thresholds for visibility, distance, size and LiDAR points. The sensitivity analysis moves
them and checks whether the conclusions hold. I ran it on pedestrians, to show what it does on the class that is most
costly to miss; a full system would run it for every class.

**The conclusions hold.** With stricter and looser thresholds, and without the LiDAR rule, the pedestrian recall moves
by less than 8 percentage points, and the same model stays ahead with both prompts. The hallucination rate does not
depend on the thresholds at all, because it compares an answer with everything that is in the image.

## How the evaluation works

nuScenes has no reference text for single images, but it annotates every object. So the evaluation reads facts from an
answer (which classes it names, how many, in which state) and checks each one against the annotations. A class that is
clearly visible has to be named, a class that is not in the image must not be named, and everything in between is
neither required nor wrong. Two reference points make the scores readable. The floor is a blind answer that says "car"
for every image, and the ceiling is the ground truth itself, which has to score 100%. A separate score tells whether
an answer depends on the image at all: any fixed answer gets 0. The scene descriptions are compared with the human
ones by meaning, with a small text-embedding model: the human description of the right scene should be closer than
those of the nine other scenes. Models and prompts are compared scene by scene, because the images of one scene are
alike.

[DESIGN_SUMMARY.md](DESIGN_SUMMARY.md) explains every decision. References such as `D9` in the code point to its
numbered sections. The main questions in short:

| Question | Short answer | Sections there |
|---|---|---|
| How do you know that the results are good? | Every fact in an answer is checked against the annotations, and the scores are read between a floor (the blind answer) and a ceiling (the ground truth). | 7, 8, 9, 15 |
| What are the answers compared with? | Single images: the annotated objects, their number and their states. Scenes: the human descriptions. | 4, 5, 9 |
| Which mistakes can a model make, and how are they caught? | Invented or missed objects, wrong counts or states, a wrong time of day, generic text, answers that ignore the image, empty or broken answers, and loops. Each has its own number in the report. | "Mistakes and how they are caught", 17 |
| How do you compare two models, or two prompts? | On the same images, scene by scene. Only a difference that shows in almost every scene counts, and the rule for the better prompt was fixed before the run. | 12, 15 |
| How was the code tested? | With five tests, from the text rules to the real models. | 16 |

**Is the evaluation set representative?** The build compares the objects in its 50 images with those in all 1,212
images of the front cameras. The distance is 0 for the same distribution and 1 for no overlap. All three distances are
normal for random sets with the same structure (300 draws).

| Distribution | Distance of the set | Random sets: median / 90th percentile |
|---|---|---|
| Visibility | 0.041 | 0.048 / 0.085 |
| Depth | 0.105 | 0.078 / 0.129 |
| Class | 0.088 | 0.114 / 0.184 |

## Tests

`./run.sh test` runs tests 1 to 4 in a few seconds. Before `data` and `build` have run, test 2 and one case of test 4
are skipped. Test 5 needs the models and is part of `./run.sh smoke`.

1. **Text to facts**: sentences with known facts, including negations, counts and states.
2. **Ground truth**: the build gives the same cameras, images, objects and counts as an independent implementation
   that I wrote before the pipeline.
3. **Metrics**: cases computed by hand, such as a perfect, an empty and an entirely wrong answer.
4. **End to end** with a fake model: the whole pipeline runs in seconds, and the ground truth, given as an answer,
   scores 100%.
5. **Smoke test** with the real models: every image of a call is read, no prompt is cut, and each answer is stored
   with its timing.

## Assumptions and limitations

**Assumptions**

- **The annotations are right.** What nuScenes annotates is in the image, and a class without a box is not. There are
  two exceptions. A bicycle named at a bicycle rack is not scored, because the annotation does not say whether the
  rack is empty. And naming the person who rides a cycle is no error, although only the cycle has a box.
- **One camera and 10 images describe a scene.** I use the front camera that shows the most classes, and an image
  about every two seconds.
- **"Clearly visible"** means at least 40% visible, at most 50 m away, at least 30 pixels tall in the original image,
  and hit by the LiDAR.
- **Words map to nine classes.** All people are one class. A rider counts as the bicycle or motorcycle, a van as a car
  or a truck, and a scooter as a motorcycle or a pedestrian, because nuScenes counts people on kick scooters as
  pedestrians.
- **It is night** when the human description says so, and day otherwise.

**Limitations**

- **Ten scenes are few.** Only a difference that shows in almost every scene counts as a result.
- **The human descriptions are short and partial**, and some describe another view than the camera I use. The scene
  test is therefore only indicative.
- **Free text is read with a word table and a few rules.** They miss some states in long sentences, so the state
  recall in the report is a little too low for P1.
- **Images are resized** to 768×432 pixels. 96% of the clearly visible objects still cover at least one image patch.

## Licences

- **nuScenes**: CC BY-NC-SA 4.0, for non-commercial use. The repository contains no nuScenes images.
- **LFM2.5-VL-450M**: Liquid AI's LFM license, which does not cover commercial use by companies with a yearly revenue
  of $10 million or more.
- **SmolVLM2-500M-Video-Instruct**: Apache 2.0.
- **Qwen3-Embedding-0.6B**, the text-embedding model that compares the scene descriptions: Apache 2.0.
