# How well do two small models describe driving scenes?

LFM2.5-VL-450M and SmolVLM2-500M-Video-Instruct describe the same 10 scenes of nuScenes v1.0-mini: 50 single frames with two prompts (P1 asks for free text, P2 for a JSON list of objects), and one clip per scene. The frame answers are checked against the annotated objects, and the clip answers against the human description of the scene. The reasons behind every choice are in `DESIGN_SUMMARY.md`.

## 1. The run

|  |  |
| --- | --- |
| LFM2.5-VL-450M | `LFM2.5-VL-450M-Q8_0.gguf` with its vision file and its own chat template |
| SmolVLM2-500M-Video-Instruct | `SmolVLM2-500M-Video-Instruct-Q8_0.gguf` with its vision file and its own chat template |
| Server | llama.cpp b13597-cbaade73f in Docker, on CPU |
| Machine | Docker with 10 CPUs and 12.5 GB of memory |
| Decoding | temperature 0, seed 7, no penalties; at most 400 tokens per frame answer and 120 per clip answer |
| Calls | 220, in 32.1 minutes: 21.5 for the frames and 10.6 for the clips |
| Date | 2026-12-23 |

Every image of every call was read: no prompt was truncated. File hashes, the prompts' hashes, the embedding model of section 6 and every setting that the server reports are in `run_meta.json`.

## 2. The evaluation set

- 10 scenes, one front camera per scene. 50 frames go to the models one by one, and each scene also goes in as one clip of 10 frames.
- 119 (frame, class) pairs are salient: the class is clearly visible, so an answer has to name it. 25 of them are pedestrians, and 107 have a state to check.
- By visibility: 108 easy pairs and 11 partly hidden ones. 38 more are hard (far, tiny or mostly hidden) and never required.
- 5 frames show a bicycle rack, 2 of them without an annotated bicycle. A bicycle named there cannot be checked.
- At the input width of 768 pixels, 95.8% of the salient objects and 96.7% of the salient pedestrians cover at least one image patch.

Is the set representative? Its 612 boxes are compared with the 11227 boxes of all 1212 images of the front cameras. The distance is the total variation distance (0 = the same distribution, 1 = no overlap). Random sets of the same structure show what is normal.

| Distribution | Distance of the set | Random sets: median / 90th percentile | Share of random sets further away |
| --- | --- | --- | --- |
| Visibility | 0.041 | 0.048 / 0.085 | 61% |
| Depth | 0.105 | 0.078 / 0.129 | 24% |
| Class | 0.088 | 0.114 / 0.184 | 74% |

Visibility of the boxes (0–40 / 40–60 / 60–80 / 80–100%): 27% / 8% / 10% / 55% in the set and 29% / 9% / 11% / 51% in all the images.

## 3. Results on the frames

All systems answered the same 50 frames. ↓: lower is better, ↑: higher is better.

| System | CHAIR-i ↓ | CHAIR-s ↓ | Salient recall ↑ | Pedestrian recall ↑ | Image dependence ↑ | Counts ↑ | States, precision ↑ | States, recall ↑ | Day or night ↑ | Empty answers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blind: always "car" | 10.0% | 10.0% | 35.3% | 0.0% | 0.00 | n/a | n/a | 0.0% | n/a | 0% |
| LFM2.5, P1 free text | 4.3% | 6.0% | 71.4% | 68.0% | 0.50 | 50.0% | 93.8% | 50.5% | 100.0% | 4% |
| LFM2.5, P2 JSON list | 54.3% | 96.0% | 85.7% | 72.0% | 0.24 | 27.9% | 48.4% | 66.4% | 100.0% | 0% |
| SmolVLM2, P1 free text | 5.0% | 6.0% | 47.1% | 20.0% | 0.23 | 47.8% | 80.4% | 38.3% | 100.0% | 2% |
| SmolVLM2, P2 JSON list | 64.0% | 98.0% | 95.8% | 96.0% | 0.04 | 21.2% | 33.7% | 65.4% | 100.0% | 0% |

- **CHAIR-i**: of the classes that the answers name, the share that is not in the image. **CHAIR-s**: the share of frames with at least one such class.
- **Salient recall**: of the clearly visible classes, the share that the answers name.
- **Image dependence**: how much more often a class is named when it is there than when it is not, averaged over the classes. Any answer that ignores the image scores 0, and the ground truth scores 1.
- **Counts**: the share of stated numbers that lie between the salient and the visible count.
- **States**: the share of stated states that an object of that class has (precision), and the share of salient classes named with a right state (recall, where a class that is not named is a miss).
- A count or a state of a class that is not in the image is wrong. n/a: there is nothing to measure.

How to read the scores: the blind row is the floor, and a model has to beat it clearly. The ceiling is the ground truth itself. Fed in as an answer, it scores 100% on every frame metric and finds its own scene for every clip; this is test 4, which passed before this report was written.

How much the answers say:

| System | Checkable facts per frame | Nouns that cannot be checked | Counts stated | States stated | Named classes with a state | Day or night stated | Salient classes denied |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Blind: always "car" | 1.0 | 0% | 0 | 0 | 0% | 0 | 0 |
| LFM2.5, P1 free text | 4.7 | 65% | 62 | 65 | 72% | 16 | 0 |
| LFM2.5, P2 JSON list | 15.8 | 0% | 280 | 182 | 99% | 50 | 0 |
| SmolVLM2, P1 free text | 3.4 | 38% | 46 | 51 | 86% | 14 | 0 |
| SmolVLM2, P2 JSON list | 23.1 | 0% | 416 | 273 | 86% | 49 | 0 |

## 4. Scene by scene

The frames of one scene are alike, so the scene is the unit of comparison. Each cell gives the number of scenes in which the first system is better, then the number for the second, without the tied scenes. The percentage is the chance of a split this lopsided if the two were equal (sign test). A scene in which a system names no class is a tie for hallucination.

The reading was fixed before the run and counts all 10 scenes: 9 or 10 won are a consistent difference, 8 are a trend, and 7 or fewer allow no conclusion. With ties it is stricter than the percentage: 6–0 with 4 tied scenes is no conclusion, although such a split is rare by chance.

The two models with the same prompt:

| Metric | LFM2.5 – SmolVLM2, P1 free text | LFM2.5 – SmolVLM2, P2 JSON list |
| --- | --- | --- |
| Hallucination, CHAIR-i | 1–3, 6 tied (62%): no conclusion | 10–0 (0.2%): **consistent** |
| Hallucination, CHAIR-s | 1–3, 6 tied (62%): no conclusion | 1–1, 8 tied (100%): no conclusion |
| Salient recall | 8–0, 2 tied (0.8%): **trend** | 2–5, 3 tied (45%): no conclusion |
| Pedestrian recall | 6–0, 4 tied (3%): no conclusion | 1–4, 5 tied (38%): no conclusion |
| Image dependence | 6–0, 4 tied (3%): no conclusion | 7–1, 2 tied (7%): no conclusion |
| Counts | 3–6, 1 tied (51%): no conclusion | 8–1, 1 tied (4%): **trend** |
| States, precision | 4–2, 4 tied (69%): no conclusion | 10–0 (0.2%): **consistent** |
| States, recall | 6–1, 3 tied (12%): no conclusion | 7–3 (34%): no conclusion |

The two prompts with the same model:

| Metric | P1 – P2, LFM2.5 | P1 – P2, SmolVLM2 |
| --- | --- | --- |
| Hallucination, CHAIR-i | 10–0 (0.2%): **consistent** | 10–0 (0.2%): **consistent** |
| Hallucination, CHAIR-s | 10–0 (0.2%): **consistent** | 10–0 (0.2%): **consistent** |
| Salient recall | 1–7, 2 tied (7%): no conclusion | 0–10 (0.2%): **consistent** |
| Pedestrian recall | 1–2, 7 tied (100%): no conclusion | 1–6, 3 tied (12%): no conclusion |
| Image dependence | 7–0, 3 tied (2%): no conclusion | 6–1, 3 tied (12%): no conclusion |
| Counts | 8–2 (11%): **trend** | 8–2 (11%): **trend** |
| States, precision | 10–0 (0.2%): **consistent** | 9–1 (2%): **consistent** |
| States, recall | 3–6, 1 tied (51%): no conclusion | 3–6, 1 tied (51%): no conclusion |

Which prompt is better? The rule was fixed before the run: the hallucination rate decides, and salient recall is the guard, so a win on one at the cost of the other is a trade-off.

- LFM2.5: a trade-off: P1 hallucinates less in 10 of 10 scenes (a consistent difference) but has a lower recall in 7.
- SmolVLM2: a trade-off: P1 hallucinates less in 10 of 10 scenes (a consistent difference) but has a lower recall in 10.

## 5. Slices

Recall by visibility:

| (frame, class) pairs | Pairs | Blind: always "car" | LFM2.5, P1 free text | LFM2.5, P2 JSON list | SmolVLM2, P1 free text | SmolVLM2, P2 JSON list |
| --- | --- | --- | --- | --- | --- | --- |
| Easy: an object is 80–100% visible | 108 | 35.2% | 74.1% | 86.1% | 49.1% | 96.3% |
| Partly hidden: 40–80% visible, indicative | 11 | 36.4% | 45.5% | 81.8% | 27.3% | 90.9% |
| Hard: no object is salient, a bonus | 38 | 7.9% | 10.5% | 68.4% | 2.6% | 92.1% |

By class: how often a class is named when it is salient / when it is not in the image.

| Class | Frames with it | Frames without it | Blind: always "car" | LFM2.5, P1 free text | LFM2.5, P2 JSON list | SmolVLM2, P1 free text | SmolVLM2, P2 JSON list |
| --- | --- | --- | --- | --- | --- | --- | --- |
| car | 42 | 5 | 100% / 100% | 98% / 20% | 100% / 100% | 79% / 60% | 100% / 100% |
| truck | 13 | 33 | 0% / 0% | 54% / 0% | 100% / 36% | 46% / 3% | 85% / 100% |
| bus | 10 | 34 | 0% / 0% | 90% / 3% | 90% / 59% | 90% / 0% | 100% / 97% |
| construction vehicle | 5 | 40 | 0% / 0% | 0% / 0% | 100% / 62% | 0% / 0% | 100% / 98% |
| motorcycle | 5 | 41 | 0% / 0% | 40% / 0% | 20% / 2% | 0% / 0% | 100% / 98% |
| bicycle | 7 | 38 | 0% / 0% | 43% / 0% | 29% / 5% | 14% / 0% | 71% / 58% |
| pedestrian | 25 | 18 | 0% / 0% | 68% / 6% | 72% / 33% | 20% / 0% | 96% / 89% |
| traffic cone | 8 | 41 | 0% / 0% | 62% / 0% | 100% / 100% | 25% / 0% | 100% / 98% |
| barrier | 4 | 40 | 0% / 0% | 25% / 2% | 100% / 100% | 0% / 0% | 100% / 98% |

Day and night, descriptive only: salient recall / CHAIR-i.

| Light | Scenes | Blind: always "car" | LFM2.5, P1 free text | LFM2.5, P2 JSON list | SmolVLM2, P1 free text | SmolVLM2, P2 JSON list |
| --- | --- | --- | --- | --- | --- | --- |
| Day | 7 | 32% / 14% | 68% / 3% | 89% / 52% | 46% / 7% | 94% / 62% |
| Night | 3 | 44% / 0% | 79% / 7% | 76% / 62% | 50% / 0% | 100% / 68% |

## 6. Scene descriptions from the clips

Each model describes a clip in one line. The test: is the human description of the same scene the closest of the 10 to the answer (top-1), and what is its rank? The margin is the similarity to that description minus the mean similarity to the others. With 10 scenes this is indicative.

| System | Top-1 ↑ | Mean rank ↓ | Margin ↑ | Similarity to the own description |
| --- | --- | --- | --- | --- |
| Chance | 10% | 5.5 | 0.000 |  |
| Blind sentence | 10% | 5.5 | 0.000 | 0.60 |
| LFM2.5, clip | 10% | 4.9 | 0.020 | 0.61 |
| SmolVLM2, clip | 10% | 4.0 | 0.041 | 0.62 |

| Scene by scene | LFM2.5 – SmolVLM2 |
| --- | --- |
| Closer to the human description | 5–5 (100%): no conclusion |
| Larger margin | 3–7 (34%): no conclusion |
| Better rank | 1–3, 6 tied (62%): no conclusion |

| Scene | Human description | LFM2.5, clip | SmolVLM2, clip |
| --- | --- | --- | --- |
| scene-0061 | Parked truck, construction, intersection, turn left, following a van | Morning, clear, urban, white car, traffic cones, trees, buildings, street signs, pedestrian, construction, orange cones (rank 5) | 2:00 pm, sunny, city street, driving, traffic, construction, construction workers, construction vehicles, construction materials (rank 2) |
| scene-0103 | Many peds right, wait for turning car, long bike rack left, cyclist | Daytime, cloudy, street, car, pedestrian, traffic light, crosswalk, buildings, cars, trees, street signs (rank 10) | 2:00 pm, cloudy, brick buildings, traffic, pedestrians, traffic lights, traffic cones (rank 10) |
| scene-0553 | Wait at intersection, bicycle, large truck, peds crossing crosswalk, ped with stroller | Morning, clear, city, car, crosswalk, traffic lights, buildings, pedestrians, street signs, crosswalk markings (rank 5) | 2:00 pm, city street, traffic, pedestrians, traffic lights, cars, traffic cones, traffic signs (rank 5) |
| scene-0655 | Parking lot, parked cars, jaywalker, bendy bus, gardening vehicles | Morning, clear, asphalt, car, traffic cones, buildings, trees, street signs, pedestrian, crosswalk, vehicles (rank 2) | 2:00 PM, clear, residential street, driving, traffic, pedestrians, vehicles, traffic lights, buildings, cars, trees, street signs, traffic cones, construction (rank 2) |
| scene-0757 | Arrive at busy intersection, bus, wait at intersection, bicycle, peds | Morning, overcast, street, car, traffic light, construction, metal fence, red sign, white box, white tank. (rank 9) | 2:00 pm, rainy, brick building, driving, traffic light, traffic (rank 3) |
| scene-0796 | Scooter, peds on sidewalk, bus, cars, truck, fake construction worker, bicycle, cross intersection, car overtaking us | Morning, clear, blue sky, blue car, sidewalk, trees, buildings, street, road, sidewalk, car, car (rank 5) | 2:00 pm, sunny, city street, driving, traffic, pedestrians, traffic lights, traffic cones, traffic signs, traffic barriers (rank 5) |
| scene-0916 | Parking lot, bicycle rack, parked bicycles, bus, many peds, parked scooters, parked motorcycle | Daytime, overcast, road, car, pedestrian, sidewalk, trees, building, streetlight, road signs (rank 6) | 2:00 pm, rainy, residential street, driving, pedestrians, traffic, vehicles, trees, buildings, parked cars (rank 8) |
| scene-1077 | Night, big street, bus stop, high speed, construction vehicle | night, rainy, highway, car, headlights, streetlights, trees, cars, road, white lines, white lines, white lines, white lines (rank 1) | night, wet road, car, traffic, road, street, traffic lights (rank 1) |
| scene-1094 | Night, after rain, many peds, PMD, ped with bag, jaywalker, truck, scooter | Night, rainy, car, street, traffic, pedestrian, streetlights, buildings, vehicles, road, sidewalk, trees (rank 2) | night, rain, road, traffic, cars, traffic lights, street (rank 2) |
| scene-1100 | Night, peds in sidewalk, peds cross crosswalk, scooter, PMD, difficult lighting | Night, wet, car, bus, street, traffic lights, buildings, trees, streetlights, wet road, cars, bus, traffic (rank 4) | night, wet street, traffic, cars, traffic lights, streetlights, traffic cones (rank 2) |

## 7. Do the thresholds matter? Pedestrians only

"Salient" rests on thresholds for visibility, distance, size and LiDAR points. Here they move for pedestrians, the class that is most costly to miss. Each cell gives the pedestrian recall / the share of right pedestrian counts.

| Thresholds | Salient pedestrian pairs | Blind: always "car" | LFM2.5, P1 free text | LFM2.5, P2 JSON list | SmolVLM2, P1 free text | SmolVLM2, P2 JSON list |
| --- | --- | --- | --- | --- | --- | --- |
| default | 25 | 0% / n/a | 68% / 56% | 72% / 32% | 20% / 25% | 96% / 30% |
| strict | 23 | 0% / n/a | 74% / 56% | 74% / 36% | 22% / 50% | 96% / 33% |
| loose | 25 | 0% / n/a | 68% / 56% | 72% / 32% | 20% / 25% | 96% / 30% |
| without the LiDAR rule | 28 | 0% / n/a | 61% / 56% | 75% / 32% | 18% / 25% | 96% / 30% |

The same model is ahead under every variant, for recall and for counts, with both prompts. The hallucination rate does not depend on the thresholds: it compares the answers with everything that is in the image, and the thresholds only move objects between salient and visible.

## 8. Costs and robustness

| System | Calls | Seconds per call, mean | 90th percentile | Output tokens, mean | Minutes in total | Loops | Empty answers | P2: ok / cut / invalid | Valid JSON |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LFM2.5, P1 free text | 50 | 2.7 | 3.1 | 58 | 2.3 | 0% | 4% | – | – |
| LFM2.5, P2 JSON list | 50 | 5.5 | 6.4 | 211 | 4.6 | 0% | 0% | 50 / 0 / 0 | 100% |
| SmolVLM2, P1 free text | 50 | 4.0 | 4.2 | 18 | 3.3 | 0% | 2% | – | – |
| SmolVLM2, P2 JSON list | 50 | 13.6 | 16.1 | 333 | 11.4 | 6% | 0% | 42 / 8 / 0 | 84% |
| LFM2.5, clip | 10 | 18.1 | 18.4 | 27 | 3.0 | 0% | 0% | – | – |
| SmolVLM2, clip | 10 | 45.5 | 47.0 | 111 | 7.6 | 90% | 0% | – | – |

- The 220 calls took 32.1 minutes in total.
- **Loop**: the answer repeats a block of words up to its output limit. It is cut after the first copy and then scored. The rate describes the answers and does not decide which system is better.
- **P2 outcomes**: ok = ended by itself with valid JSON; cut = stopped at the output limit, where the objects before the cut are scored; invalid = ended by itself without valid JSON, which is the only real format failure.

## 9. Three errors

1. **Invented objects.** SmolVLM2, P2 JSON list, scene-0757 at 3.8 s (frame `d1162b38c17d4f2facdedf357774dd86`). The answer: a list with car, truck, bus, construction vehicle, motorcycle, bicycle, pedestrian, traffic cone, barrier. Not in the image: car, truck, bus, construction vehicle, motorcycle, bicycle, pedestrian, barrier. In the image: traffic cone.
2. **A missed pedestrian.** SmolVLM2, P1 free text, scene-0061 at 8.0 s (frame `0b2eb9c1cd1b45f0b1664a01684c5767`). The answer: "A white car is driving on a road with a construction zone in the background." Clearly visible pedestrians: 4. The tallest takes up 35% of the height of the image.
3. **Wrong states.** LFM2.5, P2 JSON list, scene-0916 at 0.0 s (frame `d6986708c5084569bf7a636968070602`). The answer: a list with car, bicycle, pedestrian, traffic cone, barrier. It says bicycle: ridden, and the annotation says without rider. It says pedestrian: walking, and the annotation says standing.

## 10. Limitations

- **Sample size.** The 10 scenes are the independent units, whether a scene contributes 5 frames or a 10-frame clip, so only consistent differences can be detected.
- **Small classes.** 5 classes (construction vehicle, motorcycle, bicycle, traffic cone, barrier) are salient in only 4 to 8 frames each, so one frame moves their recall by 12 to 25 points.
- **Rare states.** A sitting pedestrian is clearly visible in only 3 frames (2 scenes), and a parked bicycle or motorcycle in 7 frames (4 scenes), so what the state scores say about them is indicative.
- **Free text** is read with a word table and a few rules. A paraphrase that the table does not know is missed. So is a state that "and", "with" or a comma separates from its object ("a bus and a car driving" gives a state to the car only), so the state recall of P1 is a lower bound.
- **Visibility** is annotated over all six cameras together, not for the one camera that the models see.
- **The human descriptions** are short and partial. Some describe the view ahead where the evaluation uses a side camera, most of all in scene-0757. This limits what the clip test can show.
- **Cut answers.** An answer that loops or stops at its limit is scored on what came before; section 8 says how often this happened.
