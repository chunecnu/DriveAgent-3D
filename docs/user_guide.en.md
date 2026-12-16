# DriveAgent-3D user guide

## Getting started
### Dataset and first frame <!-- start ?dataset=nuscenes&task=fusion -->
How do I open my first annotated frame?

Choose **nuScenes** in the top bar and open **Sensor fusion**. Under **Layers**, select `scene-0003`, start at frame 1 and set the frame count to 1. Enable semantic coloring and ground-truth boxes. Click a camera to enlarge it. Set the count to 5 to compare observations over time.

Choose **中文 / EN** in the header to change language. Open **Settings → Appearance** for light gray or graphite. Both preferences are stored in your browser. Choose **SemanticKITTI** for sequence-based point semantics and instance review.

Click the scene name or sequence above the viewer to expand the frame controls. For sensor fusion use **Layers**. Check **Frame details** for the current selection. To change the chat model, select its name below the input or open **Models → Chat model**. Open **Settings → Layout** to rearrange the workspace. On narrow screens, the toolbar moves above the viewer and chat appears below it.

### Playback, cameras and density <!-- playback -->
How do I inspect a moving object without losing my viewpoint?

nuScenes segmentation and fusion load complete active scans by default regardless of window length. The playback footer shows active and original point counts. Historical context is sampled separately. Choose the lightweight preview for up to 30,000 points per active scan.

Play, pause, step through frame cards or drag the timeline. Use BEV for horizontal position, first person for the driver’s view, or third person to follow the ego vehicle. Drag in the viewer to orbit and use the wheel to zoom. Use a divider to resize the scene or chat. Choose **Scene only** to maximize the viewer and **Side by side** or **Stacked** to restore chat.

In Settings, choose a complete scan to check the actual observations. Aligned earlier sweeps add context. Offline densification can also include later sweeps and can produce trails on moving objects. For multi-scene replay, select scenes in playback order. Separate driving logs use different local reference frames.

### Ask the Agent <!-- agent -->
How can I ask a question about the scene I am looking at?

Pause on the frame you want and specify the class, source and time window. Use a follow-up to change the viewpoint or inspect the same instance. Tool activity shows which data the Agent used. Historical messages keep their original wording.

```text
Highlight pedestrians ahead within 20 m in this frame. How many selected points lie inside annotated pedestrian boxes?
```

### Single-model analysis, replay and bulk export <!-- segmentation-audit ?dataset=semantickitti&task=audit -->

How can I inspect one prediction archive against ground truth and export all matching cases?

1. Select nuScenes, SemanticKITTI or Waymo, open **Segmentation evaluation** and choose a single archive. Use the scope button to select validation, one scene or an inclusive interval of native scans. Private Waymo data requires pairing.
2. **Overview** shows coverage, class metrics and the class with the most missed points. Select a row for the worst scan by missed points. **Breakdown** provides range, direction, height, density, confusion and temporal views.
3. In **Cases → Filters**, select categories and error types, sort and optionally keep only the top case for each identity. Observation criteria apply before forming tracks. Missing scans and scene changes break continuity. Point scores use the entire selected scope.
4. Select a case and choose **Compare** for synchronized GT, predictions and errors. Adjust context in **View**. Rectangle selection includes all depths. Camera overlays require local data and calibrations.
5. **Save case** stores frozen masks locally or for this remote session. In **Acceptance & retest**, select criteria and candidate results. **View changes** marks repaired, new and remaining errors in green, red and purple. Unavailable scans never count as fixes.
6. Use **Export** for all matching cases. CSV, Parquet, Excel and JSON contain full tables. Ask “export PDF” or “export HTML” in Evaluation for an illustrated review. The first page links to the findings, range and density, scan examples and follow-up checks. The current case can be placed first. Hide the cases section to omit scan images. PDF exports include optional deep dives with a linked index of findings, charts, and evidence. Offline HTML adds up to 100 expandable source rows per table. This preview limit does not affect the analysis. Excel offers an illustrated cover and ZIP exports can include report.html. Cases may overlap. Use class FN totals for point counts.

**Diagnostics**

1. **Discovery** groups continuous missed-point episodes on the same track. Select a cluster to replay its representative. Noise and episodes outside existing object rules are candidates for review. Check track counts and refit stability.
2. **Matched controls** compares the focus scan with up to five other tracks of the same class matched on range, bearing and point count. Controls need at least 95% recall and higher recall than the target. Three valid controls are required for an exploratory lead. Associations cannot establish causality.
3. **Version regression** compares candidate B against the archive A in the header. Review paired coverage before interpreting B minus A. Inspect fixed, new and persistent errors in a whole frame or an event. An episode above the recall threshold may still contain missed points. Waymo tracks are estimated. SemanticKITTI blocks describe a single sequence. Each panel offers a complete JSON download.

**Incidents**

For all pedestrian incidents, select only the class. **Remove unavailable environment filters** keeps the class and sort order. A dash in the count means there are no eligible observations. Zero means eligible observations were available and no incident matched.

Environment options require evidence on valid scans. nuScenes keywords cover whole scene descriptions. A mention of construction vehicles can trigger `construction`. SemanticKITTI and the current Waymo archive require supplemental labels for these filters. A turn or nearby vehicle alone cannot establish an intersection.

**Event span** includes every scan between the merged endpoints, even after recovery. **Longest complete miss** counts the longest uninterrupted run with zero correct points for that object.

Choose a class and open **Conditions**. Combine required filters with a group of alternatives. A scan must match every required tag and at least one selected alternative. Range intervals include only the lower endpoint. Ahead means x > 0. Front is a 90° sector. Choose Any missed point separately to include even high-recall observations. Check sampling support and select an onset, worst or observed recovery scan. A dash means recovery was unobserved. Time blocks from one sequence are exploratory. Discovery retains the selected observations including successes. Select a candidate to check gaps against controls matched by range, point count or both. A dash means no matched comparison. Holding out distinct objects may still reuse scenes.

Try `Discover pedestrian long tail`, `Open combination 1` and `Open event 1` in order. Return to the event list to save the event. In **Acceptance & retest**, choose saved regions or select all and specify a candidate. Read the unique counts within each reference revision, class and error direction. Only aligned scans count. Browser sessions can store 50 cases totaling 64 MiB. Clips over 200 scans are split into parts and retested as one case. Export the event evidence, tail findings, retest groups or individual cases as needed.

Try `Seg audit pedestrian BC-11`, `Open case 2`, `Inspect`, `Similar`, `Save` and `Export Parquet`. SemanticKITTI uses native instance IDs, nuScenes uses unique same-class matches inside annotation boxes, and Waymo uses estimates from clustering and ego poses. Compare results within one taxonomy.

### Segmentation evaluation and report export <!-- seg-evaluation ?dataset=nuscenes&task=segmentation -->

How can I compare model archives and export selected results?

Try `seg eval nuscenes bicycle distance`, `seg eval semantickitti car density` or `seg eval waymo pedestrian distance`. These shortcuts run locally. To find regressions, ask the Agent to rank bicycles in scene-0018 with lower recall for three or more consecutive frames within 30 m in front. Ask about the first case's timeline, newly missed labels or a retest against named archives.

Click **Export report** under an evaluation reply. Select sections and download an Excel workbook, offline HTML, CSV or JSON. Multiple CSVs download as a ZIP. Reports reuse the measurements of the chosen reply. To request an immediate download button, append “export Excel”.

The default comparison uses archived LitePT-S Baseline and RangeProto predictions on the entire validation split. You can specify SPVCNN for nuScenes or PTv3 for SemanticKITTI after the dataset. The summary pools raw points and excludes zero-union classes per model. Class filters apply to the detail rows. Distance bins use 3D range. Object filters use horizontal distance. Waymo needs a paired browser and uses estimated instance associations. Local single-view diagnostics are independent of archived scores. Camera projections can overlap and do not prove visibility.

## nuScenes
### Sensor fusion <!-- fusion ?dataset=nuscenes&task=fusion -->
How can I inspect camera images, semantic points and boxes together?

Select the scene and frame interval. Choose ground-truth semantics, archived predictions or local GPU predictions. Turn on ground-truth and detector boxes and adjust the confidence threshold. The six cameras and the 3D view follow the same timeline. Point counts describe returns. Use boxes to count objects.

### Segmentation and point errors <!-- segmentation ?dataset=nuscenes&task=segmentation -->
How do I see where a segmenter made a mistake?

Select the scene, frames and segmentation source. Ask for one or more classes with a direction and distance. For errors, choose predictions and select a ground-truth/prediction pair. Confusion-matrix rows give the ground truth and columns give the prediction. Choose gray background to retain scene context.

### Compare two segmenters <!-- paired ?dataset=nuscenes&task=segmentation -->
Which points did a new model fix or lose?

Select two-model comparison, a shared inference protocol, reference A and candidate B. Choose a single frame or a window. Generate missing local predictions when needed. Corrected points were wrong in A and correct in B. Regressions were correct in A and wrong in B. Swap A and B to reverse this comparison.

### Find consecutive instance regressions <!-- regressions ?dataset=nuscenes&task=segmentation&view=instance-cases -->
Which pedestrians or bicycles lost recall for several frames?

Select both models and one or more scenes. Set the forward distance limit to 30 m and the minimum duration to three consecutive keyframes. Run the search, select a ranked case and inspect the new misses on its worst frame. Replay two frames on either side. Cases are ranked by their mean recall drop. No points, missing predictions or a recovered recall interrupt a run.

### 3D detection and model comparison <!-- detection ?dataset=nuscenes&task=detection -->
Which targets do the selected detectors miss?

Select one or more detectors, for example CenterPoint and BEVFusion. Choose a common score threshold, class filter and same-class matching radius. Compare a single frame or the shared ready window. Highlight false positives, missed ground-truth boxes or detections unique to a model. The view reports local matches, precision, recall and center errors. Official nuScenes mAP and NDS require the complete evaluation protocol.

### Single-object tracking <!-- tracking ?dataset=nuscenes&task=tracking -->
Where does a predicted trajectory deviate from the annotation?

Open tracking, choose a scene and select a vehicle from the first frame. Run TrackAny3D or open its existing result. Overlay both trajectories and enable cameras for the same frame. Jump to the maximum center error and inspect the surrounding frames. The initial annotation identifies the target.

### Occupancy and voxel errors <!-- occupancy ?dataset=nuscenes&task=occupancy -->
Which occupancy classes or voxels disagree?

Switch between annotations, the LiDAR baseline and CONet. Set a frame window and compare aligned predictions on the native grid. Ask for a specific ground-truth/prediction pair to jump to the worst frame and highlight its erroneous voxels. The display voxel size controls rendering density independently of evaluation resolution.

### Future occupancy <!-- forecast ?dataset=nuscenes&task=forecast -->
How does future occupancy change with forecast time?

Choose the scene, reference frame and available forecast horizon. Play through future time steps and compare the forecast with its matching target. Keep the horizon fixed when comparing IoU. Geometric occupied/free scores and semantic class scores describe different predictions.

### Scene Q&A and official questions <!-- qa ?dataset=nuscenes&task=qa -->
How can I check a spatial answer against images and boxes?

Select a scene and keyframe, then choose the spatial source. Inspect the surround cameras next to the LiDAR view. Use free questions to locate one or multiple objects. In official-question mode, choose a question, submit an answer and inspect its reference. The official short-answer comparison uses English.

## SemanticKITTI
### Long sequences and point errors <!-- sk-segmentation ?dataset=semantickitti -->
How do I review a long sequence at full point density?

Select the sequence, start scan and window length. Use a complete point cloud for detailed frame inspection or a lightweight preview. Choose available predictions or local GPU inference. With labels and predictions available, request false negatives, false positives or a specific class confusion.

### RangeProto single-model error analysis <!-- sk-single ?dataset=semantickitti -->

How do I identify sustained pedestrian misses and replay a single GT instance?

Select SemanticKITTI. These local shortcuts compare only the LitePT-S RangeProto epoch 51 archive with ground truth for the entire validation sequence 08. For custom ranges, specify inclusive scan IDs in your Agent question.

```text
seg solo person report
seg solo person joint export HTML
seg solo person miss
seg solo #1 replay
seg solo #1 replay to vegetation
seg solo #1 boundary
seg solo #1 features
```

Try distance, density, confusions, worst frames, dense or flicker. The heatmap uses horizontal range to the median instance center and GT count per scan. Point distance metrics use 3D range. ID 0 is excluded from instance statistics. A star marks fewer than 30 observations. Missing denominators are left blank.

Miss requires at least 20 points and zero hits in each of at least three consecutive scans of the same ID. Dense requires over 100 points and zero hits. Flicker requires at least two hit/no-hit switches in a continuous run. Rank refers to the last search, or sustained misses for a full report. Replay marks only that instance's missed points in orange. Use Cases to exit. Boundary checks for other valid GT classes within 0.2 m.

Confidence and prototype evidence for true pedestrian points uses an independent single view on the workstation, seed 42, default probability threshold 0.95. Keep it separate from archived metrics. Choose sections under Export report and select Excel, HTML, CSV or JSON.

### Follow an instance and compare models <!-- sk-instance ?dataset=semantickitti -->
How do I compare the same vehicle over multiple scans?

Choose an annotated scan and locate a vehicle by class and distance. Lock the instance ID, set the window and choose two model outputs. Go to the scan with the largest difference, inspect corrected and newly missed points and step through nearby scans. Scan identifiers start at 000000.

For a single-scan comparison, choose ground truth in sequence 08, start a five-scan window at 000015 and pause at 000017. Ask “Highlight the three nearest cars in this scan”. Select a result card to switch the orange highlight. Cyan marks the other results. Use **Locate car** to zoom and **Isolate** to toggle the background. Distances are horizontal, from the LiDAR to the closest labeled point on each vehicle.

To see which car is closest at each moment, choose ground truth and a playback window, then ask “Highlight the nearest car in every frame.” Only the nearest instance is colored in each scan. The same ID keeps its color throughout the window, and the other points appear gray. Select a frame card to check the ID and horizontal distance to its nearest labeled point.

### Save and retest a case <!-- sk-retest ?dataset=semantickitti -->
How do I retest the same case after changing weights?

Save the selected instance, sequence, frame interval and model pair. Reopen it from saved cases, select new weights and run the retest. The comparison uses corresponding points for each scan. Review newly corrected points and new misses with the same instance and interval.

## Waymo

### Semantics and the nearest object per frame <!-- waymo-seg ?dataset=waymo -->
How do I play multiple scenes and ask the Agent to find the nearest car?

**Play multiple scenes.** Choose **Multi-scene playback**, select the first scene and add following scenes in playback order. Under **Frame range per scene**, choose each inclusive scan range. The frame count takes a prefix of the selected clips, up to 1,000 frames. A first clip of scans 0–29 followed by scans 0–19 gives 50 frames. Playback position `#31` is scan 0 of the second scene. Use the scene menu beside the timeline to jump between clips. Each scene has its own pose origin and object associations.

Ask “Jump to scene 2, scan 0” to navigate. Select ground truth and ask “Highlight the nearest car in every frame” to highlight across the selected clips. Distances use the nearest assigned point in the horizontal plane. SemanticKITTI uses point-level instance IDs. nuScenes matches same-class returns to annotated 3D boxes. The local Waymo export has semantic labels and vehicle poses. Its window-local IDs are estimated from point clusters across scans. Nearby vehicles and occlusions can cause association errors.

Waymo training and validation support class highlighting and full-resolution counts. For windows with archived predictions, select Baseline or RangeProto under **Layers → Color by**. Ask for the mIoU of both models across the window, or highlight the pedestrian false negatives of one model. The evaluation pools counts across scans and averages classes with nonempty unions. Test scans can display reflectance and available predictions. IoU requires ground truth.

## Reference
### Metrics and evaluation scope <!-- metrics -->
What exactly does a score describe?

**Recall** is true positives divided by annotated positives. **Precision** is true positives divided by predicted positives. **IoU** is the class intersection divided by its union. Compare like protocols and inspect valid classes, ignored labels and coverage. For window mIoU, aggregate intersections and unions before averaging valid classes. A point count, box count and instance count describe different quantities.

### Troubleshooting <!-- troubleshooting -->
Why is a result missing or sparse?

Check the dataset, frame range, annotation availability and prediction source. Model output may cover only a validation subset. Use the local inference control for missing supported frames. If local GPU inference fails, check the reported model error and CUDA availability. If a chat request times out, existing local visualization remains available.
