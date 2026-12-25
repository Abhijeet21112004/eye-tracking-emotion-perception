# Eye movements during facial emotion perception

Gaze analysis of where people look on a face, and whether that changes with the
emotion the face is showing. Ten participants viewed happy, angry and neutral
faces for one second each while their gaze was recorded at 120 Hz.

The repository holds the analysis pipeline and the aggregate results. The raw
recordings and the face stimuli are not included — see **Data** below.

## Pipeline

`cmm_analysis.py` runs the whole analysis end to end.

1. **Epoching.** Each trial is cut to the second the face was on screen, the
   first 120 samples. 40 of 948 trials had under 500 ms of data and were
   dropped.
2. **Drift correction.** Calibration drift put 40% of fixations outside the face
   entirely. Every trial begins with a fixation square at screen centre, so the
   median gaze offset in the first 50 ms after face onset — before the eyes can
   respond to the stimulus — is taken as the baseline and subtracted per
   participant and block (Hornof & Halverson, 2002). Median offset was 2.41°,
   ranging 1.02–6.08°. This cut off-face fixations from 40% to 10%.
3. **Fixation detection.** Velocity-threshold (I-VT) filter (Salvucci &
   Goldberg, 2000) with documented default parameters (Olsen, 2012): 3-sample
   median filter, 30°/s threshold, fixations within 75 ms and 0.5° merged,
   fixations under 60 ms discarded.
4. **Saccade detection.** Engbert & Kliegl (2003) adaptive threshold at 6
   median-based standard deviations, which adapts per trial — necessary because
   13% of samples exceeded 30°/s. Saccades needed at least 2 samples and 0.5°;
   18 implausible saccades above 1000°/s were discarded.
5. **Regions of interest.** Faces located with a Haar cascade (Viola & Jones,
   2001) and cropped with a 30% margin, then 478 landmarks extracted with
   MediaPipe Face Mesh. Eyes, nose and mouth regions built as limited-radius
   Voronoi cells (Hessels et al., 2016), since the faces subtend only about
   6° × 8° of visual angle.
6. **Statistics.** Chi-square over pooled events, Friedman tests across
   participants, Wilcoxon post-hoc tests, and a linear mixed model with
   participant as a random effect.

## Results

In `outputs/statistics.txt`, with per-region counts in the two CSV files.

1648 fixations were analysed. Across emotions, fixations fell on the eyes 36.8%
of the time, the nose 33.3% and the mouth 16.1%.

Emotion affected where people looked, though modestly: region by emotion was
significant for fixations, χ²(4) = 14.85, p = 0.005, Cramér's V = 0.073. The
proportion of fixations on the eyes differed across emotions by a Friedman test,
χ²(2) = 6.20, p = 0.045 — lowest for happy faces (35.8%) and highest for neutral
(41.0%).

The clearer effect was in how gaze *moved*. Comparing the first 300 ms with the
500–1000 ms window, attention drifted towards the eyes for neutral and angry
faces but not for happy ones. In the mixed model, happy faces ended with 8.7
percentage points less eye-looking than neutral, 95% CI [−13.9, −3.4],
p = 0.0012. The mouth showed no comparable effect.

This fits the existing literature: the mouth carries the diagnostic information
for a smile, so there is less reason to move to the eyes.

## Data

Neither input dataset is redistributable.

* **Stimuli.** The Karolinska Directed Emotional Faces (KDEF) database.
  Available for research use from https://kdef.se/ — not included here, as the
  licence does not permit redistribution and the images show identifiable
  people.
* **Gaze recordings.** Collected from participants for this study and not
  published.

`cmm_analysis.py` expects `data/E1.csv`, `data/E2.csv`, `data/E3.csv` and an
`images/` directory of face stimuli matched by filename.

## Running it

```bash
pip install numpy pandas scipy matplotlib opencv-python mediapipe statsmodels
python cmm_analysis.py
```

Outputs are written to `outputs/`.

## References

Engbert, R., & Kliegl, R. (2003). Microsaccades uncover the orientation of
covert attention. *Vision Research*, 43(9), 1035–1045.

Hessels, R. S., Kemner, C., van den Boomen, C., & Hooge, I. T. C. (2016). The
area-of-interest problem in eyetracking research. *Behavior Research Methods*,
48(4), 1694–1712.

Hornof, A. J., & Halverson, T. (2002). Cleaning up systematic error in
eye-tracking data. *Behavior Research Methods, Instruments, & Computers*, 34(4),
592–604.

Olsen, A. (2012). *The Tobii I-VT Fixation Filter*. Tobii Technology.

Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in
eye-tracking protocols. *Proceedings of ETRA 2000*, 71–78.

Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of
simple features. *Proceedings of CVPR 2001*.
