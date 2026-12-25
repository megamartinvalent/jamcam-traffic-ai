# JamCam Traffic AI

Computer-vision system on live TfL JamCam open data: vehicle detection/counting,
congestion scoring, anomaly alerts — validated against hand-labelled frames.

**Status:** Milestones 1-4 working: collector, YOLO detection, hand-labelled accuracy check, congestion scoring, automated pipeline + graph.
**Built with AI assistance** (Compass/Muse) as a learning project; design decisions and validation by Martin.
**Data:** TfL Unified API, `GET https://api.tfl.gov.uk/Place/Type/JamCam`
(889 cameras, 825 available when checked 2026-12-24). Powered by TfL Open Data.
Images are not cropped; attribution retained.

## Milestones
1. Data collector — 20 busy cameras, scheduled stills + timestamps + SQLite log
2. YOLO vehicle detection/counting (pretrained)
3. Eval harness — 100 hand-labelled frames, accuracy + failure cases
4. Congestion score 0–100, validated vs TfL disruption data
5. Anomaly alerts vs camera history, measured precision
6. Dashboard + write-up

## Run
```bash
pip install -r requirements.txt
python src/collector.py --once      # one collection pass
python src/collector.py --loop 300  # every 5 minutes
```
