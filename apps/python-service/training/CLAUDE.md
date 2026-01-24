1) When running training, always run with GPU acceleration. If running on mac, run for apple silicon m1/m2/m3
2) Run training in the background
3) When exporting from label studio, Label Studio exports all attributes as classes. There's a cleanup script for this at: scripts/cleanup_yolo_export.py
4) The model is meant to detect electrical components in floorplans, titles and symbol standards are based on the swedish electrical standard.