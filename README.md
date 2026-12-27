# ARK Perception Selection Task (2026–2027)

Submission for Aerial Robotics Kharagpur (ARK) — Perception Subsystem.


## Repository Structure
- `report/` — Full report (add link to PDF or Overleaf)
- `Naruto.npy` — NumPy array of trajectory coordinates for Naruto
- `Sasuke.npy` — NumPy array of trajectory coordinates for Sasuke
- `best.pt` — Fine-tuned YOLOv8n weights (`meter_100-2` run; see training notes for epoch/checkpoint details)
- `best_int8` — INT8-exported model artifact for faster/lighter inference
- `collision_frame.png` — Video frame showing the estimated collision point
- `finalfile.py` — Trajectory extraction and collision-frame estimation script
- `keypoints.py` — Feature matching script between two frames
- `matchtop50.png` — Visualization of the top 50 feature matches across two frames
- `meterreader.py` — Hybrid pipeline addressing screen bumping/jitter
- `tracked_full.mp4` - Video showing the arrows along their movement on the video
- `traj_both.png` — Picture showing trajectory of both the characters on the plot
- `traj_naruto.png` — Picture showing trajectory of Naruto on the plot
- `traj_sasuke.png` — Picture showing trajectory of Sasuke on the plot
- `overleaf report.pdf` - The whole report of all the tasks
