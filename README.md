# PPE detection: in-browser demo (GitHub Pages)

This branch only hosts the web demo at https://esamjouda.github.io/PPE-Detection-System/.
The fused YOLO26n detector is exported to ONNX and runs in the visitor's browser with ONNX Runtime Web; photos never leave the device.
`ppe_core.js` is a line-by-line port of the post-processing in `demo.py` on the `main` branch, checked against the Python output.
Source code, training and results: see the `main` branch.
