ONNX export — works, smart-turn-pattern verified

runs/v2_headonly/model_fp32.onnx   31.98 MB
What export_onnx.py does (mirroring smart-turn/train.py:194-263):

Wraps FillerWhisperModel so the exported graph is single-input, returns probability of shape (B, 1) with sigmoid applied inside the graph (matches smart-turn's predict_endpoint contract).
Uses torch.export.Dim.DYNAMIC for a truly dynamic batch dimension — verified by exporting from a (2, 80, 200) example and running ONNX runtime at both batch=1 and batch=2.
onnx.checker.check_model passes.
Parity check: max |torch − ort| at batch=2 is 3.82e-8 — essentially bit-identical between PyTorch and ONNX Runtime.
Use it:


python export_onnx.py --checkpoint runs/v2_headonly/model.pt
# or pick the v1 checkpoint:
python export_onnx.py --checkpoint runs/v1/model.pt
One important caveat about the single-input ONNX
Our trained model relies on per-clip attention masking (valid_frames), but smart-turn's single-input contract doesn't carry that info. The exported ONNX skips masking, so at inference the attention pool can put weight on padded silence frames — a small train/eval distribution shift.

If you want training-faithful inference, export with --with-masking:


python export_onnx.py --checkpoint runs/v2_headonly/model.pt --with-masking
That produces a 2-input ONNX (input_features + valid_frames). The caller computes valid_frames = min(100, ceil(duration_s × 50)). Departs from smart-turn's interface but preserves the trained behavior. Both variants pass the same checker/parity tests.

Where this leaves you
Working ONNX artifact ready to drop into a smart-turn-style inference path. If you want, I can also scaffold a predict.py (mirroring smart-turn/inference.py) that loads a WAV → mel → ONNX → probability in ~30 lines.
Honest verdict on the architecture: smart-turn's recipe isn't outperforming the frozen-encoder baseline on this dataset. The next experiment to actually move the bar would be the one I sketched earlier — don't slice the positional embedding (keep max_source_positions=1500), feed full 30s padded mel, train an attention-pool head on the encoder's native output. That's the cleanest apples-to-apples vs. the baseline, and the most likely path to ≥0.92 AUC.
