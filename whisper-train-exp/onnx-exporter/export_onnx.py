"""Export a trained FillerWhisperModel checkpoint to ONNX (FP32).

Mirrors smart-turn/train.py:194-263:
  * The exported model has a single input ``input_features`` of shape
    (batch, 80, mel_frames) and a single output ``probability`` of shape
    (batch, 1) -- sigmoid applied inside the wrapper.
  * Batch dimension is dynamic (via torch.export.Dim.DYNAMIC).
  * Verified with onnx.checker + an onnxruntime smoke test at batch sizes
    1 and 2.

Note vs. smart-turn: our trained model relies on per-clip attention masking
(valid_frames) to suppress padded encoder frames. The exported ONNX matches
smart-turn's clean single-input interface and therefore does NOT mask. Use
--with-masking to add a second `valid_frames` input that preserves training-
time behaviour.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.export import Dim

from train import FillerWhisperModel


class ONNXExportWrapper(nn.Module):
    """Wrap FillerWhisperModel for ONNX export.

    The export model returns a sigmoid probability of shape (batch, 1),
    matching smart-turn's predict_endpoint contract.
    """

    def __init__(self, inner: FillerWhisperModel):
        super().__init__()
        self.inner = inner

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        out = self.inner(input_features=input_features)
        logits = out["logits"] if isinstance(out, dict) else out
        probs = torch.sigmoid(logits)
        # Standard (batch, 1) shape for single-output models.
        return probs.reshape(probs.shape[0], 1)


class ONNXExportWrapperMasked(nn.Module):
    """Two-input variant: input_features + valid_frames.

    Use this if you want to preserve the attention masking that the model
    was trained with. The caller must compute valid_frames per clip
    (e.g. ``min(encoder_frames, ceil(duration_s * 50))``).
    """

    def __init__(self, inner: FillerWhisperModel):
        super().__init__()
        self.inner = inner

    def forward(
        self,
        input_features: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> torch.Tensor:
        out = self.inner(input_features=input_features, valid_frames=valid_frames)
        logits = out["logits"] if isinstance(out, dict) else out
        probs = torch.sigmoid(logits)
        return probs.reshape(probs.shape[0], 1)


def load_model(checkpoint_path: str) -> tuple[FillerWhisperModel, dict]:
    """Rebuild FillerWhisperModel from a saved checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    window_s = cfg.get("window_s", 2.0)
    print(f"loaded checkpoint window_s={window_s}")

    model = FillerWhisperModel(window_s=window_s)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    return model, cfg


def export(checkpoint_path: str, output_path: str, opset: int, with_masking: bool):
    model, cfg = load_model(checkpoint_path)
    window_s = cfg.get("window_s", 2.0)
    mel_frames = int(window_s * 100)   # 100 mel frames / second; e.g. 2.0s -> 200
    encoder_frames = int(window_s * 50)  # 50 encoder output frames / second; 2.0s -> 100

    wrapper_cls = ONNXExportWrapperMasked if with_masking else ONNXExportWrapper
    export_model = wrapper_cls(model).eval().cpu()
    print(f"wrapper = {wrapper_cls.__name__}")
    print(f"input shape: (B, 80, {mel_frames})")

    # Two example batch sizes to ensure the exported graph is truly dynamic.
    example_b1 = torch.randn(1, 80, mel_frames)
    example_b2 = torch.randn(2, 80, mel_frames)
    if with_masking:
        vf_b1 = torch.full((1,), encoder_frames, dtype=torch.long)
        vf_b2 = torch.full((2,), encoder_frames, dtype=torch.long)
        args_b1 = (example_b1, vf_b1)
        args_b2 = (example_b2, vf_b2)
    else:
        args_b1 = (example_b1,)
        args_b2 = (example_b2,)

    with torch.no_grad():
        out_b1 = export_model(*args_b1)
        out_b2 = export_model(*args_b2)
    assert out_b1.shape == (1, 1), f"expected (1, 1), got {tuple(out_b1.shape)}"
    assert out_b2.shape == (2, 1), f"expected (2, 1), got {tuple(out_b2.shape)}"
    print(f"torch outputs: B=1 -> {out_b1.flatten().tolist()}  B=2 -> {out_b2.flatten().tolist()}")

    if with_masking:
        dynamic_shapes = {
            "input_features": {0: Dim.DYNAMIC},
            "valid_frames": {0: Dim.DYNAMIC},
        }
        input_names = ["input_features", "valid_frames"]
    else:
        dynamic_shapes = {"input_features": {0: Dim.DYNAMIC}}
        input_names = ["input_features"]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    print(f"exporting to {output_path} (opset={opset})...")
    torch.onnx.export(
        model=export_model,
        args=args_b2,
        f=output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=False,
        input_names=input_names,
        output_names=["probability"],
        dynamic_shapes=dynamic_shapes,
        verbose=False,
        external_data=False,
    )

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("onnx.checker passed.")

    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(output_path, sess_options=so)

    def _ort_run(args_tuple):
        feed = {"input_features": args_tuple[0].numpy().astype(np.float32)}
        if with_masking:
            feed["valid_frames"] = args_tuple[1].numpy().astype(np.int64)
        return session.run(None, feed)[0]

    ort_b1 = _ort_run(args_b1)
    ort_b2 = _ort_run(args_b2)
    assert ort_b1.shape == (1, 1), f"ort expected (1, 1), got {ort_b1.shape}"
    assert ort_b2.shape == (2, 1), f"ort expected (2, 1), got {ort_b2.shape}"
    print(f"ort outputs:   B=1 -> {ort_b1.flatten().tolist()}  B=2 -> {ort_b2.flatten().tolist()}")

    # Numerical parity check against torch wrapper.
    parity = float(np.max(np.abs(ort_b2 - out_b2.numpy())))
    print(f"max |torch - ort| on B=2: {parity:.2e}")
    if parity > 1e-3:
        print("WARNING: numerical drift between torch and ort exceeds 1e-3")

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"\nOK -> {output_path}  ({size_mb:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint", required=True,
        help="path to a model.pt produced by train.py",
    )
    ap.add_argument(
        "--output", default=None,
        help="output .onnx path (default: <checkpoint_dir>/model_fp32.onnx)",
    )
    ap.add_argument("--opset", type=int, default=18, help="ONNX opset (smart-turn uses 18)")
    ap.add_argument(
        "--with-masking", action="store_true",
        help="export a 2-input model that takes valid_frames alongside input_features. "
             "Preserves training-time attention masking; departs from smart-turn's "
             "single-input contract.",
    )
    args = ap.parse_args()

    if args.output is None:
        ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        suffix = "_masked" if args.with_masking else ""
        args.output = os.path.join(ckpt_dir, f"model_fp32{suffix}.onnx")

    export(args.checkpoint, args.output, args.opset, args.with_masking)


if __name__ == "__main__":
    main()
