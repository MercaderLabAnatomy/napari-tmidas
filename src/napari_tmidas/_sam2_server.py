"""
SAM2 inference server — runs *inside* the dedicated ``sam2-env``.

The napari environment has no torch, so SAM2 cannot be called in-process.
This script is launched by :mod:`napari_tmidas._sam2_worker` as a long-lived
subprocess using the sam2-env interpreter: the model is loaded once (~3 s) and
then answers prompt requests over stdin/stdout in a few milliseconds, which is
what makes a click-driven tool usable.

It deliberately imports nothing from ``napari_tmidas`` — that package is not
installed in sam2-env.

Protocol: 4-byte big-endian length, then a pickled dict, in both directions.
Requests carry an ``"op"``; every response is a dict with either the op's
result or an ``"error"`` key.  ``propagate`` is the one streaming op: it sends
one reply per frame and then ``{"done": True}``.

A server loads either the image predictor (``mode="image"``: the ``segment``,
``refine`` and ``predict`` ops) or the video predictor (``mode="video"``: the
``init_state``, ``add_new_points_or_box``, ``propagate`` and ``reset_state``
ops).  Masks always cross the pipe as boolean arrays, never as logits.
"""

import os
import pickle
import struct
import sys
import traceback

# torch, hydra and sam2 all chatter on stdout, which would corrupt the binary
# protocol. Keep a private duplicate of the real stdout for the protocol and
# point fd 1 at stderr, so any library print lands in the log instead.
_PROTO_OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np  # noqa: E402


def _read_exact(stream, n):
    """Read exactly *n* bytes, or return None at a clean end of stream."""
    chunks = []
    while n > 0:
        chunk = stream.read(n)
        if not chunk:
            return None
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _send(payload):
    blob = pickle.dumps(payload, protocol=4)
    _PROTO_OUT.write(struct.pack(">I", len(blob)))
    _PROTO_OUT.write(blob)
    _PROTO_OUT.flush()


def _pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and (
        torch.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


def _patch_torch_jit():
    """Give torch back the ``torch.jit.script`` that SAM2 calls.

    SAM2 compiles its small image-transform pipeline with
    ``torch.jit.script``, which recent torch releases no longer provide, and
    the environment installs the newest torch.  Run uncompiled, the
    pipeline behaves the same, so a missing ``script`` becomes the identity.
    """
    import torch

    jit = getattr(torch, "jit", None)
    if jit is not None and not hasattr(jit, "script"):
        jit.script = lambda obj, *args, **kwargs: obj


def _masks(logits):
    """Boolean masks from a torch logits tensor."""
    return (logits > 0.0).cpu().numpy()


class _Session:
    """Holds the loaded predictor and the state of the current image."""

    def __init__(self):
        self.predictor = None
        self.video_predictor = None
        self.device = None
        # low-resolution logits of the last multi-mask prediction, kept so a
        # follow-up "refine" can feed the chosen candidate back as a mask
        # prompt without re-encoding the image.
        self.low_res = None
        # Names the image the predictor holds, so a client that set it can
        # tell whether another client has replaced it since.
        self.image_token = None
        self.video_state = None
        self.video_token = None

    def load(self, checkpoint, model_cfg, mode="image"):
        _patch_torch_jit()
        device = _pick_device()
        self.device = device
        if mode == "video":
            from sam2.build_sam import build_sam2_video_predictor

            self.video_predictor = build_sam2_video_predictor(
                model_cfg, checkpoint, device=device
            )
        else:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self.predictor = SAM2ImagePredictor(
                build_sam2(model_cfg, checkpoint, device=device)
            )
        return device

    def segment(self, image, point_coords, point_labels):
        """Encode *image* and return every candidate mask for the prompt."""
        self.predictor.set_image(image)
        self.image_token = None
        masks, scores, low_res = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        self.low_res = low_res
        return {
            "masks": np.asarray(masks, dtype=bool),
            "scores": np.asarray(scores, dtype=np.float32),
        }

    def refine(self, index, point_coords, point_labels):
        """Re-run the decoder with candidate *index* fed back as a mask prompt.

        The image embedding is already cached by the predictor, so this is a
        decoder-only pass: a few milliseconds, and it sharpens the boundary
        that a single-shot point prompt tends to leave slightly inside the
        true edge.
        """
        if self.low_res is None:
            raise RuntimeError("refine called before segment")
        masks, scores, low_res = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=self.low_res[index : index + 1],
            multimask_output=False,
        )
        self.low_res = low_res
        return {
            "masks": np.asarray(masks, dtype=bool),
            "scores": np.asarray(scores, dtype=np.float32),
        }

    def predict(
        self,
        token,
        image=None,
        point_coords=None,
        point_labels=None,
        box=None,
        multimask_output=True,
    ):
        """``SAM2ImagePredictor.predict`` on the image named by *token*.

        *image* is sent when the client has a new image (it is encoded and
        takes *token* as its name); without it the cached embedding is
        reused, unless another client replaced it, which earns a ``stale``
        reply asking for the image again.
        """
        if image is not None:
            self.predictor.set_image(image)
            self.image_token = token
        elif token is None or token != self.image_token:
            return {"stale": True}
        masks, scores, low_res = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            multimask_output=multimask_output,
        )
        self.low_res = low_res
        return {
            "masks": np.asarray(masks, dtype=bool),
            "scores": np.asarray(scores, dtype=np.float32),
        }

    # -- video ------------------------------------------------------------
    def init_state(self, video_path, token):
        """Load the frames at *video_path* (a JPEG folder) as the video."""
        self.video_state = None
        self.video_token = None
        self.video_state = self.video_predictor.init_state(video_path)
        self.video_token = token
        return {"ok": True, "num_frames": self.video_state["num_frames"]}

    def _state(self, token):
        if self.video_state is None or token != self.video_token:
            raise RuntimeError(
                "the SAM2 video state was replaced or never initialised"
            )
        return self.video_state

    def add_new_points_or_box(
        self, token, frame_idx, obj_id, points=None, labels=None, box=None
    ):
        frame_idx, obj_ids, logits = (
            self.video_predictor.add_new_points_or_box(
                inference_state=self._state(token),
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
                box=box,
            )
        )
        return {
            "frame_idx": int(frame_idx),
            "obj_ids": list(obj_ids),
            "masks": _masks(logits),
        }

    def propagate(self, token):
        """Yield one reply per frame of ``propagate_in_video``."""
        for (
            frame_idx,
            obj_ids,
            logits,
        ) in self.video_predictor.propagate_in_video(self._state(token)):
            yield {
                "frame_idx": int(frame_idx),
                "obj_ids": list(obj_ids),
                "masks": _masks(logits),
            }

    def reset_state(self, token):
        self.video_predictor.reset_state(self._state(token))
        return {"ok": True}


def _error(exc):
    return {
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }


def main():
    session = _Session()
    stdin = sys.stdin.buffer
    while True:
        header = _read_exact(stdin, 4)
        if header is None:
            break
        (size,) = struct.unpack(">I", header)
        request = pickle.loads(_read_exact(stdin, size))
        op = request.get("op")
        if op == "propagate":
            # Streams: a reply per frame, then a terminal one.  An error
            # ends the stream in place of "done".
            try:
                for reply in session.propagate(request["token"]):
                    _send(reply)
                response = {"done": True}
            except Exception as exc:  # noqa: BLE001 — see below
                response = _error(exc)
            _send(response)
            continue
        try:
            if op == "load":
                device = session.load(
                    request["checkpoint"],
                    request["model_cfg"],
                    request.get("mode", "image"),
                )
                response = {"ok": True, "device": device}
            elif op == "segment":
                response = session.segment(
                    request["image"],
                    request.get("point_coords"),
                    request.get("point_labels"),
                )
            elif op == "refine":
                response = session.refine(
                    request["index"],
                    request.get("point_coords"),
                    request.get("point_labels"),
                )
            elif op == "predict":
                response = session.predict(
                    request.get("token"),
                    image=request.get("image"),
                    point_coords=request.get("point_coords"),
                    point_labels=request.get("point_labels"),
                    box=request.get("box"),
                    multimask_output=request.get("multimask_output", True),
                )
            elif op == "init_state":
                response = session.init_state(
                    request["video_path"], request["token"]
                )
            elif op == "add_new_points_or_box":
                response = session.add_new_points_or_box(
                    request["token"],
                    request["frame_idx"],
                    request["obj_id"],
                    points=request.get("points"),
                    labels=request.get("labels"),
                    box=request.get("box"),
                )
            elif op == "reset_state":
                response = session.reset_state(request["token"])
            elif op == "ping":
                response = {"ok": True, "device": session.device}
            elif op == "shutdown":
                _send({"ok": True})
                break
            else:
                response = {"error": f"unknown op {op!r}"}
        # noqa: BLE001 — deliberate: any failure of a single request must
        # become an error reply, never kill a server holding a loaded model.
        except Exception as exc:  # noqa: BLE001
            response = _error(exc)
        _send(response)


if __name__ == "__main__":
    main()
