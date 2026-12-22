"""
Client for the SAM2 inference server.

SAM2 is installed in its own environment (``~/.napari-tmidas/envs/sam2-env``,
see :mod:`napari_tmidas.processing_functions.sam2_env_manager`) because the
napari environment carries no torch.  This module owns the long-lived
subprocess running :mod:`napari_tmidas._sam2_server` in that environment and
exposes a small synchronous request API to the widgets.

There is one worker per mode, process-wide: ``"image"`` serves the image
predictor (label inspection, Crop Anything in 2D), ``"video"`` the video
predictor (Crop Anything in 3D).  Loading the model costs a few seconds, so
each is started on first use and kept resident for the rest of the session,
after which each prompt costs milliseconds and each new image ~0.3 s.

:class:`Sam2ImagePredictorProxy` and :class:`Sam2VideoPredictorProxy` give a
worker the method names of SAM2's own predictors, so code written against
SAM2 runs unchanged in the napari environment.
"""

import atexit
import contextlib
import itertools
import os
import pickle
import struct
import subprocess
import threading

import numpy as np

# The checkpoint the environment manager downloads, and its matching config.
_CHECKPOINT_NAME = "sam2.1_hiera_large.pt"
_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


class Sam2Unavailable(RuntimeError):
    """Raised when SAM2 cannot be used, with a message fit for the status bar."""


class Sam2Worker:
    """A resident SAM2 process, driven over a pickle-framed pipe."""

    _instances = {}
    _lock = threading.Lock()
    _tokens = itertools.count(1)

    def __init__(self, mode="image"):
        if mode not in ("image", "video"):
            raise ValueError(f"unknown SAM2 worker mode {mode!r}")
        self.mode = mode
        self._proc = None
        self._device = None
        self._io_lock = threading.Lock()

    # -- discovery ----------------------------------------------------
    @staticmethod
    def _manager():
        from napari_tmidas.processing_functions.sam2_env_manager import (
            manager,
        )

        return manager

    @classmethod
    def checkpoint_path(cls) -> str:
        return os.path.join(cls._manager().checkpoints_dir, _CHECKPOINT_NAME)

    @classmethod
    def availability(cls):
        """Return ``(ok, message)`` describing whether SAM2 can run.

        Checks only the filesystem, so it is cheap enough to call from a
        widget callback before committing to a click.
        """
        manager = cls._manager()
        if not manager.is_env_created():
            return False, (
                "SAM2 is not installed. Open the 'Batch Crop Anything' widget "
                "once to create the SAM2 environment "
                f"({manager.env_dir}), then try again."
            )
        if not os.path.exists(cls.checkpoint_path()):
            return False, (
                "The SAM2 model checkpoint is missing from "
                f"{manager.checkpoints_dir}. Open the 'Batch Crop Anything' "
                "widget once to download it (~850 MB)."
            )
        if not os.path.exists(_server_script()):
            return False, "The SAM2 server script is missing from the plugin."
        return True, "SAM2 is available."

    # -- lifecycle ----------------------------------------------------
    @classmethod
    def instance(cls, mode="image") -> "Sam2Worker":
        """The shared worker for *mode*, started on first use."""
        with cls._lock:
            worker = cls._instances.get(mode)
            if worker is None:
                worker = cls._instances[mode] = cls(mode)
            worker.start()
            return worker

    @classmethod
    def shutdown_instance(cls, mode=None) -> None:
        """Stop the worker for *mode*, or every worker when it is None."""
        with cls._lock:
            modes = list(cls._instances) if mode is None else [mode]
            for name in modes:
                worker = cls._instances.pop(name, None)
                if worker is not None:
                    worker.stop()

    @classmethod
    def new_token(cls) -> int:
        """A fresh name for an image or video handed to a server."""
        return next(cls._tokens)

    @property
    def device(self):
        return self._device

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        """Spawn the server and load the model, unless already running."""
        if self.is_running():
            return
        ok, message = self.availability()
        if not ok:
            raise Sam2Unavailable(message)

        env_python = self._manager().get_env_python_path()
        # Run from the SAM2 checkout when it is there, so hydra resolves the
        # model config the same way the repo's own scripts do — but never
        # fail to launch over a missing directory, since the installed
        # package can resolve the config on its own.
        repo_dir = self._manager().sam2_repo_dir
        # Line buffering is irrelevant for the binary pipe but -u keeps the
        # server's stderr log flowing while the model loads.
        self._proc = subprocess.Popen(
            [env_python, "-u", _server_script()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # inherit: torch/hydra chatter goes to the console
            cwd=repo_dir if os.path.isdir(repo_dir) else None,
        )
        atexit.register(self.stop)
        try:
            reply = self._request(
                {
                    "op": "load",
                    "checkpoint": self.checkpoint_path(),
                    "model_cfg": _MODEL_CFG,
                    "mode": self.mode,
                }
            )
        except Exception:
            self.stop()
            raise
        self._device = reply.get("device")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        self._device = None
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(OSError):
            proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    # -- protocol -----------------------------------------------------
    def _request(self, payload):
        """Send one request and return the response dict.

        A dead server is turned into :class:`Sam2Unavailable` and the
        process is dropped, so the next call starts a fresh one rather than
        inheriting a broken pipe.
        """
        with self._io_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                raise Sam2Unavailable(
                    "The SAM2 worker is not running (it exited; see the "
                    "console for its error output)."
                )
            blob = pickle.dumps(payload, protocol=4)
            try:
                proc.stdin.write(struct.pack(">I", len(blob)))
                proc.stdin.write(blob)
                proc.stdin.flush()
                reply = _read_reply(proc)
            except (BrokenPipeError, OSError) as exc:
                self.stop()
                raise Sam2Unavailable(
                    f"Lost contact with the SAM2 worker: {exc}"
                ) from exc
        if reply is None:
            self.stop()
            raise Sam2Unavailable(
                "The SAM2 worker exited while handling a request (see the "
                "console for its error output)."
            )
        if "error" in reply:
            raise Sam2Unavailable(f"SAM2 failed: {reply['error']}")
        return reply

    def _request_stream(self, payload):
        """Send one streaming request and yield each reply until ``done``.

        The pipe stays locked until the stream ends.  A consumer that stops
        early still gets the remaining replies drained, so the next request
        does not read a stale frame as its answer.
        """
        with self._io_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                raise Sam2Unavailable(
                    "The SAM2 worker is not running (it exited; see the "
                    "console for its error output)."
                )
            blob = pickle.dumps(payload, protocol=4)
            finished = False
            try:
                proc.stdin.write(struct.pack(">I", len(blob)))
                proc.stdin.write(blob)
                proc.stdin.flush()
                while True:
                    reply = _read_reply(proc)
                    if reply is None:
                        finished = True
                        self.stop()
                        raise Sam2Unavailable(
                            "The SAM2 worker exited while handling a "
                            "request (see the console for its error output)."
                        )
                    if "error" in reply:
                        finished = True
                        raise Sam2Unavailable(f"SAM2 failed: {reply['error']}")
                    if reply.get("done"):
                        finished = True
                        return
                    yield reply
            except (BrokenPipeError, OSError) as exc:
                finished = True
                self.stop()
                raise Sam2Unavailable(
                    f"Lost contact with the SAM2 worker: {exc}"
                ) from exc
            finally:
                if not finished:
                    _drain_stream(self)

    # -- inference ----------------------------------------------------
    def segment(self, image, point_coords, point_labels):
        """Candidate masks for a point prompt on *image* (uint8 H×W×3).

        *point_coords* are (x, y) pixel positions and *point_labels* 1 for
        "inside the object", 0 for "outside" — the negative points are what
        keep the mask off a touching neighbor.  Returns ``(masks, scores)``
        with one mask per candidate, ordered as SAM2 returns them.
        """
        reply = self._request(
            {
                "op": "segment",
                "image": np.ascontiguousarray(image),
                "point_coords": np.asarray(point_coords, dtype=np.float32),
                "point_labels": np.asarray(point_labels, dtype=np.int32),
            }
        )
        return reply["masks"], reply["scores"]

    def refine(self, index, point_coords, point_labels):
        """Sharpen candidate *index* by feeding it back as a mask prompt."""
        reply = self._request(
            {
                "op": "refine",
                "index": int(index),
                "point_coords": np.asarray(point_coords, dtype=np.float32),
                "point_labels": np.asarray(point_labels, dtype=np.int32),
            }
        )
        return reply["masks"][0], float(reply["scores"][0])

    def predict(
        self,
        token,
        image=None,
        point_coords=None,
        point_labels=None,
        box=None,
        multimask_output=True,
    ):
        """``SAM2ImagePredictor.predict`` on the image named *token*.

        Pass *image* the first time a token is used.  Returns
        ``(masks, scores)``, or ``None`` when the server no longer holds that
        image (another widget encoded one since) and it must be sent again.
        """
        reply = self._request(
            {
                "op": "predict",
                "token": token,
                "image": (
                    None if image is None else np.ascontiguousarray(image)
                ),
                "point_coords": _optional_array(point_coords, np.float32),
                "point_labels": _optional_array(point_labels, np.int32),
                "box": _optional_array(box, np.float32),
                "multimask_output": bool(multimask_output),
            }
        )
        if reply.get("stale"):
            return None
        return reply["masks"], reply["scores"]

    def init_state(self, video_path, token):
        """Load the JPEG frame folder *video_path* as the video *token*."""
        reply = self._request(
            {"op": "init_state", "video_path": video_path, "token": token}
        )
        return int(reply["num_frames"])

    def add_new_points_or_box(
        self, token, frame_idx, obj_id, points=None, labels=None, box=None
    ):
        reply = self._request(
            {
                "op": "add_new_points_or_box",
                "token": token,
                "frame_idx": int(frame_idx),
                "obj_id": int(obj_id),
                "points": _optional_array(points, np.float32),
                "labels": _optional_array(labels, np.int32),
                "box": _optional_array(box, np.float32),
            }
        )
        return reply["frame_idx"], reply["obj_ids"], reply["masks"]

    def propagate(self, token):
        """Yield ``(frame_idx, obj_ids, masks)`` for every frame."""
        for reply in self._request_stream({"op": "propagate", "token": token}):
            yield reply["frame_idx"], reply["obj_ids"], reply["masks"]

    def reset_state(self, token):
        self._request({"op": "reset_state", "token": token})


class Sam2ImagePredictorProxy:
    """``SAM2ImagePredictor``'s ``set_image``/``predict``, run by a worker.

    ``set_image`` only remembers the image; it is sent with the next
    ``predict`` and encoded once, so re-setting the same image (Crop Anything
    does so on every click) costs nothing.
    """

    def __init__(self, worker):
        self._worker = worker
        self._image = None
        self._token = None
        self._sent = False

    @property
    def device(self):
        return self._worker.device

    def set_image(self, image):
        image = np.ascontiguousarray(image)
        if (
            self._image is not None
            and self._image.shape == image.shape
            and self._image.dtype == image.dtype
            and np.array_equal(self._image, image)
        ):
            return
        self._image = image
        self._token = Sam2Worker.new_token()
        self._sent = False

    def predict(
        self,
        point_coords=None,
        point_labels=None,
        box=None,
        multimask_output=True,
    ):
        """Return ``(masks, scores, None)``; SAM2's third value, the
        low-resolution logits, stays in the worker."""
        if self._image is None:
            raise RuntimeError("set_image must be called before predict")
        kwargs = {
            "point_coords": point_coords,
            "point_labels": point_labels,
            "box": box,
            "multimask_output": multimask_output,
        }
        result = None
        if self._sent:
            result = self._worker.predict(self._token, **kwargs)
        if result is None:
            result = self._worker.predict(
                self._token, image=self._image, **kwargs
            )
            self._sent = True
        masks, scores = result
        return masks, scores, None


class Sam2VideoState:
    """Handle on the video a worker holds; stands in for SAM2's state dict."""

    def __init__(self, token, num_frames):
        self.token = token
        self.num_frames = num_frames


class Sam2VideoPredictorProxy:
    """``SAM2VideoPredictor``'s prompting and propagation, run by a worker.

    The masks it returns are boolean arrays shaped like SAM2's logits
    (objects, 1, H, W), so ``masks > 0.0`` selects the same pixels.
    """

    def __init__(self, worker):
        self._worker = worker

    @property
    def device(self):
        return self._worker.device

    def init_state(self, video_path):
        token = Sam2Worker.new_token()
        num_frames = self._worker.init_state(str(video_path), token)
        return Sam2VideoState(token, num_frames)

    def add_new_points_or_box(
        self,
        inference_state,
        frame_idx,
        obj_id,
        points=None,
        labels=None,
        box=None,
    ):
        return self._worker.add_new_points_or_box(
            inference_state.token,
            frame_idx,
            obj_id,
            points=points,
            labels=labels,
            box=box,
        )

    def propagate_in_video(self, inference_state):
        return self._worker.propagate(inference_state.token)

    def reset_state(self, inference_state):
        self._worker.reset_state(inference_state.token)


def _optional_array(value, dtype):
    return None if value is None else np.asarray(value, dtype=dtype)


def _drain_stream(worker):
    """Read and drop the rest of an abandoned stream, up to its end."""
    proc = worker._proc
    if proc is None:
        return
    try:
        while True:
            reply = _read_reply(proc)
            if reply is None:
                worker.stop()
                return
            if reply.get("done") or "error" in reply:
                return
    except (OSError, ValueError):
        worker.stop()


def _server_script() -> str:
    return os.path.join(os.path.dirname(__file__), "_sam2_server.py")


def _read_reply(proc):
    """Read one framed reply, or None if the server closed the pipe.

    The reads block. Polling the *file descriptor* with ``select`` would be
    wrong here: ``proc.stdout`` is buffered, so a short reply is drained into
    Python's buffer in one go and the fd then looks idle while the bytes are
    already in hand — the wait would spin until it timed out. A blocking read
    on a framed protocol has no such gap, and the failure that actually
    happens in practice (the server dying) closes the pipe, which surfaces
    immediately as a short read.
    """
    stream = proc.stdout

    def _read_exact(n):
        chunks = []
        while n > 0:
            chunk = stream.read(n)
            if not chunk:
                return None
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)

    header = _read_exact(4)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    body = _read_exact(size)
    if body is None:
        return None
    return pickle.loads(body)
