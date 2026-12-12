import numpy as np
from src.pipeline import Params
from src.webcam import process_frame, run_webcam
from tests.test_pipeline import synthetic_document


class FakeCapture:
    """미리 정한 프레임을 차례로 돌려주는 가짜 카메라."""

    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def keys(*seq):
    it = iter(seq)
    return lambda: next(it, 255)


def test_process_frame_marks_document():
    overlay, result = process_frame(synthetic_document(), Params())
    assert result.found and overlay.shape == synthetic_document().shape


def test_s_saves_scan_and_q_quits(tmp_path):
    cap = FakeCapture([synthetic_document()] * 5)
    saved = run_webcam(capture=cap, show=False, read_key=keys(255, ord("s"), ord("q")), out_dir=tmp_path)
    names = [p.name for p in saved]
    assert len(saved) == 3 and any(n.startswith("scanned_") for n in names)
    assert cap.released and len(cap.frames) == 2  # q를 누른 뒤 남은 프레임은 읽지 않음


def test_save_without_document_keeps_only_frame(tmp_path):
    blank = np.zeros((300, 400, 3), np.uint8)
    saved = run_webcam(capture=FakeCapture([blank]), show=False, read_key=keys(ord("s")), out_dir=tmp_path)
    assert [p.name.endswith("_frame.jpg") for p in saved] == [True]


def test_unopened_camera_returns_without_error(tmp_path):
    assert run_webcam(capture=FakeCapture([], opened=False), show=False, out_dir=tmp_path) == []


def test_stream_end_stops_loop(tmp_path):
    cap = FakeCapture([synthetic_document()] * 3)
    assert run_webcam(capture=cap, show=False, read_key=keys(), out_dir=tmp_path) == []
    assert cap.released
