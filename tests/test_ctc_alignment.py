import unittest

import numpy as np

from tools.validate_ctc_onnx import ctc_forced_align


class CtcForcedAlignTest(unittest.TestCase):
    def test_repeated_tokens_require_a_blank_between_occurrences(self) -> None:
        frame_path = [0, 1, 0, 1, 2, 0]
        logits = np.full((len(frame_path), 4), -10.0, dtype=np.float32)
        for frame, token_id in enumerate(frame_path):
            logits[frame, token_id] = 10.0

        spans = ctc_forced_align(logits, [1, 1, 2], blank_id=0)

        self.assertEqual(
            [(span["token_id"], span["start_frame"], span["end_frame"]) for span in spans],
            [(1, 1, 2), (1, 3, 4), (2, 4, 5)],
        )

    def test_repeated_text_fails_when_audio_has_too_few_frames(self) -> None:
        logits = np.zeros((2, 4), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "needs at least 3 frames"):
            ctc_forced_align(logits, [1, 1], blank_id=0)


if __name__ == "__main__":
    unittest.main()
