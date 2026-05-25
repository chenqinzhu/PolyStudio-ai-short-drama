import os
import unittest
from unittest.mock import patch

from app.services.long_video_storyboard_generator import (
    STORYBOARD_MAX_TOKENS_DEFAULT,
    get_storyboard_max_tokens,
    resolve_storyboard_max_tokens,
    _storyboard_max_tokens_retry_candidates,
)


class LongVideoStoryboardMaxTokensTest(unittest.TestCase):
    def test_default_max_tokens_is_32768(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LONG_VIDEO_STORYBOARD_MAX_TOKENS", None)
            self.assertEqual(STORYBOARD_MAX_TOKENS_DEFAULT, 32768)
            self.assertGreater(get_storyboard_max_tokens(), 8192)
            self.assertEqual(get_storyboard_max_tokens(), 32768)

    def test_env_override(self):
        with patch.dict(os.environ, {"LONG_VIDEO_STORYBOARD_MAX_TOKENS": "24576"}, clear=False):
            self.assertEqual(get_storyboard_max_tokens(), 24576)

    def test_provider_cap_limits_configured_value(self):
        env = {
            "LONG_VIDEO_STORYBOARD_MAX_TOKENS": "32768",
            "LONG_VIDEO_STORYBOARD_MAX_TOKENS_VOLCANO": "16384",
            "LLM_PROVIDER": "volcano",
        }
        with patch.dict(os.environ, env, clear=False):
            self.assertEqual(resolve_storyboard_max_tokens(), 16384)

    def test_retry_candidates_include_downgrades(self):
        candidates = _storyboard_max_tokens_retry_candidates(32768)
        self.assertEqual(candidates[0], 32768)
        self.assertIn(16384, candidates)
        self.assertIn(8192, candidates)


if __name__ == "__main__":
    unittest.main()
