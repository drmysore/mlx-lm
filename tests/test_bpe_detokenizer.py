# Copyright © 2026 Apple Inc.

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


def _load_tokenizer_utils():
    try:
        from mlx_lm import tokenizer_utils

        return tokenizer_utils
    except ModuleNotFoundError:
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(
            register=lambda *args, **kwargs: None
        )
        transformers.PreTrainedTokenizerFast = type("PreTrainedTokenizerFast", (), {})

        tok_base = types.ModuleType("transformers.tokenization_utils_base")
        tok_base.PreTrainedTokenizerBase = object

        mlx_lm_pkg = types.ModuleType("mlx_lm")
        mlx_lm_pkg.__path__ = []
        plugins_pkg = types.ModuleType("mlx_lm.plugins")
        plugins_pkg.__path__ = []
        discovery = types.ModuleType("mlx_lm.plugins.discovery")
        discovery.TOOL_PARSERS = None
        discovery.UnknownNameError = type("UnknownNameError", (ValueError,), {})

        stubs = {
            "transformers": transformers,
            "transformers.tokenization_utils_base": tok_base,
            "mlx_lm": mlx_lm_pkg,
            "mlx_lm.plugins": plugins_pkg,
            "mlx_lm.plugins.discovery": discovery,
        }
        module_path = Path(__file__).resolve().parents[1] / "mlx_lm" / "tokenizer_utils.py"
        spec = importlib.util.spec_from_file_location("_mlx_lm_tokenizer_utils_test", module_path)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
        return module


_tokenizer_utils = _load_tokenizer_utils()
BPEStreamingDetokenizer = _tokenizer_utils.BPEStreamingDetokenizer
_byte_encoder = {v: k for k, v in _tokenizer_utils._byte_decoder().items()}


class _DummyTokenizer:
    def __init__(self, tokens):
        self._tokens = list(tokens)

    def __len__(self):
        return len(self._tokens)

    def convert_ids_to_tokens(self, ids):
        return [self._tokens[i] for i in ids]


class TestBPEStreamingDetokenizer(unittest.TestCase):
    def _detokenize(self, tokens):
        detokenizer = BPEStreamingDetokenizer(_DummyTokenizer(tokens))
        text = ""
        for token_id in range(len(tokens)):
            detokenizer.add_token(token_id)
            text += detokenizer.last_segment
        detokenizer.finalize()
        text += detokenizer.last_segment
        return text

    def test_nul_byte_decodes_as_nul(self):
        nul = _byte_encoder[0]
        self.assertEqual(self._detokenize([nul]), "\x00")
        self.assertEqual(self._detokenize([nul + "a"]), "\x00a")
        self.assertEqual(self._detokenize(["a", nul, "b"]), "a\x00b")

    def test_all_single_bytes_except_leading_space(self):
        for byte_val in range(256):
            if byte_val == 32:
                # Leading space trimming is handled separately by _maybe_trim_space.
                continue
            with self.subTest(byte=byte_val):
                expected = bytes([byte_val]).decode("utf-8", "replace")
                self.assertEqual(self._detokenize([_byte_encoder[byte_val]]), expected)

    def test_finalize_with_non_byte_mapped_char_and_partial_utf8(self):
        partial_utf8 = _byte_encoder[0xC3]
        self.assertEqual(self._detokenize(["中" + partial_utf8]), "中\ufffd")

    def test_finalize_with_trailing_non_byte_mapped_char_and_nul(self):
        nul = _byte_encoder[0]
        partial_utf8 = _byte_encoder[0xC3]
        self.assertEqual(
            self._detokenize([nul + "中" + partial_utf8]), "\x00中\ufffd"
        )

    def test_multibyte_utf8_streams_across_tokens(self):
        encoded = "こんにちは".encode("utf-8")
        tokens = [_byte_encoder[b] for b in encoded]
        self.assertEqual(self._detokenize(tokens), "こんにちは")

    def test_reset_clears_state(self):
        nul = _byte_encoder[0]
        detokenizer = BPEStreamingDetokenizer(_DummyTokenizer([nul, "x"]))
        detokenizer.add_token(0)
        detokenizer.finalize()
        self.assertEqual(detokenizer.text, "\x00")

        detokenizer.reset()
        detokenizer.add_token(1)
        detokenizer.finalize()
        self.assertEqual(detokenizer.text, "x")
        self.assertEqual(detokenizer.tokens, [1])


if __name__ == "__main__":
    unittest.main()
