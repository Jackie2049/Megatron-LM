# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from megatron.core.transformer.transformer_config import TransformerConfig


class TestTransformerConfig:
    def test_num_query_groups_divides_num_attention_heads(self):
        config = TransformerConfig(
            num_layers=2, hidden_size=128, num_attention_heads=32, num_query_groups=8
        )
        assert config.num_query_groups == 8

    def test_num_query_groups_defaults_to_num_attention_heads(self):
        config = TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=32)
        assert config.num_query_groups == 32

    def test_num_query_groups_not_dividing_num_attention_heads_raises(self):
        with pytest.raises(ValueError, match="must be a multiple of num_query_groups"):
            TransformerConfig(
                num_layers=2, hidden_size=128, num_attention_heads=32, num_query_groups=5
            )

    def test_num_query_groups_larger_than_num_attention_heads_raises(self):
        with pytest.raises(ValueError, match="must be a multiple of num_query_groups"):
            TransformerConfig(
                num_layers=2, hidden_size=128, num_attention_heads=4, num_query_groups=8
            )

    def test_zero_num_query_groups_is_allowed_as_sentinel(self):
        # num_query_groups == 0 is a sentinel ("same as num_attention_heads") relied upon by
        # minimal configs where num_attention_heads defaults to 0; it must not be rejected.
        config = TransformerConfig(num_layers=1, kv_channels=1)
        assert config.num_query_groups == 0

        config = TransformerConfig(
            num_layers=2, hidden_size=128, num_attention_heads=2, num_query_groups=0
        )
        assert config.num_query_groups == 0
