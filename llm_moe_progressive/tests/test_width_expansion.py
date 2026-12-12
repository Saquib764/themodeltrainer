import unittest
from types import SimpleNamespace

import torch
from torch.optim import AdamW

from config import _parse_model_preset
from expand.expand_width import expand_checkpoint_payload_width, expand_parameter_tensor, expand_width_preset_dict
from model import build_model, validate_checkpoint_arch
from train import _param_groups


class WidthExpansionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.preset = {
            "d_model": 8, "d_ff": 12, "n_head": 2, "seq_len": 4, "bias": True,
            "prelude": {"layers": 1}, "coda": {"layers": 1},
            "moe": {"num_experts": 16, "top_k": 2, "num_routers": 2},
            "cores": [{"layers": 1, "loops_train": [2, 3], "num_routers": 3}],
        }
        self.train_cfg = SimpleNamespace(train=SimpleNamespace(
            learning_rate=0.001, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, decay_embeddings=False,
        ))

    def _expand(self, payload, target_preset):
        return expand_checkpoint_payload_width(
            payload, target_preset_name="target", source_preset_name="source",
            models_block={"source": self.preset, "target": target_preset}, cfg=self.train_cfg, infer_section={},
        )

    def test_moe_checkpoint_preserves_expert_outputs_and_router_logits(self):
        source_cfg = _parse_model_preset("source", self.preset)
        source = build_model(source_cfg).eval()
        optimizer = AdamW(_param_groups(source, self.train_cfg))
        prefix = "cores.0.stack.blocks.0.mlp."
        source_params = dict(source.named_parameters())
        transforms = {
            "experts.0.up.weight": lambda t: torch.cat([t, t], dim=1) / 2,
            "experts.0.up.bias": lambda t: t,
            "experts.0.down.weight": lambda t: torch.cat([t, t], dim=0),
            "experts.0.down.bias": lambda t: torch.cat([t, t]),
            "routers.2.weight": lambda t: torch.cat([t, t], dim=1) / 2,
        }
        for suffix in transforms:
            param = source_params[prefix + suffix]
            param.grad = torch.linspace(0.1, 0.2, param.numel()).reshape_as(param)
        optimizer.step()

        payload = {
            "model": source.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cores": self.preset["cores"],
        }
        target_preset = expand_width_preset_dict(self.preset, merged=self.preset)
        self.assertEqual((target_preset["d_model"], target_preset["d_ff"], target_preset["n_head"]), (16, 12, 4))
        expanded = self._expand(payload, target_preset)
        target_cfg = _parse_model_preset("target", target_preset)
        validate_checkpoint_arch(expanded, SimpleNamespace(model=target_cfg))
        target = build_model(target_cfg).eval()
        target.load_state_dict(expanded["model"], strict=True)
        target_params = dict(target.named_parameters())
        target_optimizer = AdamW(_param_groups(target, self.train_cfg))
        target_optimizer.load_state_dict(expanded["optimizer"])
        for suffix, transform in transforms.items():
            src_param = source_params[prefix + suffix]
            dst_param = target_params[prefix + suffix]
            torch.testing.assert_close(dst_param, transform(src_param))
            for key, value in optimizer.state[src_param].items():
                expected = value if key == "step" else transform(value)
                torch.testing.assert_close(target_optimizer.state[dst_param][key], expected)

        x = torch.randn(2, 4, source_cfg.d_model)
        doubled = torch.cat([x, x], dim=-1)
        pairs = [
            (source.prelude.blocks[0].mlp, target.prelude.blocks[0].mlp, 1),
            (source.cores[0].stack.blocks[0].mlp, target.cores[0].stack.blocks[0].mlp, 3),
            (source.coda.blocks[0].mlp, target.coda.blocks[0].mlp, 1),
        ]
        with torch.no_grad():
            for src_moe, dst_moe, n_routers in pairs:
                self.assertEqual(len(dst_moe.routers), n_routers)
                self.assertEqual(len(dst_moe.experts), 16)
                for i in range(n_routers):
                    torch.testing.assert_close(dst_moe.routers[i](doubled), src_moe.routers[i](x))
                    src_y, src_aux = src_moe(x, loop_idx=i)
                    dst_y, dst_aux = dst_moe(doubled, loop_idx=i)
                    torch.testing.assert_close(dst_y, torch.cat([src_y, src_y], dim=-1))
                    torch.testing.assert_close(dst_aux, src_aux)

        continued_param = target_params[prefix + "experts.0.down.weight"]
        continued_param.grad = torch.ones_like(continued_param)
        target_optimizer.step()
        self.assertEqual(target_optimizer.state[continued_param]["step"].item(), 2)

    def test_gate_projection_and_bias(self):
        base = "cores.0.stack.blocks.0.mlp.experts.15.gate."
        weight = torch.randn(12, 8)
        bias = torch.randn(12)
        for tensor, suffix, expected in (
            (weight, "weight", torch.cat([weight, weight], dim=1) / 2),
            (bias, "bias", bias),
        ):
            expanded = expand_parameter_tensor(base + suffix, tensor, vocab_size=50257, source_d_model=8)
            torch.testing.assert_close(expanded, expected)

    def test_dense_still_doubles_d_ff(self):
        del self.preset["moe"]
        source = build_model(_parse_model_preset("source", self.preset))
        target_preset = expand_width_preset_dict(self.preset, merged=self.preset)
        self.assertEqual(target_preset["d_ff"], 24)
        expanded = self._expand({"model": source.state_dict()}, target_preset)
        target = build_model(_parse_model_preset("target", target_preset))
        target.load_state_dict(expanded["model"], strict=True)
        weight = source.prelude.blocks[0].mlp.up.weight
        torch.testing.assert_close(target.prelude.blocks[0].mlp.up.weight, torch.block_diag(weight, weight))

    def test_rejects_doubled_d_ff_for_existing_moe_target(self):
        source = build_model(_parse_model_preset("source", self.preset))
        target = expand_width_preset_dict(self.preset, merged=self.preset)
        target["d_ff"] *= 2
        with self.assertRaisesRegex(ValueError, "unchanged per-expert width"):
            self._expand({"model": source.state_dict()}, target)
