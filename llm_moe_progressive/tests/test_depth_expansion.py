import io
import unittest
from dataclasses import asdict
from types import SimpleNamespace

import torch
from torch.optim import AdamW

from config import _parse_model_preset
from expand.expand_core_layers import expand_checkpoint_payload_core_layer, expand_core_layers_preset_dict
from expand.expand_depth import expand_checkpoint_payload, expand_preset_dict
from model import build_model, model_settings_from_checkpoint, validate_checkpoint_arch
from train import _param_groups


class DepthExpansionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            train=SimpleNamespace(
                learning_rate=0.001, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, decay_embeddings=False,
            ),
        )
        self.source_preset = {
            "d_model": 8, "d_ff": 16, "n_head": 2, "seq_len": 4, "bias": True,
            "prelude": {"layers": 1}, "coda": {"layers": 1},
            "moe": {"num_experts": 16, "top_k": 2, "num_routers": 2},
            "cores": [
                {"layers": 3, "loops_train": [1, 3], "num_routers": 3},
                {"layers": 1, "loops_train": [1, 2]},
            ],
        }

    def _fixture(self):
        settings = _parse_model_preset("source", self.source_preset)
        source = build_model(settings)
        optimizer = AdamW(_param_groups(source, self.cfg), amsgrad=True)
        with torch.no_grad():
            for name, param in source.named_parameters():
                param.fill_(0.25)
                # Exercise sparse state: these experts and routers have never received gradients.
                if ".experts.15." not in name and ".routers.2." not in name:
                    param.grad = torch.full_like(param, 0.5)
        optimizer.step()
        payload = {
            "model": source.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_size": "source",
            "step": 19,
            "prelude": self.source_preset["prelude"],
            "coda": self.source_preset["coda"],
            "cores": self.source_preset["cores"],
            "moe": asdict(settings.moe),
        }
        return source, optimizer, payload

    def _check_expanded(self, expanded, target_preset, source, source_opt, source_for_target):
        serialized = io.BytesIO()
        torch.save(expanded, serialized)
        serialized.seek(0)
        expanded = torch.load(serialized, weights_only=True)
        settings = _parse_model_preset("target", target_preset)
        cfg = SimpleNamespace(model=settings)
        validate_checkpoint_arch(expanded, cfg)
        self.assertEqual(model_settings_from_checkpoint(expanded, cfg).cores, settings.cores)
        model = build_model(settings)
        model.load_state_dict(expanded["model"], strict=True)
        optimizer = AdamW(_param_groups(model, self.cfg))
        optimizer.load_state_dict(expanded["optimizer"])
        self.assertTrue(all(group["amsgrad"] for group in optimizer.param_groups))
        self.assertEqual(expanded["step"], 19)
        if settings.moe.enabled:
            for block in (*model.prelude.blocks, *model.coda.blocks):
                self.assertEqual(len(block.mlp.routers), 1)

        source_params = dict(source.named_parameters())
        copied_down_count = 0
        fresh = []
        for name, param in model.named_parameters():
            src_name, is_copy = source_for_target(name)
            src_param = source_params[src_name]
            old_slot = source_opt.state.get(src_param)
            new_slot = optimizer.state.get(param)
            zero_down = is_copy and ".mlp.experts." in name and ".down." in name
            zero_attn = is_copy and ".attn.out_proj." in name
            copied_down_count += zero_down
            torch.testing.assert_close(param, torch.zeros_like(param) if zero_down or zero_attn else src_param)

            if is_copy:
                self.assertEqual(set(new_slot), {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"})
                for value in new_slot.values():
                    self.assertEqual(torch.count_nonzero(value).item(), 0)
                if old_slot is None:
                    fresh.append(param)
            elif old_slot is None:
                self.assertIsNone(new_slot)
            else:
                for key, value in old_slot.items():
                    self.assertTrue(torch.equal(new_slot[key], value))
        if settings.moe.enabled:
            self.assertTrue(fresh)
            for param in fresh:
                param.grad = torch.ones_like(param)
            optimizer.step()
            self.assertTrue(all(optimizer.state[param]["step"].item() == 1 for param in fresh))
        return copied_down_count

    def test_duplicate_cores(self):
        source, opt, payload = self._fixture()
        target = expand_preset_dict(self.source_preset)
        expanded = expand_checkpoint_payload(
            payload, target_preset_name="target", target_cores_yaml=target["cores"], source_n_cores=2,
            infer_loops=[2, 1], cfg=self.cfg, source_preset_name="source",
            models_block={"source": self.source_preset, "target": target}, infer_section={},
        )

        def source_for_target(name):
            root, _, rest = name.partition(".")
            if root != "cores":
                return name, False
            index, suffix = rest.split(".", 1)
            return f"cores.{int(index) // 2}.{suffix}", index in ("1", "3")

        self.assertEqual(self._check_expanded(expanded, target, source, opt, source_for_target), 4 * 16 * 2)

    def test_insert_layer_preserves_shifted_state(self):
        for use_moe in (True, False):
            with self.subTest(use_moe=use_moe):
                if not use_moe:
                    self.source_preset.pop("moe")
                    self.source_preset["cores"][0].pop("num_routers")
                source, opt, payload = self._fixture()
                target = expand_core_layers_preset_dict(self.source_preset, merged=self.source_preset, core_index=0)
                expanded = expand_checkpoint_payload_core_layer(
                    payload, target_preset_name="target", source_preset_name="source", core_index=0,
                    models_block={"source": self.source_preset, "target": target}, cfg=self.cfg, infer_section={},
                )

                def source_for_target(name):
                    if name.startswith("cores.0.stack.blocks.2."):
                        return name.replace("blocks.2.", "blocks.1.", 1), True
                    if name.startswith("cores.0.stack.blocks.3."):
                        return name.replace("blocks.3.", "blocks.2.", 1), False
                    return name, False

                count = self._check_expanded(expanded, target, source, opt, source_for_target)
                self.assertEqual(count, 16 * 2 if use_moe else 0)
