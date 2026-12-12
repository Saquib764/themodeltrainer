import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from torch.optim import AdamW

from config import _parse_model_preset, load_config
from expand.expand_routers import expand_router_weights, main
from model import build_model, model_settings_from_checkpoint
from train import _param_groups


class RouterExpansionTest(unittest.TestCase):
    def test_append_one_router_per_core_layer_and_resume(self):
        torch.manual_seed(7)
        preset = {
            "d_model": 8, "d_ff": 16, "n_head": 2, "seq_len": 4,
            "prelude": {"layers": 1}, "coda": {"layers": 1},
            "cores": [
                {"layers": 2, "loops_train": [2, 4], "num_routers": 3},
                {"layers": 3, "loops_train": [1, 5]},
            ],
            "moe": {"num_experts": 16, "top_k": 2, "num_routers": 2},
        }
        source = build_model(_parse_model_preset("stage_a", preset))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump({
                "model": "stage_a", "models": {"stage_a": preset}, "data": {},
                "train": {"session_dir": "train", "steps": 10, "batch_size": 1, "learning_rate": 0.001},
            }))
            cfg = load_config(path)
            opt = AdamW(_param_groups(source, cfg), amsgrad=True)
            src_params = dict(source.named_parameters())
            existing = ("cores.0.stack.blocks.0.mlp.routers.2.weight", "embed.weight")
            for name in existing:
                src_params[name].grad = torch.full_like(src_params[name], 0.25)
            opt.step()
            ckpt = root / "last.pt"
            torch.save({
                "model": source.state_dict(), "optimizer": opt.state_dict(), "step": 25,
                "cores": preset["cores"], "moe": preset["moe"], "infer_core_loops": [4, 5],
            }, ckpt)
            main([
                "--config", str(path), "--checkpoint", str(ckpt),
                "--source-preset", "stage_a", "--target-preset", "stage_b", "--write-config",
            ])
            result = torch.load(root / "last_stage_b.pt", weights_only=True)
            original = torch.load(ckpt, weights_only=True)
            saved = yaml.safe_load(path.read_text())

        self.assertEqual(original["moe"]["num_routers"], 2)
        self.assertEqual(saved["model"], "stage_a")
        self.assertEqual(saved["models"]["stage_a"], preset)
        self.assertEqual(saved["infer"]["core_loops"]["stage_b"], [4, 5])
        target_cfg = _parse_model_preset("stage_b", saved["models"]["stage_b"])
        self.assertEqual(model_settings_from_checkpoint(result, cfg).cores, target_cfg.cores)
        self.assertEqual(target_cfg.moe.num_routers, 3)
        self.assertEqual([spec.num_routers for spec in target_cfg.cores], [4, None])
        self.assertEqual((target_cfg.moe.num_experts, target_cfg.moe.top_k), (16, 2))
        self.assertEqual(result["step"], 25)
        for key, tensor in original["model"].items():
            self.assertTrue(torch.equal(result["model"][key], tensor))

        target = build_model(target_cfg, infer_core_loops=tuple(result["infer_core_loops"])).eval()
        target.load_state_dict(result["model"], strict=True)
        for block in (*target.prelude.blocks, *target.coda.blocks):
            self.assertEqual(len(block.mlp.routers), 1)
        target_opt = AdamW(_param_groups(target, cfg))
        target_opt.load_state_dict(result["optimizer"])
        dst_params = dict(target.named_parameters())
        for name in existing:
            for key, value in opt.state[src_params[name]].items():
                torch.testing.assert_close(target_opt.state[dst_params[name]][key], value)

        added = set(result["model"]) - set(original["model"])
        self.assertEqual(len(added), 5)
        calls = {}
        for core, old_count in enumerate((3, 2)):
            for layer, block in enumerate(target.cores[core].stack.blocks):
                self.assertEqual(len(block.mlp.routers), old_count + 1)
                prefix = f"cores.{core}.stack.blocks.{layer}.mlp.routers."
                name = f"{prefix}{old_count}.weight"
                self.assertIn(name, added)
                copied = dst_params[name]
                last = src_params[f"{prefix}{old_count - 1}.weight"]
                relative_sigma = (copied - last).std(correction=0) / last.std(correction=0)
                self.assertAlmostEqual(relative_sigma.item(), 0.01, delta=0.003)
                self.assertTrue(all(not torch.count_nonzero(v) for v in target_opt.state[copied].values()))
                copied.grad = torch.ones_like(copied)
                calls[(core, layer)] = []
                for i, router in enumerate(block.mlp.routers):
                    router.register_forward_hook(
                        lambda _m, _in, _out, i=i, key=(core, layer): calls[key].append(i)
                    )
        with torch.no_grad():
            target(torch.zeros(1, 4, dtype=torch.long))
        for (core, _), route in calls.items():
            self.assertEqual(route, [0, 1, 2, 3] if core == 0 else [0, 1, 2, 2, 2])
        target_opt.step()
        self.assertTrue(all(target_opt.state[dst_params[name]]["step"].item() == 1 for name in added))

    def test_noise_is_reproducible_and_prelude_is_not_copied(self):
        router = "cores.0.stack.blocks.0.mlp.routers."
        original = {
            f"{router}0.weight": torch.arange(24, dtype=torch.float32).reshape(4, 6),
            "prelude.blocks.0.mlp.routers.0.weight": torch.ones(4, 6),
        }
        key = f"{router}1.weight"
        a = expand_router_weights(original, core_router_counts=(1,), seed=4)
        b = expand_router_weights(original, core_router_counts=(1,), seed=4)
        c = expand_router_weights(original, core_router_counts=(1,), seed=5)
        self.assertEqual(set(a) - set(original), {key})
        self.assertTrue(torch.equal(a[key], b[key]))
        self.assertFalse(torch.equal(a[key], c[key]))
