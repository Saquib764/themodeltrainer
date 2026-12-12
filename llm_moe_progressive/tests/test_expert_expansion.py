import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from torch.optim import AdamW

from config import _parse_model_preset, load_config
from expand.expand_experts import expand_expert_weights, main
from model import build_model, model_settings_from_checkpoint, validate_checkpoint_arch
from train import _param_groups


class ExpertExpansionTest(unittest.TestCase):
    def test_expand_32_experts_checkpoint_and_resume(self):
        torch.manual_seed(7)
        preset = {
            "d_model": 8, "d_ff": 16, "n_head": 2, "seq_len": 4, "bias": True,
            "prelude": {"layers": 1}, "coda": {"layers": 1},
            "cores": [{"layers": 1, "loops_train": [2, 3], "num_routers": 3}],
            "moe": {"num_experts": 32, "top_k": 2, "num_routers": 2},
        }
        source_cfg = _parse_model_preset("stage_a", preset)
        source = build_model(source_cfg).eval()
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
            prefix = "cores.0.stack.blocks.0.mlp."
            old_expert = prefix + "experts.0.up.weight"
            old_router = prefix + "routers.2.weight"
            for name in (old_expert, old_router, "embed.weight"):
                p = src_params[name]
                p.grad = torch.linspace(0.1, 0.2, p.numel()).reshape_as(p)
            opt.step()
            checkpoint = root / "last.pt"
            torch.save({
                "model": source.state_dict(), "optimizer": opt.state_dict(), "n_head": 2,
                "step": 25, "cores": preset["cores"], "moe": preset["moe"], "infer_core_loops": [3],
            }, checkpoint)
            main([
                "--config", str(path), "--checkpoint", str(checkpoint),
                "--source-preset", "stage_a", "--target-preset", "stage_b", "--write-config",
            ])
            result = torch.load(root / "last_stage_b.pt", weights_only=True)
            unmodified = torch.load(checkpoint, weights_only=True)
            saved_config = yaml.safe_load(path.read_text())

        self.assertEqual(unmodified["moe"]["num_experts"], 32)
        self.assertEqual(saved_config["model"], "stage_a")
        self.assertEqual(saved_config["infer"]["core_loops"]["stage_b"], [3])
        target_cfg = _parse_model_preset("stage_b", saved_config["models"]["stage_b"])
        self.assertEqual((target_cfg.moe.num_experts, target_cfg.moe.top_k), (64, 4))
        target = build_model(target_cfg).eval()
        target.load_state_dict(result["model"], strict=True)
        self.assertEqual(model_settings_from_checkpoint(result, cfg).cores, target_cfg.cores)
        validate_checkpoint_arch(unmodified, cfg)
        self.assertEqual(result["step"], 25)

        ratios = []
        for name, old in unmodified["model"].items():
            new = result["model"][name]
            if ".mlp.routers." in name:
                self.assertTrue(torch.equal(new, torch.cat([old, old])))
            else:
                self.assertTrue(torch.equal(new, old))
            if ".mlp.experts." in name:
                left, expert_suffix = name.split(".experts.")
                idx, suffix = expert_suffix.split(".", 1)
                copied = result["model"][f"{left}.experts.{int(idx) + 32}.{suffix}"]
                if suffix.endswith("weight"):
                    ratios.append(((copied - old).std(correction=0) / old.std(correction=0)).item())
                else:
                    self.assertTrue(torch.equal(copied, old))
        self.assertAlmostEqual(sum(ratios) / len(ratios), 0.01, delta=0.0005)

        dst_opt = AdamW(_param_groups(target, cfg))
        dst_opt.load_state_dict(result["optimizer"])
        dst_params = dict(target.named_parameters())
        for name in (old_router, old_expert, "embed.weight"):
            for key, old in opt.state[src_params[name]].items():
                expected = torch.cat([old, old]) if name == old_router and old.ndim else old
                torch.testing.assert_close(dst_opt.state[dst_params[name]][key], expected)
        fresh = dst_params[prefix + "experts.63.down.weight"]
        self.assertTrue(all(not torch.count_nonzero(v) for v in dst_opt.state[fresh].values()))
        fresh.grad = torch.ones_like(fresh)
        dst_opt.step()
        self.assertEqual(dst_opt.state[fresh]["step"].item(), 1)

        layer = target.cores[0].stack.blocks[0].mlp
        x = torch.zeros(1, 2, 8)
        x[..., 0] = 1
        called = []
        hooks = [
            expert.register_forward_hook(lambda _m, _in, _out, i=i: called.append(i))
            for i, expert in enumerate(layer.experts)
        ]
        with torch.no_grad():
            # Make the original top-2 distinct so the expanded top-4 has both pairs.
            layer.routers[2].weight[:, 0] = torch.arange(32).repeat(2)
            y, _ = layer(x, loop_idx=4)
        self.assertEqual(called, [30, 31, 62, 63])
        for hook in hooks:
            hook.remove()
        gate = torch.softmax(torch.tensor([30., 31.]), dim=0) * 0.5
        with torch.no_grad():
            expected = sum(layer.experts[i](x) * gate[i % 2] for i in called)
        torch.testing.assert_close(y, expected)

    def test_noise_is_reproducible_and_seeded(self):
        name = "prelude.blocks.0.mlp.experts.0.up.weight"
        copied = name.replace(".experts.0.", ".experts.16.")
        state = {name: torch.arange(24, dtype=torch.float32).reshape(4, 6)}
        a = expand_expert_weights(state, n_experts=16, seed=2)
        b = expand_expert_weights(state, n_experts=16, seed=2)
        c = expand_expert_weights(state, n_experts=16, seed=3)
        self.assertTrue(torch.equal(a[copied], b[copied]))
        self.assertFalse(torch.equal(a[copied], c[copied]))
