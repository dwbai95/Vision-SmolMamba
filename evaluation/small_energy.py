import math
import torch
from torch import nn
from .energy_audit import counts, STEM_CONVS, SPIKE_CONVS, MAC, AC


class Energy:
    """Count exactly 0/1 inputs, using only valid logical positions for the SOP rates.

    Count the first convolution on every distinct frame. Selective scan uses
    (9*k*d*N + k*d)/2 MAC equivalents, including both directions and D-skip.
    The remaining SSM projections also run once after temporal averaging.
    """

    def __init__(self, model, cfg):
        self.model = model
        self.T = model.T
        self.repeats = self.T if cfg["event"] else 1
        self.side = cfg["resolution"]
        self.names = [f"patch_embed.{op}" for op in STEM_CONVS]
        self.names += [f"layers.{i}.{op}" for i in range(2) for op in SPIKE_CONVS]
        self.names.append("head")
        analog = {"patch_embed.proj_conv", "layers.0.out_proj_conv", "layers.1.out_proj_conv"}
        modules = {
            k for k, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear))
        }
        assert modules == analog | set(self.names) and len(self.names) == 15
        self.stats = torch.zeros(len(self.names), 5, dtype=torch.long, device="cuda")
        self.spatial = {}
        self.frames = 0
        self.handles = [model.patch_embed.proj_conv.register_forward_hook(self.projected)]
        for i, name in enumerate(self.names):
            self.handles.append(
                model.get_submodule(name).register_forward_hook(self.observe(i, name))
            )

    def projected(self, mod, args, out):
        assert tuple(out.shape[-2:]) == (self.side, self.side)
        self.frames += len(out)

    def observe(self, i, name):
        def record(m, args, out):
            x = args[0]
            self.stats[i, :3].add_(counts(x))
            self.stats[i, 3].add_(x.numel())
            if name == "head":
                assert x.ndim == 3 and x.size(0) == self.T
                self.stats[i, 4].add_(x.size(1))
            else:
                assert x.size(0) % self.T == 0
                self.stats[i, 4].add_(x.size(0) // self.T)
            if isinstance(m, nn.Conv2d):
                assert x.shape[-2:] == out.shape[-2:]
                self.spatial[name] = out.size(-2) * out.size(-1)

        return record

    def close(self):
        for handle in self.handles:
            handle.remove()

    def finish(self, n, kept):
        assert self.frames == n * self.repeats and len(self.spatial) == 4
        rows = dict(zip(self.names, self.stats.tolist()))
        layers = {}

        def analog(name, positions, weight):
            mac = positions * weight / n
            layers[name] = dict(kind="MAC", positions=positions, mac_per_sample=mac, mj=mac * MAC)
            return mac * MAC

        def sop(name, positions):
            layer = self.model.get_submodule(name)
            channels = layer.in_features if name == "head" else layer.in_channels
            ones, bad, gt1, elements, seen = rows[name]
            sites = self.T * positions * channels
            assert seen == n and 0 <= ones <= sites <= elements and sites > 0, (
                name,
                rows[name],
                sites,
                n,
            )
            assert bad == gt1 == 0, (name, rows[name])
            rate = ones / sites
            # Under the layer-wise protocol the dense weight count already
            # includes groups, kernel area and the projection's input width.
            ops = rate * self.T * positions * layer.weight.numel() / n
            assert math.isclose(ops, ones * layer.weight.numel() / channels / n, rel_tol=1e-12)
            layers[name] = dict(
                kind="SOP",
                positions=positions,
                events=ones,
                valid_sites=sites,
                checked_elements=elements,
                images=seen,
                gt1=gt1,
                non_binary=bad,
                rate=rate,
                sop_per_sample=ops,
                mj=ops * AC,
            )
            return ops * AC

        first = analog(
            "patch_embed.proj_conv",
            self.frames * self.side**2,
            self.model.patch_embed.proj_conv.weight.numel(),
        )
        stem_sop = sum(sop(k, n * spatial) for k, spatial in self.spatial.items())
        block = []
        for i, m in enumerate(self.model.layers):
            prefix = f"layers.{i}."
            before = n * 64 if i == 0 else kept[i - 1]
            ac = sum(
                sop(prefix + op, before if op == "in_proj_conv" else kept[i]) for op in SPIKE_CONVS
            )
            d = m.dim * m.k_group
            mac = sum(
                analog(prefix + op, kept[i], cost)
                for op, cost in (
                    ("x_proj", m.x_proj_weight.numel()),
                    ("dt_proj", m.dt_projs_weight.numel()),
                    ("bidirectional_scan_with_D", (9 * d * m.d_state + d) / 2),
                    ("out_proj_conv", m.out_proj_conv.weight.numel()),
                )
            )
            block.append(dict(block=i + 1, ac_mj=ac, analog_mac_mj=mac, total_mj=ac + mac))
        head = sop("head", n)
        all_ac = sum(b["ac_mj"] for b in block)
        all_mac = sum(b["analog_mac_mj"] for b in block)
        total = first + stem_sop + all_ac + all_mac + head
        assert len(layers) == 24 and math.isclose(total, sum(l["mj"] for l in layers.values()))
        return dict(
            technology_nm=45,
            mac_pj=MAC * 1e9,
            ac_pj=AC * 1e9,
            unit="mJ per sample",
            samples=n,
            steps=self.T,
            first_conv_steps=self.repeats,
            spiking_layers=len(rows),
            checked_elements=sum(row[3] for row in rows.values()),
            non_binary=sum(row[1] for row in rows.values()),
            gt1=sum(row[2] for row in rows.values()),
            stem_proj_conv_mac_mj=first,
            stem_sop_mj=stem_sop,
            stem_mj=first + stem_sop,
            blocks_ac_mj=all_ac,
            blocks_analog_mac_mj=all_mac,
            blocks=block,
            head_sop_mj=head,
            total_mj=total,
            layers=layers,
        )
