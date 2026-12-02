"""DeepSeek-V2-Lite chat inference with CPU-resident routed experts."""
import torch
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2MoE


MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"
REVISION = "85864749cd611b4353ce1decdb286193298f64c7"


class RoutedBlock(nn.Module):
    route_names = ("resident_gpu", "upload_gpu", "cpu")

    def __init__(self, original, index, experts):
        super().__init__()
        self.index = index
        self.gate = original.gate
        self.shared_experts = original.shared_experts
        # A plain list keeps pinned expert weights on the host during model.cuda().
        self.host_experts = experts
        self.policy = None
        self.profiling = False
        self.routes = [0] * len(self.route_names)

    def forward(self, states):
        ids, weights = self.gate(states)
        flat = states.flatten(0, 1)
        if flat.size(0) == 1 and self.policy.fast_decode:
            return self._decode_one(states, flat, ids, weights)
        k = ids.size(1)
        expert_count = len(self.host_experts)
        sizes = torch.bincount(ids.flatten(), minlength=expert_count).tolist()
        counts = {i: n for i, n in enumerate(sizes) if n}
        scores = weights.new_zeros(expert_count).scatter_add_(0, ids.flatten(), weights.flatten())
        scores = (scores / ids.size(0)).tolist()

        if self.profiling:
            self.policy.observe(self.index, counts)
        hits, transfers, cpu = self.policy.schedule(self.index, counts, scores)
        for i, group in enumerate((hits, transfers, cpu)):
            self.routes[i] += len(group)

        # Sort once by expert, then restore the router's original top-k order.
        order = ids.flatten().argsort()
        ordered = flat[order // k]
        result = torch.empty_like(ordered)
        chunks = dict(zip(counts, ordered.split(list(counts.values()))))
        dest = dict(zip(counts, result.split(list(counts.values()))))
        # Stage CPU inputs before launching GPU expert kernels so the two
        # devices can execute their assigned experts concurrently.
        cpu_inputs = {}
        if cpu:
            on_host = torch.cat([chunks[e] for e in cpu]).cpu()
            cpu_inputs = dict(zip(cpu, on_host.split([counts[e] for e in cpu])))
        for e in hits:
            dest[e].copy_(self.policy.resident(self.index, e)(chunks[e]))
        for e in transfers:
            dest[e].copy_(self.policy.upload(self.index, e)(chunks[e]))
        self.policy.prefetch_after(self.index)
        if cpu:
            host_output = torch.cat([self.host_experts[e](cpu_inputs[e]) for e in cpu])
            gpu_outputs = host_output.to(states.device).split([counts[e] for e in cpu])
            for e, output in zip(cpu, gpu_outputs):
                dest[e].copy_(output)
        restored = torch.empty_like(result)
        restored[order] = result
        routed = (restored.view(*ids.shape, -1).float() * weights.unsqueeze(-1)).sum(1)
        return routed.to(states.dtype).view_as(states) + self.shared_experts(states)

    def _decode_one(self, states, flat, ids, weights):
        ordered_ids = ids[0].tolist()
        counts = dict.fromkeys(sorted(ordered_ids), 1)
        scores = None
        if self.policy.uses_router_scores:
            scores = [0.0] * len(self.host_experts)
            for expert, score in zip(ordered_ids, weights[0].tolist()):
                scores[expert] = score
        if self.profiling:
            self.policy.observe(self.index, counts)
        hits, transfers, cpu = self.policy.schedule(self.index, counts, scores)
        for i, group in enumerate((hits, transfers, cpu)):
            self.routes[i] += len(group)
        host_input = flat.cpu() if cpu else None
        output = {}
        for expert in hits:
            output[expert] = self.policy.resident(self.index, expert)(flat)
        if transfers and self.policy.uses_router_scores:
            first, *transfers = transfers
            self.policy.enqueue_upload(self.index, first)
            shared = self.shared_experts(states)
            output[first] = self.policy.resident(self.index, first)(flat)
        else:
            shared = self.shared_experts(states)
        for expert in transfers:
            output[expert] = self.policy.upload(self.index, expert)(flat)
        self.policy.prefetch_after(self.index)
        if cpu:
            on_host = torch.cat([self.host_experts[expert](host_input) for expert in cpu])
            output.update(zip(cpu, on_host.to(states.device).split(1)))
        ordered = torch.cat([output[expert] for expert in ordered_ids])
        routed = (ordered.view(*ids.shape, -1).float() * weights.unsqueeze(-1)).sum(1)
        return routed.to(states.dtype).view_as(states) + shared


def load_model(method=None):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, trust_remote_code=False,
        device_map=None, attn_implementation="eager",
    ).eval().requires_grad_(False)
    blocks = []
    for layer in model.model.layers:
        if isinstance(layer.mlp, DeepseekV2MoE):
            experts = list(layer.mlp.experts)
            if method == "MoeCache":
                from moecache.models.moecache_block import MoeCacheBlock
                from moecache.models.moecache_expert import PackedExpert
                experts = [PackedExpert.from_expert(expert) for expert in experts]
                layer.mlp = MoeCacheBlock(layer.mlp, len(blocks), experts)
            else:
                for expert in experts:
                    for param in expert.parameters():
                        param.data = param.data.pin_memory()
                layer.mlp = RoutedBlock(layer.mlp, len(blocks), experts)
            blocks.append(layer.mlp)
    if len(blocks) != 26:
        raise RuntimeError(f"Expected 26 routed MoE blocks, found {len(blocks)}")
    return model.cuda(), blocks
