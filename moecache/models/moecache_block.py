"""MoeCache's routed execution with packed projections and CPU/GPU expert splitting."""
import torch

from moecache.models.model import RoutedBlock
from moecache.kernels import moecache_cpu


class MoeCacheBlock(RoutedBlock):
    route_names = ("resident_gpu", "upload_gpu", "cpu", "split_cpu_gpu")

    def forward(self, states):
        ids, weights = self.gate(states)
        flat = states.flatten(0, 1)
        routes = ids.tolist()
        decode = len(routes) == 1
        if decode:
            # Every selected expert consumes the same token. Reuse its input.
            experts = routes[0]
            counts = dict.fromkeys(experts, 1)
            chunks = dict.fromkeys(experts, flat)
            pair = tuple(sorted(experts[:2]))
        else:
            counts = {}
            for row in routes:
                for e in row:
                    counts[e] = counts.get(e, 0) + 1
            experts = sorted(counts)
            order = ids.flatten().argsort()
            packed = flat[order // ids.size(1)]
            chunks = dict(zip(experts, packed.split([counts[e] for e in experts])))
            pair = None

        hit, upload, cpu, split = self.policy.schedule_layer(
            self.index, counts, len(routes), pair, self.profiling)
        for i, group in enumerate((hit, upload, cpu, split)):
            self.routes[i] += len(group)

        host_ids = cpu + split
        host_inputs = {}
        if host_ids:
            if decode:
                host_inputs = dict.fromkeys(host_ids, flat.cpu())
            else:
                host_states = torch.cat([chunks[e] for e in host_ids]).cpu()
                host_inputs = dict(zip(host_ids, host_states.split([counts[e] for e in host_ids])))

        shared = None if self.policy.upload_scratch else self.shared_experts(states)
        output = {}
        for e in hit:
            output[e] = self.policy.resident(self.index, e)(chunks[e])
        if shared is None:
            uploaded, shared = self.policy.upload_batch(
                self.index, upload, chunks, lambda: self.shared_experts(states))
            output.update(uploaded)
        else:
            for e in upload:
                output[e] = self.policy.upload(self.index, e)(chunks[e])
        for e in split:
            self.policy.prefetch_down(self.index, e)
            hidden = self.host_experts[e].hidden(host_inputs[e])
            down = self.policy.stage_down(self.index, e)
            output[e] = down(hidden.to(states.device, non_blocking=True))
        self.policy.prefetch_after(self.index)
        if cpu:
            cpu_experts = [self.host_experts[e] for e in cpu]
            if decode and len(cpu) > 1:
                on_host = moecache_cpu.grouped_full(host_inputs[cpu[0]], cpu_experts)
            else:
                on_host = torch.cat([self.host_experts[e](host_inputs[e]) for e in cpu])
            on_gpu = on_host.to(states.device, non_blocking=True)
            output.update(zip(cpu, on_gpu.split([counts[e] for e in cpu])))

        ordered = torch.cat([output[e] for e in experts])
        if not decode:
            restored = torch.empty_like(ordered)
            restored[order] = ordered
            ordered = restored
        routed = (ordered.view(*ids.shape, -1).float() * weights.unsqueeze(-1)).sum(1)
        return routed.to(states.dtype).view_as(states) + shared
