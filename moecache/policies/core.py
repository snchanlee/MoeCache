"""Cache policies adapted from the MoE cache baselines for DeepSeek-V2-Lite."""
from copy import deepcopy

import torch


class BaseCache:
    """Stream each requested expert into a GPU slot and execute it there."""

    fast_decode = False
    uses_router_scores = False

    def __init__(self, layers, slots_per_layer, timing):
        self.layers = layers
        self.timing = timing
        self.width = slots_per_layer
        size = slots_per_layer * len(layers)
        template = layers[0][0]
        slot_bytes = sum(p.numel() * p.element_size() for p in template.parameters())
        if size * slot_bytes >= torch.cuda.mem_get_info()[0]:
            raise ValueError("The requested expert slots exceed free VRAM. Reduce --slots-per-layer.")
        self.slots = [deepcopy(template).cuda() for _ in range(size)]
        self.copy_stream = torch.cuda.Stream()
        self.events = [None] * size
        self.locations = {}
        self.owners = [None] * size
        self.prefetched = set()
        self.prefetch_uploads = self.prefetch_hits = 0

    def observe(self, layer, counts):
        pass

    def prime(self):
        pass

    def prefetch_after(self, layer):
        pass

    def schedule(self, layer, counts, scores):
        return [], list(counts), []

    def _victim(self, layer):
        return len(self.slots) - 1

    def _load(self, layer, expert, slot):
        key = (layer, expert)
        old = self.owners[slot]
        if old is not None:
            del self.locations[old]
            self.prefetched.discard(old)
        # Order writes after outstanding expert kernels that read a reused slot.
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy_stream):
            for dest, src in zip(self.slots[slot].parameters(), self.layers[layer][expert].parameters()):
                dest.copy_(src, non_blocking=True)
            self.events[slot] = self.copy_stream.record_event()
        self.owners[slot] = key
        self.locations[key] = slot

    def resident(self, layer, expert):
        key = (layer, expert)
        if key in self.prefetched:
            self.prefetched.remove(key)
            self.prefetch_hits += 1
        slot = self.locations[key]
        torch.cuda.current_stream().wait_event(self.events[slot])
        return self.slots[slot]

    def upload(self, layer, expert):
        self._load(layer, expert, self._victim(layer))
        return self.resident(layer, expert)


class Fiddler(BaseCache):
    """Place the most frequently routed experts in a global GPU slot pool."""

    def __init__(self, layers, slots_per_layer, timing):
        super().__init__(layers, slots_per_layer, timing)
        self.fast_decode = torch.cuda.get_device_name() == "NVIDIA B200"
        self.frequency = {(l, e): 0 for l, experts in enumerate(layers) for e in range(len(experts))}
        self.prime()

    def observe(self, layer, counts):
        for expert, count in counts.items():
            self.frequency[layer, expert] += count

    def prime(self):
        ranked = sorted(self.frequency, key=self.frequency.get, reverse=True)
        self.locations.clear()
        self.owners = [None] * len(self.slots)
        for slot, (layer, expert) in enumerate(ranked[:len(self.slots)]):
            self._load(layer, expert, slot)

    def schedule(self, layer, counts, scores):
        hit, upload, cpu = [], [], []
        for expert, n in counts.items():
            if (layer, expert) in self.locations:
                hit.append(expert)
            else:
                cpu_ms, _, upload_ms = self.timing.lookup(n)
                (cpu if cpu_ms + self.timing.staging_ms(n) < upload_ms else upload).append(expert)
        return hit, upload, cpu


class HybriMoE(BaseCache):
    """Balance CPU and upload work, retain high-score experts, and prefetch."""

    uses_router_scores = True

    def __init__(self, layers, slots_per_layer, timing):
        super().__init__(layers, slots_per_layer, timing)
        self.b200 = torch.cuda.get_device_name() == "NVIDIA B200"
        self.fast_decode = self.b200
        self.scores = [[0.0] * len(experts) for experts in layers]
        self.prime()

    def prime(self):
        self.locations.clear()
        self.owners = [None] * len(self.slots)
        self.prefetched.clear()
        for layer, scores in enumerate(self.scores):
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            for i, expert in enumerate(ranked[:self.width]):
                self._load(layer, expert, layer * self.width + i)

    def _victim(self, layer):
        slots = range(layer * self.width, (layer + 1) * self.width)
        return min(slots, key=lambda slot: self.scores[layer][self.owners[slot][1]])

    def enqueue_upload(self, layer, expert):
        self._load(layer, expert, self._victim(layer))

    def schedule(self, layer, counts, scores):
        # Score the top 2*k experts. The checkpoint routes each token to k=6.
        top = set(sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:12])
        self.scores[layer] = [0.8 * prev + (0.2 * scores[i] if i in top else 0)
                              for i, prev in enumerate(self.scores[layer])]
        hit = [e for e in counts if (layer, e) in self.locations]
        missing = sorted((e for e in counts if (layer, e) not in self.locations),
                         key=counts.get, reverse=True)
        upload, cpu = [], []
        # Hits run on the same GPU stream as uploaded experts. CPU inputs
        # and outputs cross PCIe together once for each layer.
        upload_time = sum(self.timing.lookup(counts[e])[1] for e in hit)
        cpu_time = 0.0
        cpu_tokens = 0
        while missing:
            large, small = missing[0], missing[-1]
            upload_ms = self.timing.lookup(counts[large])[2]
            cpu_ms = self.timing.lookup(counts[small])[0]
            upload_finish = max(upload_time + upload_ms, cpu_time) + self.timing.staging_ms(cpu_tokens)
            cpu_finish = max(upload_time, cpu_time + cpu_ms) + self.timing.staging_ms(cpu_tokens + counts[small])
            cpu_can_compete = (not self.b200 or cpu_ms + self.timing.staging_ms(counts[small])
                               < self.timing.lookup(counts[small])[2])
            if not cpu_can_compete or upload_finish <= cpu_finish:
                upload_time += upload_ms
                upload.append(missing.pop(0))
            else:
                cpu_time += cpu_ms
                cpu_tokens += counts[small]
                cpu.append(missing.pop())
        return hit, upload, cpu

    def prefetch_after(self, layer):
        target = layer + 1
        if target < len(self.layers):
            scores = self.scores[target]
            expert = max(range(len(scores)), key=scores.__getitem__)
            if (target, expert) not in self.locations:
                self._load(target, expert, self._victim(target))
                self.prefetched.add((target, expert))
                self.prefetch_uploads += 1


def make_policy(name, layers, slots_per_layer, timing):
    if name == "MoeCache":
        from moecache.policies.moecache import MoeCache
        return MoeCache(layers, slots_per_layer, timing)
    policy = {"BaseCache": BaseCache, "Fiddler": Fiddler, "HybriMoE": HybriMoE}[name]
    return policy(layers, slots_per_layer, timing)
