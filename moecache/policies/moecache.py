"""MoeCache's count-EMA, contextual prefetch, and CPU/GPU shard scheduler.

The scheduler uses locally measured expert and transfer costs in milliseconds.
Staging comes from BaseCache's allocated slots and shares its weight budget.
"""

from collections import defaultdict
import math
import time

import torch

from moecache.policies.core import BaseCache
from moecache.cli.timing import TOP_K


class MoeCache(BaseCache):
    alpha = 0.2

    def __init__(self, layers, slots_per_layer, timing):
        super().__init__(layers, slots_per_layer, timing)
        self.scores = [[0.0] * len(experts) for experts in layers]
        self.b200 = torch.cuda.get_device_name() == "NVIDIA B200"
        # Virtual resident slots point to physical slots. Promotion exchanges
        # these pointers with the staging pointer; it never copies weights.
        extra_staging = min(2, max(0, len(self.slots) - len(layers) - 1)) if self.b200 else 0
        count, remainder = divmod(len(self.slots) - 1 - extra_staging, len(layers))
        self.layer_slots = []
        offset = 0
        for layer in range(len(layers)):
            size = count + (layer < remainder)
            self.layer_slots.append(list(range(offset, offset + size)))
            offset += size
        self.staging_slot = len(self.slots) - 1
        self.upload_scratch = list(range(len(self.slots) - 1 - extra_staging, self.staging_slot))
        self._down_key = None
        self._pair = None
        self._fanout = 0
        self._token_count = 0
        self._scheduled_counts = {}
        self._remaining_full_cpu_ms = 0.0
        # The next layer's CPU group is unknown. A prefetch can remove one
        # expert from that group; use the smallest measured marginal cost.
        group_cost = [timing.moecache_group_cpu_ms(k) + timing.staging_ms(k)
                      for k in range(TOP_K + 1)]
        self._decode_miss_ms = max(0.0, min(b - a for a, b in zip(group_cost, group_cost[1:])))
        self._gpu_finish_at = 0.0
        self._gpu_only = False
        self._profile_previous = None
        self._profile_dirty = False
        self._pair_counts = [defaultdict(lambda: defaultdict(float)) for _ in layers]
        self._single_counts = [defaultdict(lambda: defaultdict(float)) for _ in layers]
        self._marginals = [defaultdict(float) for _ in layers]
        self.predictions = None
        self.single_predictions = None
        self.prime()

    def prime(self):
        if self._profile_dirty:
            self.finish_profile()
        self.locations.clear()
        self.owners = [None] * len(self.slots)
        self.prefetched.clear()
        self._down_key = None
        self._gpu_finish_at = 0.0
        for layer, slots in enumerate(self.layer_slots):
            ranked = sorted(range(len(self.layers[layer])),
                            key=lambda e: self.scores[layer][e], reverse=True)
            for slot, expert in zip(slots, ranked):
                self._load(layer, expert, slot)

    def observe(self, layer, counts):
        """Actual routed token counts, including decay of unrouted experts."""
        self.scores[layer] = [(1 - self.alpha) * score + self.alpha * counts.get(e, 0)
                              for e, score in enumerate(self.scores[layer])]

    @staticmethod
    def _canonical_pair(pair):
        return tuple(sorted(int(e) for e in pair)) if pair is not None else None

    def _record_profile(self, layer, counts, pair):
        previous = self._profile_previous
        if previous is not None and previous[0] + 1 == layer:
            source, source_pair = previous
            if source_pair is not None and pair is not None:
                for expert in counts:
                    self._pair_counts[source][source_pair][expert] += 1
                    for source_expert in source_pair:
                        self._single_counts[source][source_expert][expert] += 1
                    self._marginals[source][expert] += 1
                self._profile_dirty = True
        self._profile_previous = (layer, pair)

    def finish_profile(self):
        """Freeze transitions learned only from the separate profiling pass.

        The source shrinks low-support distributions toward the marginal
        (15 routed expert observations), and retains its top ten candidates.
        Unseen pairs use the maximum of the two smoothed single-expert rows.
        """
        self.predictions, self.single_predictions = [], []
        for layer in range(len(self.layers)):
            n = len(self.layers[min(layer + 1, len(self.layers) - 1)])
            marginal_counts = self._marginals[layer]
            total = sum(marginal_counts.values())
            marginal = [marginal_counts.get(e, 0) / total if total else 1 / n
                        for e in range(n)]

            def smooth(counts):
                support = sum(counts.values())
                weight = min(support / 15, 1.0)
                return [weight * counts.get(e, 0) / support + (1 - weight) * marginal[e]
                        for e in range(n)]

            pairs = {key: smooth(counts) for key, counts in self._pair_counts[layer].items()}
            singles = {key: smooth(counts) for key, counts in self._single_counts[layer].items()}
            self.predictions.append(pairs)
            self.single_predictions.append(singles)
        self._profile_previous = None
        self._profile_dirty = False

    def schedule_layer(self, layer, counts, token_count, pair=None, profiling=False):
        pair = self._canonical_pair(pair)
        if profiling:
            self._record_profile(layer, counts, pair)
        elif self._profile_dirty:
            self.finish_profile()
        self._pair = pair
        self._token_count = token_count
        self._fanout = sum(counts.values()) // token_count
        self.observe(layer, counts)
        scores = self.scores[layer]
        hit = [e for e in counts if (layer, e) in self.locations]
        missing = [e for e in counts if (layer, e) not in self.locations]
        costs = {e: self.timing.moecache_lookup(counts[e]) for e in missing}
        self._gpu_only = self.b200 and all(cpu_ms >= upload_ms for cpu_ms, _, upload_ms, _, _ in costs.values())
        if self._gpu_only:
            # The GPU can service each demand miss sooner than a standalone
            # CPU expert. Keep demand transfers on the pipelined GPU path.
            self._scheduled_counts = counts
            self._remaining_full_cpu_ms = 0.0
            return hit, sorted(missing, key=scores.__getitem__), [], []
        # Low-score CPU-favored experts head the queue;
        # transfer-favored experts follow in increasing CPU execution cost.
        rem = [e for e in missing if costs[e][0] < costs[e][2]]
        mem = [e for e in missing if costs[e][0] >= costs[e][2]]
        queue = sorted(rem, key=scores.__getitem__) + sorted(mem, key=lambda e: costs[e][0])
        cpu, upload, shard = [], [], []
        cpu_compute_ms = 0.0
        cpu_shard_ms = 0.0

        gpu_work_ms = sum(self.timing.moecache_lookup(counts[e])[1] for e in hit)
        cpu_tokens = 0
        split_staging_ms = 0.0

        def projected_finish(cpu_ms, gpu_ms, full_cpu_tokens, split_ms):
            # Measured compute costs define two approximately overlapping
            # lanes. Activation staging is measured separately and charged
            # outside that overlap: full-CPU work uses one batched transfer;
            # each shard has a standalone input/hidden activation transfer.
            return (max(cpu_ms, gpu_ms) + self.timing.staging_ms(full_cpu_tokens)
                    + split_ms)

        while queue:
            first, last = queue[0], queue[-1]
            next_full_cpu_ms = (self.timing.moecache_group_cpu_ms(len(cpu) + 1)
                                if token_count == 1 else cpu_compute_ms + costs[first][0])
            cpu_finish = projected_finish(next_full_cpu_ms + cpu_shard_ms, gpu_work_ms,
                                          cpu_tokens + counts[first], split_staging_ms)
            upload_finish = projected_finish(cpu_compute_ms, gpu_work_ms + costs[last][2],
                                             cpu_tokens, split_staging_ms)
            if cpu_finish < upload_finish:
                cpu_compute_ms = next_full_cpu_ms + cpu_shard_ms
                cpu_tokens += counts[first]
                cpu.append(queue.pop(0))
            else:
                gpu_work_ms += costs[last][2]
                upload.append(queue.pop())
        # A shard replaces full CPU or full upload compute with CPU hidden
        # and GPU transferred-down work. Only removing a full-CPU task changes
        # the batched staging total; standalone shard staging is always added.
        # Accept a move only if this approximate makespan strictly decreases.
        while cpu or upload:
            if cpu and cpu_compute_ms > gpu_work_ms:
                expert = cpu[-1]
                after_removal = (self.timing.moecache_group_cpu_ms(len(cpu) - 1) + cpu_shard_ms
                                 if token_count == 1 else cpu_compute_ms - costs[expert][0])
                next_cpu_ms = after_removal + costs[expert][3]
                next_gpu_ms = gpu_work_ms + costs[expert][4]
                next_cpu_tokens = cpu_tokens - counts[expert]
                source = cpu
            elif upload and gpu_work_ms >= cpu_compute_ms:
                expert = upload[-1]
                next_cpu_ms = cpu_compute_ms + costs[expert][3]
                next_gpu_ms = gpu_work_ms - costs[expert][2] + costs[expert][4]
                next_cpu_tokens = cpu_tokens
                source = upload
            else:
                break
            next_split_ms = split_staging_ms + self.timing.split_staging_ms(counts[expert])
            current_finish = projected_finish(cpu_compute_ms, gpu_work_ms,
                                              cpu_tokens, split_staging_ms)
            next_finish = projected_finish(next_cpu_ms, next_gpu_ms,
                                           next_cpu_tokens, next_split_ms)
            if next_finish >= current_finish:
                break
            cpu_compute_ms, gpu_work_ms = next_cpu_ms, next_gpu_ms
            cpu_tokens, split_staging_ms = next_cpu_tokens, next_split_ms
            source.pop()
            cpu_shard_ms += costs[expert][3]
            shard.append(expert)
        upload.sort(key=scores.__getitem__)
        self._scheduled_counts = counts
        self._remaining_full_cpu_ms = max(0.0, cpu_compute_ms - cpu_shard_ms)
        return hit, upload, cpu, shard

    def upload_batch(self, layer, experts, inputs, shared):
        """Overlap copies for distinct slots with GPU expert execution."""
        pending = {}
        output = {}
        shared_output = None
        for expert in experts:
            victim = self._upload_slot(layer, expert)
            if victim in pending:
                scratch = next((slot for slot in self.upload_scratch if slot not in pending), None)
                if scratch is not None:
                    victim = scratch
                else:
                    for queued in pending.values():
                        output[queued] = self.resident(layer, queued)(inputs[queued])
                    pending.clear()
            self._queue_upload(layer, expert, victim)
            pending[victim] = expert
            if shared_output is None:
                shared_output = shared()
        for expert in pending.values():
            output[expert] = self.resident(layer, expert)(inputs[expert])
        for slot in self.upload_scratch:
            key = self.owners[slot]
            if key is not None:
                self.locations.pop(key)
                self.owners[slot] = None
        return output, shared_output if shared_output is not None else shared()

    def _account_gpu(self, milliseconds):
        # A wall-clock queue estimate, not a CUDA completion measurement.
        # Time spent computing split CPU hidden states consumes this slack.
        self._gpu_finish_at = max(time.perf_counter(), self._gpu_finish_at) + milliseconds / 1000

    def resident(self, layer, expert):
        result = super().resident(layer, expert)
        if not self._gpu_only:
            self._account_gpu(self.timing.moecache_lookup(self._scheduled_counts[expert])[1])
        return result

    def upload(self, layer, expert):
        self._queue_upload(layer, expert, self._upload_slot(layer, expert))
        return self.resident(layer, expert)

    def _upload_slot(self, layer, expert):
        victim = self._victim(layer)
        old = self.owners[victim]
        if (victim != self.staging_slot and old is not None
                and self.scores[layer][old[1]] > self.scores[layer][expert]):
            if not self.upload_scratch:
                self._promote(layer)
                victim = self._victim(layer)
                old = self.owners[victim]
            if old is not None and self.scores[layer][old[1]] > self.scores[layer][expert]:
                return self.staging_slot
        return victim

    def _queue_upload(self, layer, expert, slot):
        self._load(layer, expert, slot)
        if not self._gpu_only:
            _, gpu_ms, upload_ms, _, _ = self.timing.moecache_lookup(self._scheduled_counts[expert])
            self._account_gpu(max(0.0, upload_ms - gpu_ms))

    def _load(self, layer, expert, slot):
        if slot == self.staging_slot:
            self._down_key = None
        super()._load(layer, expert, slot)

    def _victim(self, layer):
        slots = self.layer_slots[layer]
        if not slots:
            return self.staging_slot
        return min(slots, key=lambda s: (-1 if self.owners[s] is None else
                                         self.scores[layer][self.owners[s][1]]))

    def _promote(self, layer):
        stage = self.staging_slot
        owner = self.owners[stage]
        if owner is None or owner[0] != layer or not self.layer_slots[layer]:
            return
        victim = self._victim(layer)
        old = self.owners[victim]
        if old is not None and self.scores[layer][old[1]] >= self.scores[layer][owner[1]]:
            return
        if old is not None:
            self.locations.pop(old, None)
            self.prefetched.discard(old)
        self.owners[victim] = None
        index = self.layer_slots[layer].index(victim)
        self.layer_slots[layer][index] = stage
        self.staging_slot = victim
        self._down_key = None

    def _prediction_candidate(self, source, target):
        scores = None
        if self._pair is not None and self.predictions is not None:
            scores = self.predictions[source].get(self._pair)
            if scores is None:
                singles = self.single_predictions[source]
                a = singles.get(self._pair[0])
                b = singles.get(self._pair[-1])
                if a is not None and b is not None:
                    scores = [max(x, y) for x, y in zip(a, b)]
        if scores is not None:
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:10]
            for expert in ranked:
                if (target, expert) not in self.locations:
                    return expert, min(1.0, max(0.0, scores[expert] * self._fanout))
        ranked = sorted(range(len(self.layers[target])),
                        key=self.scores[target].__getitem__, reverse=True)[:50]
        expert = next((e for e in ranked if (target, e) not in self.locations), None)
        total = sum(self.scores[target])
        probability = (min(1.0, self.scores[target][expert] * self._fanout / total)
                       if expert is not None and total else 0.0)
        return expert, probability

    def prefetch_after(self, layer):
        # Caller has enqueued every use of this layer's hits and shards before
        # this call. BaseCache._load orders reuse after those compute kernels.
        self._promote(layer)
        self._down_key = None
        # The previous speculative/demand stage has been consumed. Drop its
        # metadata even when the next speculative copy is rejected; a stale
        # leftover must not occupy the only stage or become a false hit.
        old = self.owners[self.staging_slot]
        if old is not None:
            self.locations.pop(old, None)
            self.prefetched.discard(old)
            self.owners[self.staging_slot] = None
        target = layer + 1
        if target >= len(self.layers) or self._gpu_only:
            return
        expert, token_probability = self._prediction_candidate(layer, target)
        if expert is not None and token_probability > 0:
            # The next layer processes the same tokens. During prefill, estimate
            # the probability of any hit and the conditional number of routed
            # tokens from the per-token rate (independent-token approximation).
            n = self._token_count
            hit_probability = (1.0 if token_probability >= 1 else
                               -math.expm1(n * math.log1p(-token_probability)))
            demand = min(n, max(1, math.ceil(n * token_probability / hit_probability)))
            # The difference between
            # independently measured full-upload and resident costs estimates
            # the speculative weight-copy cost; no fitted PCIe rate is used.
            # Copy-stream reuse waits for all already queued GPU work. Only
            # full CPU experts remain unexecuted at this hook: CPU split work
            # has already run, so charging it as overlap would invent slack.
            # Expected avoided miss cost must exceed the copy's uncovered tail.
            cpu_ms, gpu_ms, upload_ms, _, _ = self.timing.moecache_lookup(demand)
            cpu_miss_ms = (self._decode_miss_ms if n == 1 else
                           cpu_ms + self.timing.staging_ms(demand))
            copy_ms = max(0.0, upload_ms - gpu_ms)
            outstanding_gpu_ms = max(0.0, self._gpu_finish_at - time.perf_counter()) * 1000
            overlap_ms = max(0.0, self._remaining_full_cpu_ms - outstanding_gpu_ms)
            uncovered_ms = max(0.0, copy_ms - overlap_ms)
            miss_saving_ms = max(0.0, min(cpu_miss_ms, upload_ms) - gpu_ms)
            expected_saving_ms = hit_probability * miss_saving_ms
            if expected_saving_ms <= uncovered_ms:
                return
            self._down_key = None
            self._load(target, expert, self.staging_slot)
            self._account_gpu(copy_ms)
            self.prefetched.add((target, expert))
            self.prefetch_uploads += 1

    def prefetch_down(self, layer, expert):
        """Enqueue a down-only transfer before computing the CPU gate/up."""
        key = (layer, expert)
        if self._down_key == key:
            return
        # Hits have already been consumed. Retain a valuable full prefetch
        # by exchanging pointers before down-only staging repurposes it.
        self._promote(layer)
        slot = self.staging_slot
        old = self.owners[slot]
        if old is not None:
            self.locations.pop(old, None)
            self.prefetched.discard(old)
        # A down-only stage is never advertised as a full resident expert.
        self.owners[slot] = None
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy_stream):
            for dest, src in zip(self.slots[slot].down.parameters(),
                                 self.layers[layer][expert].down.parameters()):
                dest.copy_(src, non_blocking=True)
            self.events[slot] = self.copy_stream.record_event()
        self._down_key = key

    def stage_down(self, layer, expert):
        """Return the down Linear after a safe copy-stream event handoff."""
        self.prefetch_down(layer, expert)
        torch.cuda.current_stream().wait_event(self.events[self.staging_slot])
        # Conservatively include the measured down-upload path even if part
        # of its transfer already overlapped CPU hidden computation.
        self._account_gpu(self.timing.moecache_lookup(self._scheduled_counts[expert])[4])
        return self.slots[self.staging_slot].down
