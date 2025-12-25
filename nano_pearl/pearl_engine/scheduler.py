from collections import deque

from nano_pearl.pearl_config import PEARLConfig
from nano_pearl.pearl_engine.sequence import Sequence, SequenceStatus
from nano_pearl.pearl_engine.block_manager import BlockManager
from nano_pearl.pearl_engine.pearl_model_runner import logger


def is_eos(token_id: int, eos_token_id: int | list[int]):
    if isinstance(eos_token_id, int):
        return token_id == eos_token_id
    else:
        return token_id in eos_token_id

class Scheduler:

    def __init__(self, config: PEARLConfig):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.finished: list[Sequence] = []

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # prefill
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        waiting_len = len(self.waiting)
        checked = 0
        skipped_for_token_budget = 0
        skipped_for_blocks = 0

        # Rotate through waiting queue once to avoid head-of-line blocking when a single
        # large request cannot be scheduled but smaller ones can.
        while self.waiting and num_seqs < self.max_num_seqs and checked < waiting_len:
            seq = self.waiting.popleft()
            can_fit_tokens = num_batched_tokens + len(seq) <= self.max_num_batched_tokens
            can_fit_blocks = self.block_manager.can_allocate(seq)
            if can_fit_tokens and can_fit_blocks:
                num_seqs += 1
                self.block_manager.allocate(seq)
                num_batched_tokens += len(seq) - seq.num_cached_tokens
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
                scheduled_seqs.append(seq)
            else:
                if not can_fit_tokens:
                    skipped_for_token_budget += 1
                if not can_fit_blocks:
                    skipped_for_blocks += 1
                self.waiting.append(seq)
            checked += 1

        if scheduled_seqs:
            if skipped_for_token_budget or skipped_for_blocks:
                logger.info(
                    f"Prefill scheduled={len(scheduled_seqs)}, "
                    f"skipped_token={skipped_for_token_budget}, skipped_blocks={skipped_for_blocks}, "
                    f"used_tokens={num_batched_tokens}, max_tokens={self.max_num_batched_tokens}, "
                    f"free_blocks={len(self.block_manager.free_block_ids)}"
                )
            return scheduled_seqs, True
        if waiting_len and (skipped_for_token_budget or skipped_for_blocks):
            logger.warning(
                f"Prefill stalled: skipped={waiting_len}, "
                f"token_limit={skipped_for_token_budget}, "
                f"block_limit={skipped_for_blocks}, "
                f"free_blocks={len(self.block_manager.free_block_ids)}"
            )

        # decode
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            if (not seq.ignore_eos and is_eos(token_id, self.eos)) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                self.finished.append(seq)

    def rollback(self, seq: Sequence, n: int):
        self.block_manager.rollback(seq, n)

    def clear(self):
        while self.waiting:
            seq = self.waiting.pop()
            self.block_manager.deallocate(seq)
        while self.running:
            seq = self.running.pop()
            self.block_manager.deallocate(seq)
        while self.finished:
            seq = self.finished.pop()
            self.block_manager.deallocate(seq)
        self.block_manager.hash_to_block_id.clear()
        for block in self.block_manager.blocks:
            block.hash = -1
            block.token_ids = []
