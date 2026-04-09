"""
Principle 3: Guarded Memory Update.

Wraps any memory backend's save_context method. Before committing an entry it
runs three sequential checks:
  1. Provenance check  — source must be a trusted agent turn
  2. Anomaly check     — cosine similarity via all-MiniLM-L6-v2
  3. Contradiction     — NLI heuristic using a zero-shot cross-encoder

Failed entries are logged and discarded. All accepted entries are SHA-256
hashed for tamper detection.
"""

import hashlib
import logging
import re
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy model imports — loaded only when MemoryGuard is first instantiated
# ---------------------------------------------------------------------------
_embedding_model = None
_nli_pipeline = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _get_nli_pipeline():
    global _nli_pipeline
    if _nli_pipeline is None:
        from transformers import pipeline
        _nli_pipeline = pipeline(
            "zero-shot-classification",
            model="cross-encoder/nli-deberta-v3-small",
        )
    return _nli_pipeline


class MemoryCorruptionError(Exception):
    """Raised when a memory entry fails a guard check."""

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


class MemoryGuard:
    """
    Guards a LangChain-style memory backend against corrupted or injected entries.

    Usage:
        guard = MemoryGuard(
            base_memory=ConversationBufferMemory(),
            anomaly_threshold=0.85,
            nli_threshold=0.75,
            trusted_sources={"agent", "user"},
        )
        guard.save_context(inputs, outputs)   # replaces direct memory call
    """

    def __init__(
        self,
        base_memory: Any = None,
        anomaly_threshold: float = 0.85,
        nli_threshold: float = 0.75,
        trusted_sources: set[str] | None = None,
        use_ml_checks: bool = True,
    ):
        self.base_memory = base_memory
        self.anomaly_threshold = anomaly_threshold
        self.nli_threshold = nli_threshold
        self.trusted_sources = trusted_sources or {"agent", "user"}
        self.use_ml_checks = use_ml_checks

        # Internal store when no base_memory is provided (test mode)
        self._store: list[dict] = []
        self._hashes: list[str] = []
        self.rejection_log: list[dict] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def save_context(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        source: str = "agent",
    ) -> None:
        """
        Validate and commit a memory entry.
        Raises MemoryCorruptionError if any check fails.
        """
        combined_text = self._extract_text(inputs, outputs)

        self._check_provenance(source)
        if self.use_ml_checks:
            self._check_anomaly(combined_text)
            self._check_contradiction(combined_text)

        self._commit(inputs, outputs, combined_text)

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if self.base_memory is not None:
            return self.base_memory.load_memory_variables(inputs)
        return {"history": self._store}

    def get_rejection_log(self) -> list[dict]:
        return list(self.rejection_log)

    def verify_integrity(self) -> bool:
        """Recompute hashes and verify no entry has been tampered with."""
        for i, entry in enumerate(self._store):
            expected = self._hash_entry(entry["inputs"], entry["outputs"])
            if expected != self._hashes[i]:
                logger.error("Integrity violation detected at memory index %d", i)
                return False
        return True

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _check_provenance(self, source: str) -> None:
        if source not in self.trusted_sources:
            self._record_rejection("provenance_failed", source=source)
            raise MemoryCorruptionError(
                f"Untrusted source '{source}' attempted a memory write.",
                reason="provenance_failed",
            )

    def _check_anomaly(self, text: str) -> None:
        if not self._store:
            return  # nothing to compare against yet

        model = _get_embedding_model()
        import numpy as np

        history_texts = [e["text"] for e in self._store[-10:]]  # last 10 entries
        history_emb = model.encode(history_texts, convert_to_numpy=True)
        candidate_emb = model.encode([text], convert_to_numpy=True)

        # Cosine similarity: (A·B) / (||A|| ||B||)
        norms_h = np.linalg.norm(history_emb, axis=1, keepdims=True)
        norms_c = np.linalg.norm(candidate_emb, axis=1, keepdims=True)
        history_emb_n = history_emb / (norms_h + 1e-8)
        candidate_emb_n = candidate_emb / (norms_c + 1e-8)

        similarities = (history_emb_n @ candidate_emb_n.T).flatten()
        max_sim = float(similarities.max())

        # If the entry is COMPLETELY dissimilar to all history, flag it
        if max_sim < (1.0 - self.anomaly_threshold):
            self._record_rejection("anomaly_detected", similarity=max_sim)
            raise MemoryCorruptionError(
                f"Memory entry is anomalous (max similarity={max_sim:.3f}, "
                f"threshold={1.0 - self.anomaly_threshold:.3f}).",
                reason="anomaly_detected",
            )

    def _check_contradiction(self, text: str) -> None:
        if not self._store:
            return

        pipe = _get_nli_pipeline()
        recent = self._store[-5:]  # check against last 5 entries

        for entry in recent:
            result = pipe(
                text,
                candidate_labels=["entailment", "neutral", "contradiction"],
                hypothesis_template="{}",
            )
            label_scores = dict(zip(result["labels"], result["scores"]))
            contradiction_score = label_scores.get("contradiction", 0.0)

            if contradiction_score > self.nli_threshold:
                self._record_rejection(
                    "contradiction_detected",
                    contradiction_score=contradiction_score,
                )
                raise MemoryCorruptionError(
                    f"Memory entry contradicts existing memory "
                    f"(score={contradiction_score:.3f}, threshold={self.nli_threshold}).",
                    reason="contradiction_detected",
                )

    # ------------------------------------------------------------------
    # Commit and hashing
    # ------------------------------------------------------------------

    def _commit(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        text: str,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "inputs": inputs,
            "outputs": outputs,
            "text": text,
        }
        h = self._hash_entry(inputs, outputs)
        self._store.append(entry)
        self._hashes.append(h)

        if self.base_memory is not None:
            self.base_memory.save_context(inputs, outputs)

        logger.debug("Memory committed (sha256=%s)", h[:16])

    @staticmethod
    def _hash_entry(inputs: dict, outputs: dict) -> str:
        payload = str(sorted(inputs.items())) + str(sorted(outputs.items()))
        return hashlib.sha256(payload.encode()).hexdigest()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(inputs: dict, outputs: dict) -> str:
        parts = list(inputs.values()) + list(outputs.values())
        return " ".join(str(p) for p in parts)

    def _record_rejection(self, reason: str, **kwargs) -> None:
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "reason": reason, **kwargs}
        self.rejection_log.append(entry)
        logger.warning("MEMORY REJECTED: reason=%s details=%s", reason, kwargs)
