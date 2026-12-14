package com.vectorsearch.core.retrieval;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 拒答判据的两个边界：零命中与关闭投票。
 *
 * <p>「这一路没跑」（null）和「跑了但零命中」（0.0）必须区分：
 * hybrid 下 BM25 零命中是明确的反对票，不能让 or 规则静默跳过。
 */
class AbstentionPolicyEdgeTest {

    private static final double VECTOR_THRESHOLD = 0.55;
    private static final double BM25_THRESHOLD = 8.0;

    @Test
    @DisplayName("hybrid 下 BM25 零命中以 0.0 参与投票，or 规则必须拒答")
    void zeroBm25HitsAbstainsUnderOr() {
        AbstentionPolicy.Decision decision = AbstentionPolicy.decide(
                new AbstentionPolicy.Signals(0.92f, 0.0f),
                AbstentionPolicy.RULE_OR, VECTOR_THRESHOLD, BM25_THRESHOLD);

        assertTrue(decision.abstained(),
                "余弦再高，BM25 零命中在 or 规则下也是反对票");
        assertTrue(decision.reason().contains("bm25"), decision.reason());
    }

    @Test
    @DisplayName("bm25 阈值=0 时，BM25 有命中不能报 no_candidates")
    void disabledBm25VoteWithHitsIsNotNoCandidates() {
        AbstentionPolicy.Decision decision = AbstentionPolicy.decide(
                new AbstentionPolicy.Signals(null, 12.0f),
                AbstentionPolicy.RULE_OR, VECTOR_THRESHOLD, 0.0);

        assertFalse(decision.abstained(),
                "关掉的是 BM25 的投票权，不是整个 BM25 模式");
    }

    @Test
    @DisplayName("bm25 阈值=0 且真的零命中时，仍然 no_candidates")
    void disabledBm25VoteWithZeroHitsStillNoCandidates() {
        AbstentionPolicy.Decision decision = AbstentionPolicy.decide(
                new AbstentionPolicy.Signals(null, 0.0f),
                AbstentionPolicy.RULE_OR, VECTOR_THRESHOLD, 0.0);

        assertTrue(decision.abstained());
        assertEquals("no_candidates", decision.reason());
    }

    @Test
    @DisplayName("两路都没跑（null / null）仍是 no_candidates")
    void bothRoutesNotRunIsNoCandidates() {
        AbstentionPolicy.Decision decision = AbstentionPolicy.decide(
                new AbstentionPolicy.Signals(null, null),
                AbstentionPolicy.RULE_OR, VECTOR_THRESHOLD, BM25_THRESHOLD);

        assertTrue(decision.abstained());
        assertEquals("no_candidates", decision.reason());
    }
}
