package com.vectorsearch.core.hnsw;

import com.vectorsearch.core.SearchResult;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 带过滤的 searchLayer：匹配节点即使不在前沿堆里也必须被评估并继续扩展。
 *
 * <p>旧实现把「收进 result」写在 {@code promising} 分支内部。当前沿堆被
 * 不匹配的高分节点占满后，后面分数较低的匹配节点连评估机会都没有 ——
 * 高选择性过滤下会少返回甚至返回空。这个用例构造了最小复现：
 * 入口点与另一个高分节点都不匹配，目标匹配节点分数为 0。
 */
class HnswFilteredSearchTest {

    private static final int DIM = 4;

    @Test
    @DisplayName("前沿堆被非匹配节点占满时，匹配节点仍能被返回")
    void matchingNodeSurvivesFullNonMatchingFrontier() {
        HnswIndex index = new HnswIndex(DIM, HnswParams.of(4, 20), 1L);

        float[] e0 = {1f, 0f, 0f, 0f};
        float[] e1 = {0f, 1f, 0f, 0f};

        index.add(0, e0);   // 入口点，与 query 完全相似，但不匹配过滤条件
        index.add(1, e0);   // 另一个高分节点，也不匹配
        index.add(2, e1);   // 唯一匹配的节点，相似度为 0

        List<SearchResult> hits = index.search(e0, 1, 1, id -> id == 2);

        assertEquals(1, hits.size(),
                "匹配节点即使分数低于满前沿的最差值，也必须被收进结果");
        assertEquals(2, hits.get(0).id());
        assertTrue(Float.isFinite(hits.get(0).score()));
    }

    @Test
    @DisplayName("过滤条件全 false 时仍返回空")
    void noMatchesReturnsEmpty() {
        HnswIndex index = new HnswIndex(DIM, HnswParams.of(4, 20), 1L);
        index.add(0, new float[]{1f, 0f, 0f, 0f});
        index.add(1, new float[]{0f, 1f, 0f, 0f});

        assertTrue(index.search(new float[]{1f, 0f, 0f, 0f}, 5, 20, id -> false).isEmpty());
    }
}
