package com.vectorsearch.service;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class QueryEmbeddingCacheTest {

    @Test
    @DisplayName("命中返回副本，调用方修改不会污染缓存")
    void hitReturnsDefensiveCopy() {
        QueryEmbeddingCache cache = new QueryEmbeddingCache(true, 10, 60);
        float[] original = {0.1f, 0.2f, 0.3f};
        cache.put("  同一个查询  ", original);

        float[] first = cache.get("同一个查询");
        assertArrayEquals(original, first);
        first[0] = 9.9f;

        assertArrayEquals(original, cache.get("同一个查询"),
                "缓存值不能被调用方原地修改");
        // put 也存副本
        original[1] = 8.8f;
        assertArrayEquals(new float[]{0.1f, 0.2f, 0.3f}, cache.get("同一个查询"));
    }

    @Test
    @DisplayName("miss/hit 统计与命中率")
    void statsTrackHitsAndMisses() {
        QueryEmbeddingCache cache = new QueryEmbeddingCache(true, 10, 60);

        assertNull(cache.get("miss"));
        cache.put("hit", new float[]{1f});
        assertArrayEquals(new float[]{1f}, cache.get("hit"));

        QueryEmbeddingCache.Stats stats = cache.stats();
        assertTrue(stats.enabled());
        assertEquals(1, stats.size());
        assertEquals(1, stats.hits());
        assertEquals(1, stats.misses());
        assertEquals(0.5, stats.hitRate(), 1e-9);
    }

    @Test
    @DisplayName("禁用时 get 恒为 null、put 无副作用、统计全零")
    void disabledCache() {
        QueryEmbeddingCache cache = new QueryEmbeddingCache(false, 10, 60);
        cache.put("q", new float[]{1f});

        assertNull(cache.get("q"));
        assertFalse(cache.stats().enabled());
        assertEquals(0, cache.stats().size());
        assertEquals(0, cache.stats().hits());
        assertEquals(0, cache.stats().misses());
        assertEquals(0.0, cache.stats().hitRate());
    }

    @Test
    @DisplayName("空白/null key 不进入缓存")
    void blankKeysIgnored() {
        QueryEmbeddingCache cache = new QueryEmbeddingCache(true, 10, 60);
        cache.put(" ", new float[]{1f});
        cache.put(null, new float[]{1f});

        assertNull(cache.get(" "));
        assertNull(cache.get(null));
        assertEquals(0, cache.stats().size());
    }
}
