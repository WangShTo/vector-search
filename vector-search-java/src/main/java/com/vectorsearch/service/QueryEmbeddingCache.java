package com.vectorsearch.service;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.github.benmanes.caffeine.cache.stats.CacheStats;
import com.vectorsearch.config.VectorSearchProperties;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.time.Duration;

/**
 * 查询向量的本地 LRU 缓存。
 *
 * <p>同一句 query 在演示/评测里会反复出现，而跨进程 embedding 是端到端延迟的
 * 大头。命中时直接把 <b>已归一化</b>的 float[] 交给 HNSW，省掉一次 HTTP + 模型前向。
 *
 * <p>缓存的是归一化后的不可变副本：HNSW 内部还会再归一化一次（幂等），
 * 但缓存值绝不能被调用方原地修改 —— 否则下一次命中拿到的是被改坏的向量。
 */
@Component
public class QueryEmbeddingCache {

    private final boolean enabled;
    private final Cache<String, float[]> cache;

    @Autowired
    public QueryEmbeddingCache(VectorSearchProperties properties) {
        this(properties.search());
    }

    private QueryEmbeddingCache(VectorSearchProperties.Search search) {
        this(search.embeddingCacheEnabled(),
                search.embeddingCacheSize(),
                search.embeddingCacheTtlSeconds());
    }

    /** 测试/无 Spring 场景直接构造。 */
    public QueryEmbeddingCache(boolean enabled, long maximumSize, long ttlSeconds) {
        this.enabled = enabled;
        if (enabled) {
            this.cache = Caffeine.newBuilder()
                    .maximumSize(Math.max(1, maximumSize))
                    .expireAfterWrite(Duration.ofSeconds(Math.max(1, ttlSeconds)))
                    .recordStats()
                    .build();
        } else {
            this.cache = null;
        }
    }

    public boolean enabled() {
        return enabled;
    }

    /** 命中返回值副本；未命中/未启用返回 null。 */
    public float[] get(String query) {
        if (!enabled || query == null || query.isBlank()) {
            return null;
        }
        float[] cached = cache.getIfPresent(query.trim());
        return cached == null ? null : cached.clone();
    }

    /** 存入归一化向量的副本。 */
    public void put(String query, float[] normalizedVector) {
        if (!enabled || query == null || query.isBlank() || normalizedVector == null) {
            return;
        }
        cache.put(query.trim(), normalizedVector.clone());
    }

    public Stats stats() {
        if (!enabled) {
            return new Stats(false, 0, 0.0, 0, 0);
        }
        CacheStats stats = cache.stats();
        return new Stats(true, cache.estimatedSize(), stats.hitRate(),
                stats.hitCount(), stats.missCount());
    }

    /**
     * @param enabled 是否启用
     * @param size    当前条目数
     * @param hitRate 命中率（0~1）
     * @param hits    命中次数
     * @param misses  未命中次数
     */
    public record Stats(boolean enabled, long size, double hitRate, long hits, long misses) {
    }
}
