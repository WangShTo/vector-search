package com.vectorsearch.api.dto;

import java.util.Map;

/**
 * 一条检索结果。
 *
 * @param id       文档 id
 * @param score    余弦相似度，越大越相关
 * @param text     文档原文，便于调用方直接展示
 * @param metadata 文档自定义元数据（可为空 Map）；老调用方忽略该字段即可
 */
public record SearchHit(int id, float score, String text, Map<String, String> metadata) {

    /** 兼容旧调用的三字段构造。 */
    public SearchHit(int id, float score, String text) {
        this(id, score, text, Map.of());
    }
}
