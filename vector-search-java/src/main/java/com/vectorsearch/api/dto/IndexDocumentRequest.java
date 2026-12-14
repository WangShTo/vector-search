package com.vectorsearch.api.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.util.Map;

/**
 * 待索引的文档。
 *
 * @param id       文档 id，由调用方指定
 * @param text     文档原文，服务端负责切分与向量化
 * @param source   来源标识（通常是文件名），可空。为空时整批共用请求级来源，
 *                 或者记成「未标注」
 * @param metadata 自定义元数据（key -> value），可选；用于多字段过滤
 */
public record IndexDocumentRequest(
        @NotNull(message = "id 不能为空")
        Integer id,

        @NotBlank(message = "text 不能为空")
        @Size(max = 50_000, message = "text 最多 50000 个字符")
        String text,

        String source,

        @Size(max = 32, message = "metadata 最多 32 个键")
        Map<@Size(max = 50) String, @Size(max = 500) String> metadata
) {

    /** 不带头元数据的写法。 */
    public IndexDocumentRequest(Integer id, String text, String source) {
        this(id, text, source, null);
    }

    /**
     * 不带来源的写法，来源记成「未标注」。
     *
     * <p>保留这个重载是因为它有两个真实用途：测试里造数据不想被来源干扰；
     * 以及 {@code scripts/load_corpus.py} 之外的调用方只关心「灌进去」。
     */
    public IndexDocumentRequest(Integer id, String text) {
        this(id, text, null, null);
    }
}
