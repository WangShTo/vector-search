package com.vectorsearch;

import com.vectorsearch.service.QueryEmbeddingCache;
import com.vectorsearch.service.SearchService;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.TestPropertySource;

import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * 完整 Spring Boot 上下文装配回归测试。
 * 防止多构造器 Bean 漏标 @Autowired 等运行时才暴露的装配问题逃过单元测试。
 */
@SpringBootTest
@TestPropertySource(properties = {
        "vector-search.index.persist=false",
        "vector-search.index.data-dir=target/test-context-data"
})
class VectorSearchApplicationContextTest {

    @Autowired
    private SearchService searchService;

    @Autowired
    private QueryEmbeddingCache queryEmbeddingCache;

    @Test
    void contextLoadsWithAllCoreBeans() {
        assertNotNull(searchService);
        assertNotNull(queryEmbeddingCache);
    }
}
