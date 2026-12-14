package com.vectorsearch.config;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.boot.env.YamlPropertySourceLoader;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.env.PropertySource;
import org.springframework.core.io.ClassPathResource;

import java.io.IOException;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Wave 2B 新增配置项的 YAML 绑定测试（缩进/命名写错会静默失效）。 */
class SearchPropertiesBindingTest {

    @Configuration
    @EnableConfigurationProperties(VectorSearchProperties.class)
    static class Config {
    }

    private static ApplicationContextRunner runner() {
        return new ApplicationContextRunner()
                .withUserConfiguration(Config.class)
                .withInitializer(context -> {
                    try {
                        List<PropertySource<?>> sources = new YamlPropertySourceLoader()
                                .load("application.yml", new ClassPathResource("application.yml"));
                        sources.forEach(source -> context.getEnvironment()
                                .getPropertySources().addLast(source));
                    } catch (IOException e) {
                        throw new IllegalStateException(e);
                    }
                });
    }

    @Test
    @DisplayName("application.yml 的 Wave 2B 配置绑定到 Search")
    void bindsWave2bDefaults() {
        runner().run(context -> {
            VectorSearchProperties properties = context.getBean(VectorSearchProperties.class);
            VectorSearchProperties.Search search = properties.search();

            assertEquals(0.05, search.filterLinearScanSelectivity(), 1e-9);
            assertEquals(2000, search.filterLinearScanMaxDocs());
            assertTrue(search.embeddingCacheEnabled());
            assertEquals(1000, search.embeddingCacheSize());
            assertEquals(600, search.embeddingCacheTtlSeconds());
            assertTrue(search.fallbackToBm25());
        });
    }

    @Test
    @DisplayName("覆盖新配置项时确实生效")
    void overridesBind() {
        runner()
                .withPropertyValues(
                        "vector-search.search.filter-linear-scan-selectivity=0.2",
                        "vector-search.search.filter-linear-scan-max-docs=500",
                        "vector-search.search.embedding-cache-enabled=false",
                        "vector-search.search.embedding-cache-size=32",
                        "vector-search.search.embedding-cache-ttl-seconds=30",
                        "vector-search.search.fallback-to-bm25=false")
                .run(context -> {
                    VectorSearchProperties.Search search =
                            context.getBean(VectorSearchProperties.class).search();
                    assertEquals(0.2, search.filterLinearScanSelectivity(), 1e-9);
                    assertEquals(500, search.filterLinearScanMaxDocs());
                    assertEquals(false, search.embeddingCacheEnabled());
                    assertEquals(32, search.embeddingCacheSize());
                    assertEquals(30, search.embeddingCacheTtlSeconds());
                    assertEquals(false, search.fallbackToBm25());
                });
    }
}
