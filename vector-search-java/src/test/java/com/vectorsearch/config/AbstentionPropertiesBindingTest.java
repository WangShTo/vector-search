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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code vector-search.abstention.*} 的绑定测试。
 *
 * <p>这组测试守的是一个<b>静默失效</b>：YAML 缩进多一级，配置就变成
 * {@code vector-search.search.abstention.*}，Spring 对未知属性不报错，
 * {@link AbstentionProperties} 用的还是 record 里的默认值。默认值恰好与
 * 想配的值相同时，改任何一项都不会生效，而且没有任何日志。
 *
 * <p>所以这里直接加载真实的 {@code application.yml} 来断言 key 的层级，
 * 再用属性覆盖验证非默认值确实能绑进去 —— 只 new 一个 record 是测不出这个 bug 的。
 */
class AbstentionPropertiesBindingTest {

    @Configuration
    @EnableConfigurationProperties(AbstentionProperties.class)
    static class BindingConfig {
    }

    private static ApplicationContextRunner runner() {
        return new ApplicationContextRunner()
                .withUserConfiguration(BindingConfig.class)
                .withInitializer(context -> {
                    try {
                        List<PropertySource<?>> sources = new YamlPropertySourceLoader()
                                .load("application.yml", new ClassPathResource("application.yml"));
                        // addLast：测试里的 withPropertyValues 优先级更高
                        sources.forEach(source -> context.getEnvironment()
                                .getPropertySources().addLast(source));
                    } catch (IOException e) {
                        throw new IllegalStateException("加载 application.yml 失败", e);
                    }
                });
    }

    @Test
    @DisplayName("真实 application.yml 的 abstention 绑定到 vector-search.abstention")
    void bindsToTopLevelPrefix() {
        runner().run(context -> {
            AbstentionProperties properties = context.getBean(AbstentionProperties.class);

            assertTrue(properties.on(), "默认启用");
            assertEquals("or", properties.rule());
            assertEquals(0.55, properties.vectorThreshold(), 1e-9);
            assertEquals(8.0, properties.bm25Threshold(), 1e-9);

            // 缩进修复的直接证据：key 在顶层，不在 search 下面
            assertEquals("or", context.getEnvironment()
                    .getProperty("vector-search.abstention.rule"));
            assertNull(context.getEnvironment()
                            .getProperty("vector-search.search.abstention.rule"),
                    "abstention 不能缩进到 search 下面，否则配置静默失效");
        });
    }

    @Test
    @DisplayName("非默认值的属性覆盖确实生效（不是只绑默认值）")
    void nonDefaultOverridesBind() {
        runner()
                .withPropertyValues(
                        "vector-search.abstention.enabled=false",
                        "vector-search.abstention.rule=AND",
                        "vector-search.abstention.vector-threshold=0.72",
                        "vector-search.abstention.bm25-threshold=0")
                .run(context -> {
                    AbstentionProperties properties = context.getBean(AbstentionProperties.class);

                    assertFalse(properties.on());
                    assertEquals("and", properties.rule(), "rule 应做 trim + 小写归一化");
                    assertEquals(0.72, properties.vectorThreshold(), 1e-9);
                    assertEquals(0.0, properties.bm25Threshold(), 1e-9);
                });
    }

    @Test
    @DisplayName("只覆盖部分字段时，其余字段仍来自 application.yml")
    void partialOverrideKeepsYamlDefaults() {
        runner()
                .withPropertyValues("vector-search.abstention.vector-threshold=0.61")
                .run(context -> {
                    AbstentionProperties properties = context.getBean(AbstentionProperties.class);

                    assertEquals(0.61, properties.vectorThreshold(), 1e-9);
                    assertEquals("or", properties.rule());
                    assertEquals(8.0, properties.bm25Threshold(), 1e-9);
                });
    }
}
