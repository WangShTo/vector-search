package com.vectorsearch.client;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import com.vectorsearch.config.VectorSearchProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 模型服务返回值的逐条校验。
 *
 * <p>顶层 {@code dimension} 字段可能缺失或与实际向量不一致，只校验它不够。
 * 维度错了拖到索引里不会报错，只会让内积算出一个「看起来正常」的错分 ——
 * 必须在客户端这一层逐条拦住。
 */
class ModelServiceClientTest {

    private HttpServer server;
    private String responseJson;

    @BeforeEach
    void setUp() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/embed", exchange -> {
            byte[] body = responseJson.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, body.length);
            exchange.getResponseBody().write(body);
            exchange.close();
        });
        server.start();
    }

    @AfterEach
    void tearDown() {
        server.stop(0);
    }

    private ModelServiceClient client(int dimension) {
        VectorSearchProperties properties = new VectorSearchProperties(
                "http://127.0.0.1:" + server.getAddress().getPort(),
                2_000,
                new VectorSearchProperties.Index(
                        dimension, 8, 100, 50, "./target/test-index", 300, 50, "f32"),
                null,
                null,
                null);
        return new ModelServiceClient(new ObjectMapper(), properties);
    }

    @Test
    @DisplayName("向量长度与配置维度不一致 -> ModelServiceException")
    void rejectsVectorWithWrongLength() {
        responseJson = "{\"vectors\":[[0.1,0.2,0.3]],\"dimension\":0,\"model\":\"stub\"}";

        ModelServiceException error = assertThrows(ModelServiceException.class,
                () -> client(4).embed(List.of("一段文本")));

        assertTrue(error.getMessage().contains("维度"), error.getMessage());
    }

    @Test
    @DisplayName("逐条长度正确时正常返回")
    void acceptsVectorWithExpectedLength() {
        responseJson = "{\"vectors\":[[0.1,0.2,0.3,0.4]],\"dimension\":4,\"model\":\"stub\"}";

        float[][] vectors = client(4).embed(List.of("一段文本"));

        assertEquals(1, vectors.length);
        assertEquals(4, vectors[0].length);
        assertEquals(0.2f, vectors[0][1], 1e-6f);
    }

    @Test
    @DisplayName("顶层 dimension 撒谎时也会被拒绝")
    void rejectsMismatchedTopLevelDimension() {
        responseJson = "{\"vectors\":[[0.1,0.2,0.3,0.4]],\"dimension\":8,\"model\":\"stub\"}";

        assertThrows(ModelServiceException.class,
                () -> client(4).embed(List.of("一段文本")));
    }
}
