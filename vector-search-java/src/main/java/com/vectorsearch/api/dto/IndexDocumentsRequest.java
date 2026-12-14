package com.vectorsearch.api.dto;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.util.List;

/**
 * 批量索引请求。
 *
 * <p>刻意做成<b>批量</b>接口而不是单条：Java 侧一次把 N 条文本发给 Python，
 * N 次模型 forward 合并成一次，N 次网络往返压缩成一次。
 * 灌 10 万条数据时，这个设计决定了是几分钟还是几小时。
 *
 * <p><b>为什么还要限 1000 条</b>：批量调用是「一次网络往返」，
 * 但模型服务端的单次请求超时是 5 秒（{@code model-timeout-ms}）。
 * 一次塞 10 万条进去只会在 5 秒后超时，然后整批失败 ——
 * 限流 + 调用方分批才是能跑完的做法（上传接口按 64 条一批切分）。
 */
public record IndexDocumentsRequest(
        @NotEmpty(message = "documents 不能为空")
        @Size(max = 1000, message = "documents 一次最多 1000 条")
        @Valid
        List<@NotNull(message = "documents 里不能有 null 元素") IndexDocumentRequest> documents
) {
}
