# ---- 构建阶段 ----
#
# 构建和运行都必须用 JDK 21。
# 项目的 <java.version> 是 21，并且通过 --add-modules 引入了
# jdk.incubator.vector —— 这是孵化器模块，只有在 JDK 21 里才存在。
# 用 JDK 17 构建会直接失败（找不到模块），用 JDK 17 运行会在
# DistanceMetricsSimd 初始化时抛 NoClassDefFoundError。
FROM maven:3.9-eclipse-temurin-21 AS build

WORKDIR /build

# 先只拷 pom 再预拉依赖：只要 pom 没变，改业务代码就不会重新下载依赖。
# 首次构建约几分钟，之后重建镜像十几秒。
COPY pom.xml .
RUN mvn -B -ntp dependency:go-offline

COPY src ./src
RUN mvn -B -ntp package -DskipTests

# ---- 运行阶段 ----
FROM eclipse-temurin:21-jre

# curl 只用于容器 HEALTHCHECK；装完立刻清 apt 列表，别把包索引留在镜像里
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 10001 -m appuser

WORKDIR /app

# spring-boot-maven-plugin 会打出一个可执行 jar；repkg 之前的原件是 .jar.original，
# 不会被 *.jar 匹配到
COPY --from=build /build/target/*.jar app.jar

# 索引落盘目录。compose 里挂成 named volume ——
# 不挂的话每次重建容器索引都会丢，持久化就白做了
ENV VECTOR_SEARCH_DATA_DIR=/app/data/index

# 数据目录必须对非 root 用户可写，否则第一次落盘就会 Permission denied
RUN mkdir -p /app/data/index && chown -R appuser:appuser /app

# 非 root 运行：即使服务被攻破，也不该直接拿到 root 权限
USER appuser

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8080/api/stats || exit 1

# --add-modules 必须放在 ENTRYPOINT 里，而不是 JAVA_TOOL_OPTIONS：
# JAVA_TOOL_OPTIONS 会被所有 JVM 继承（包括镜像里任何工具 JVM），
# 而且它会把参数打到 stderr，掩盖真正的启动错误。
ENTRYPOINT ["java", "--add-modules", "jdk.incubator.vector", "-jar", "app.jar"]
