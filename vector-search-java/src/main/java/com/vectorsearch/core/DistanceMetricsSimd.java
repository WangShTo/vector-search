package com.vectorsearch.core;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * 基于 JDK Vector API 的 SIMD 距离计算。
 *
 * <p>标量版本一次处理 1 个 float，这里一次处理 {@code SPECIES.length()} 个
 * （AVX2 上是 8，AVX-512 上是 16）。配合 {@code fma}（乘加融合）能把
 * 距离计算的循环体压成一条指令。
 *
 * <p><b>为什么这是加分项</b>：这不是背八股能背出来的东西，需要理解
 * CPU 的 SIMD 执行模型、内存对齐、以及尾部元素的处理。JMH 跑出来的
 * 加速比是可直接写进简历的真实数字。
 *
 * <h2>SQ8 融合内核</h2>
 *
 * <p>量化索引里存的是 int8，检索时若先把每条候选解码成 float[]
 *（{@code q / scale} 逐元素除法）再做内积，会多出一次写缓冲 + 一次读缓冲，
 * 而且除法没法被 fma 融合。这里直接把 byte 载入向量、用
 * {@code convertShape(B2F)} 扩成 float、与 query 做 fma，
 * <b>整个循环没有中间数组，除法也只做一次</b>（最后乘 invScale）。
 *
 * <p>int8 × int8 同理：两者的乘积最大 127×127=16129，512 维累加最大约
 * 8.26M，远小于 float 的精确整数上界 2^24，因此 float 累加不会溢出、
 * 也不会丢精度。最后统一乘 {@code (1/scale)^2}。
 *
 * <p><b>编译与运行要求</b>：Java 17 中该模块仍是 incubator，必须加
 * {@code --add-modules jdk.incubator.vector}。pom.xml 里已配置好
 * （编译、测试、spring-boot:run 三处）。
 */
public final class DistanceMetricsSimd {

    /**
     * SPECIES_PREFERRED 让 JVM 在运行时选当前 CPU 支持的最宽向量宽度。
     * 写死 SPECIES_256 会在只有 SSE 的老机器上退化，不推荐。
     */
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

    /** float lane 数：4（SSE/NEON）、8（AVX2）、16（AVX-512）。 */
    private static final int F_LEN = SPECIES.length();

    /**
     * 与 float lane 宽度匹配的 byte species。
     *
     * <p>一次载入 {@code 4 * F_LEN} 个 byte，再 {@code convertShape(B2F)}
     * 拆成 4 个 FloatVector。这样既不需要中间 float[]，也不会跨 species
     * 做不支持的转换。其他宽度（例如未来出现 32 lane）返回 null，
     * 调用方退回标量循环，<b>绝不抛 UnsupportedOperationException</b>。
     */
    private static final VectorSpecies<Byte> BYTE_SPECIES = switch (F_LEN) {
        case 4 -> ByteVector.SPECIES_128;
        case 8 -> ByteVector.SPECIES_256;
        case 16 -> ByteVector.SPECIES_512;
        default -> null;
    };

    /** 单次正好扩宽为 1 个 FloatVector 的 byte species（AVX2=64bit/8B，AVX-512=128bit/16B）。 */
    private static final VectorSpecies<Byte> BYTE_PART_SPECIES = switch (F_LEN) {
        case 8 -> ByteVector.SPECIES_64;
        case 16 -> ByteVector.SPECIES_128;
        default -> null;
    };

    private DistanceMetricsSimd() {
    }

    /** 当前运行平台实际使用的向量 lane 数（8 = AVX2，16 = AVX-512）。 */
    public static int laneWidth() {
        return SPECIES.length();
    }

    /** 内积。两个数组长度必须相等。 */
    public static float dot(float[] a, float[] b) {
        checkSameLength(a, b);
        return dot(a, 0, b, 0, a.length);
    }

    /**
     * 带偏移与长度的内积 —— <b>扁平存储的关键</b>。
     *
     * <p>把所有向量拼成一个大数组后，第 i 条向量的数据位于
     * {@code a[i * dimension]} 开始处。有了这个方法，就不必再把每条向量
     * 复制成独立的 {@code float[]}：直接传入整个大数组和偏移量即可。
     *
     * <p>这正是扁平化布局能与 SIMD 共存的原因 —— 数据连续，向量化加载
     * 反而比原来追着 {@code List<float[]>} 的引用跳转更友好。
     *
     * @param a       数组 A
     * @param aOffset A 的起始下标
     * @param b       数组 B
     * @param bOffset B 的起始下标
     * @param length  参与计算的元素个数
     */
    public static float dot(float[] a, int aOffset, float[] b, int bOffset, int length) {
        int i = 0;
        int bound = SPECIES.loopBound(length);
        FloatVector acc = FloatVector.zero(SPECIES);

        for (; i < bound; i += SPECIES.length()) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, aOffset + i);
            FloatVector vb = FloatVector.fromArray(SPECIES, b, bOffset + i);
            acc = va.fma(vb, acc);
        }

        float sum = acc.reduceLanes(VectorOperators.ADD);
        // 尾部（维度不是 lane 整数倍时才会进入）
        for (; i < length; i++) {
            sum += a[aOffset + i] * b[bOffset + i];
        }
        return sum;
    }

    /**
     * float × int8 融合内积（query 为 float，量化存储为 byte）。
     *
     * <p>返回 {@code Σ a[i] * (b[i] / scale)}。除法只在最后做一次。
     *
     * @param invScale 量化刻度的倒数 {@code 1 / scale}
     */
    public static float dotFloatByte(float[] a, int aOffset,
                                     byte[] b, int bOffset,
                                     int length, float invScale) {
        if (length <= 0) {
            return 0f;
        }
        if (BYTE_SPECIES == null) {
            return DistanceMetrics.dotFloatByteScalar(a, aOffset, b, bOffset, length, invScale);
        }

        int i = 0;
        if (BYTE_PART_SPECIES != null) {
            // 直接按 F_LEN 字节加载并单步 B2F（part=0），避免跨 lane extract 与高寄存器压力
            int stride = 2 * F_LEN;
            int bound = length - (length % stride);
            FloatVector acc0 = FloatVector.zero(SPECIES);
            FloatVector acc1 = FloatVector.zero(SPECIES);
            for (; i < bound; i += stride) {
                FloatVector v0 = (FloatVector) ByteVector.fromArray(BYTE_PART_SPECIES, b, bOffset + i)
                        .convertShape(VectorOperators.B2F, SPECIES, 0);
                FloatVector a0 = FloatVector.fromArray(SPECIES, a, aOffset + i);
                acc0 = a0.fma(v0, acc0);

                FloatVector v1 = (FloatVector) ByteVector.fromArray(BYTE_PART_SPECIES, b, bOffset + i + F_LEN)
                        .convertShape(VectorOperators.B2F, SPECIES, 0);
                FloatVector a1 = FloatVector.fromArray(SPECIES, a, aOffset + i + F_LEN);
                acc1 = a1.fma(v1, acc1);
            }
            float sum = acc0.add(acc1).reduceLanes(VectorOperators.ADD);
            for (; i < length; i++) {
                sum += a[aOffset + i] * b[bOffset + i];
            }
            return sum * invScale;
        }

        int stride = 4 * F_LEN;
        int bound = length - (length % stride);
        FloatVector acc0 = FloatVector.zero(SPECIES);
        FloatVector acc1 = FloatVector.zero(SPECIES);
        for (; i < bound; i += stride) {
            ByteVector bv = ByteVector.fromArray(BYTE_SPECIES, b, bOffset + i);
            acc0 = FloatVector.fromArray(SPECIES, a, aOffset + i)
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 0), acc0);
            acc1 = FloatVector.fromArray(SPECIES, a, aOffset + i + F_LEN)
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 1), acc1);
            acc0 = FloatVector.fromArray(SPECIES, a, aOffset + i + 2 * F_LEN)
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 2), acc0);
            acc1 = FloatVector.fromArray(SPECIES, a, aOffset + i + 3 * F_LEN)
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 3), acc1);
        }

        float sum = acc0.add(acc1).reduceLanes(VectorOperators.ADD);
        // 尾部标量收尾；仍然只累加原始乘积，最后统一乘 invScale
        for (; i < length; i++) {
            sum += a[aOffset + i] * b[bOffset + i];
        }
        return sum * invScale;
    }

    /**
     * int8 × int8 融合内积（两个量化存储直接比）。
     *
     * <p>返回 {@code Σ (a[i] / scale) * (b[i] / scale)}，即原始整数点积
     * 乘一次 {@code (1/scale)^2}。图构建阶段的节点-节点相似度走这条路径。
     *
     * @param invScaleSq 量化刻度倒数的平方 {@code (1/scale)^2}
     */
    public static float dotByteByte(byte[] a, int aOffset,
                                    byte[] b, int bOffset,
                                    int length, float invScaleSq) {
        if (length <= 0) {
            return 0f;
        }
        if (BYTE_SPECIES == null) {
            return DistanceMetrics.dotByteByteScalar(a, aOffset, b, bOffset, length, invScaleSq);
        }

        int i = 0;
        if (BYTE_PART_SPECIES != null) {
            // 每次只存活 2 个累加器 + 2 个扩宽向量，彻底避免 AVX2 16 YMM 寄存器溢出与 C2 内联退化
            int stride = 2 * F_LEN;
            int bound = length - (length % stride);
            FloatVector acc0 = FloatVector.zero(SPECIES);
            FloatVector acc1 = FloatVector.zero(SPECIES);
            for (; i < bound; i += stride) {
                FloatVector a0 = (FloatVector) ByteVector.fromArray(BYTE_PART_SPECIES, a, aOffset + i)
                        .convertShape(VectorOperators.B2F, SPECIES, 0);
                FloatVector b0 = (FloatVector) ByteVector.fromArray(BYTE_PART_SPECIES, b, bOffset + i)
                        .convertShape(VectorOperators.B2F, SPECIES, 0);
                acc0 = a0.fma(b0, acc0);

                FloatVector a1 = (FloatVector) ByteVector.fromArray(BYTE_PART_SPECIES, a, aOffset + i + F_LEN)
                        .convertShape(VectorOperators.B2F, SPECIES, 0);
                FloatVector b1 = (FloatVector) ByteVector.fromArray(BYTE_PART_SPECIES, b, bOffset + i + F_LEN)
                        .convertShape(VectorOperators.B2F, SPECIES, 0);
                acc1 = a1.fma(b1, acc1);
            }
            float sum = acc0.add(acc1).reduceLanes(VectorOperators.ADD);
            for (; i < length; i++) {
                sum += a[aOffset + i] * (float) b[bOffset + i];
            }
            return sum * invScaleSq;
        }

        int stride = 4 * F_LEN;
        int bound = length - (length % stride);
        FloatVector acc0 = FloatVector.zero(SPECIES);
        FloatVector acc1 = FloatVector.zero(SPECIES);
        for (; i < bound; i += stride) {
            ByteVector av = ByteVector.fromArray(BYTE_SPECIES, a, aOffset + i);
            ByteVector bv = ByteVector.fromArray(BYTE_SPECIES, b, bOffset + i);
            acc0 = ((FloatVector) av.convertShape(VectorOperators.B2F, SPECIES, 0))
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 0), acc0);
            acc1 = ((FloatVector) av.convertShape(VectorOperators.B2F, SPECIES, 1))
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 1), acc1);
            acc0 = ((FloatVector) av.convertShape(VectorOperators.B2F, SPECIES, 2))
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 2), acc0);
            acc1 = ((FloatVector) av.convertShape(VectorOperators.B2F, SPECIES, 3))
                    .fma((FloatVector) bv.convertShape(VectorOperators.B2F, SPECIES, 3), acc1);
        }

        float sum = acc0.add(acc1).reduceLanes(VectorOperators.ADD);
        for (; i < length; i++) {
            sum += a[aOffset + i] * (float) b[bOffset + i];
        }
        return sum * invScaleSq;
    }

    /** 平方欧氏距离。两个数组长度必须相等。 */
    public static float l2Squared(float[] a, float[] b) {
        checkSameLength(a, b);
        return l2Squared(a, 0, b, 0, a.length);
    }

    /** 带偏移与长度的平方欧氏距离。语义同 {@link #dot(float[], int, float[], int, int)}。 */
    public static float l2Squared(float[] a, int aOffset, float[] b, int bOffset, int length) {
        int i = 0;
        int bound = SPECIES.loopBound(length);
        FloatVector acc = FloatVector.zero(SPECIES);

        for (; i < bound; i += SPECIES.length()) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, aOffset + i);
            FloatVector vb = FloatVector.fromArray(SPECIES, b, bOffset + i);
            FloatVector diff = va.sub(vb);
            acc = diff.fma(diff, acc);
        }

        float sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < length; i++) {
            float d = a[aOffset + i] - b[bOffset + i];
            sum += d * d;
        }
        return sum;
    }

    private static void checkSameLength(float[] a, float[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    "向量维度不一致: " + a.length + " vs " + b.length);
        }
    }
}
