const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, Header, Footer, AlignmentType, HeadingLevel, BorderStyle,
  WidthType, ShadingType, PageNumber, PageBreak, LevelFormat
} = require("docx");

// ============================================================
// 通用工具函数（复用 generate_report.js 风格）
// ============================================================
const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

const BLUE_DARK = "1F4E79";
const BLUE_MID = "2E75B6";
const BLUE_LIGHT = "4472C4";
const GRAY = "333333";
const GRAY_LIGHT = "666666";
const RED = "C00000";

function p(text, opts = {}) {
  return new Paragraph({
    spacing: { before: opts.spaceBefore || 120, after: opts.spaceAfter || 120, line: opts.lineSpacing || 360 },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    indent: opts.indent ? { firstLine: 480 } : undefined,
    children: [new TextRun({
      text,
      font: opts.font || "Microsoft YaHei",
      size: opts.size || 21,
      bold: opts.bold || false,
      italics: opts.italics || false,
      color: opts.color || GRAY
    })]
  });
}

function pMulti(runs, opts = {}) {
  return new Paragraph({
    spacing: { before: opts.spaceBefore || 120, after: opts.spaceAfter || 120, line: opts.lineSpacing || 360 },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    indent: opts.indent ? { firstLine: 480 } : undefined,
    children: runs.map(r => new TextRun({
      text: r.text,
      font: r.font || "Microsoft YaHei",
      size: r.size || 21,
      bold: r.bold || false,
      italics: r.italics || false,
      color: r.color || GRAY
    }))
  });
}

function heading(text, level) {
  return new Paragraph({
    heading: level,
    spacing: { before: 360, after: 200 },
    children: [new TextRun({ text, font: "Microsoft YaHei" })]
  });
}

function emptyLine() {
  return new Paragraph({ spacing: { before: 60, after: 60 }, children: [] });
}

// 公式段落（居中，斜体，深蓝色）
function formula(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 200, after: 200 },
    children: [new TextRun({
      text,
      font: "Cambria Math",
      size: 22,
      italics: true,
      color: BLUE_DARK
    })]
  });
}

// 代码引用段落（等宽字体，灰底）
function codeBlock(lines) {
  const runs = [];
  lines.forEach((line, i) => {
    if (i > 0) runs.push(new TextRun({ text: "", break: 1 }));
    runs.push(new TextRun({
      text: line,
      font: "Consolas",
      size: 18,
      color: "2D2D2D"
    }));
  });
  return new Paragraph({
    spacing: { before: 160, after: 160, line: 300 },
    indent: { left: 480, right: 480 },
    border: {
      top: { style: BorderStyle.SINGLE, size: 1, color: "D0D0D0", space: 1 },
      bottom: { style: BorderStyle.SINGLE, size: 1, color: "D0D0D0", space: 1 },
      left: { style: BorderStyle.SINGLE, size: 6, color: BLUE_MID, space: 4 },
    },
    shading: { type: ShadingType.CLEAR, fill: "F8F8F8" },
    children: runs
  });
}

// 问题引用框（蓝色左边框 + 浅蓝背景）
function questionBox(text) {
  return new Paragraph({
    spacing: { before: 200, after: 200, line: 360 },
    indent: { left: 360, right: 360 },
    border: {
      left: { style: BorderStyle.SINGLE, size: 12, color: BLUE_MID, space: 6 },
    },
    shading: { type: ShadingType.CLEAR, fill: "EBF2FA" },
    children: [
      new TextRun({ text: "问题：", bold: true, font: "Microsoft YaHei", size: 22, color: BLUE_MID }),
      new TextRun({ text, font: "Microsoft YaHei", size: 21, color: GRAY })
    ]
  });
}

// 小标题（不是 heading 但是粗体蓝色）
function subTitle(text) {
  return new Paragraph({
    spacing: { before: 200, after: 100, line: 360 },
    children: [new TextRun({ text, bold: true, font: "Microsoft YaHei", size: 22, color: BLUE_LIGHT })]
  });
}

// ============================================================
// 构建文档内容
// ============================================================
const children = [];

// ---------- 封面 ----------
for (let i = 0; i < 5; i++) children.push(emptyLine());
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 600, after: 200 },
  children: [new TextRun({ text: "GET-FWPFCM-FGS", font: "Microsoft YaHei", size: 52, bold: true, color: BLUE_DARK })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 100, after: 100 },
  children: [new TextRun({ text: "技术问题回复文档", font: "Microsoft YaHei", size: 44, bold: true, color: BLUE_MID })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 80, after: 80 },
  children: [new TextRun({ text: "基于广义证据理论的特征加权可能性模糊C均值聚类框架", font: "Microsoft YaHei", size: 28, color: "555555" })]
}));
children.push(emptyLine());
children.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 400 },
  children: [new TextRun({ text: "问 题 回 复", font: "Microsoft YaHei", size: 36, bold: true, color: BLUE_DARK })]
}));
children.push(emptyLine());
children.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 200 },
  children: [new TextRun({ text: "2026年3月", font: "Microsoft YaHei", size: 24, color: "777777" })]
}));
children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 问题1：Fisher 判别比
// ============================================================
children.push(heading("问题一：Fisher判别比的来源与推导", HeadingLevel.HEADING_1));
children.push(questionBox("Fisher判别比：F(d) = Var_between(d) / (Var_within(d) + \u03B5) 这个式子咋来的啊"));

children.push(subTitle("1. 历史来源"));
children.push(p("Fisher判别比（Fisher Discriminant Ratio）最早由统计学家 Ronald A. Fisher 在1936年提出，用于解决\"如何找到一个方向，使得两类样本投影后尽可能分开\"的问题。其核心思想非常朴素：好的特征应该让不同类别的样本\"离得远\"（类间距离大），同时让同类样本\"聚得紧\"（类内散布小）。", { indent: true }));

children.push(subTitle("2. 直觉解释"));
children.push(p("假设我们有一个特征维度 d，想评估它对区分不同类别的贡献有多大。我们需要回答：", { indent: true }));
children.push(pMulti([
  { text: "类间差异（Var_between）：", bold: true },
  { text: "各个类别的均值之间偏离全局均值有多远？如果不同类在这个特征上均值差距很大，说明该特征有区分能力。" }
], { indent: true }));
children.push(pMulti([
  { text: "类内散布（Var_within）：", bold: true },
  { text: "每个类别内部的样本在这个特征上有多分散？如果类内样本本身就很散，即使类间均值有差异，也可能是\"假区分\"。" }
], { indent: true }));
children.push(p("Fisher比就是这两者的比值 \u2014\u2014 类间距离越大、类内散布越小，Fisher比越高，说明该特征越有区分力。", { indent: true }));

children.push(subTitle("3. 数学公式推导"));
children.push(p("设有 C 个类别，对特征维度 d：", { indent: true }));
children.push(p("\u2022 全局均值：\u03BC_global = (1/N) \u00D7 \u03A3_i x_{i,d}", { indent: true }));
children.push(p("\u2022 第 c 类均值：\u03BC_c = (1/n_c) \u00D7 \u03A3_{i\u2208class_c} x_{i,d}", { indent: true }));
children.push(p("\u2022 第 c 类方差：\u03C3\u00B2_c = (1/n_c) \u00D7 \u03A3_{i\u2208class_c} (x_{i,d} - \u03BC_c)\u00B2", { indent: true }));

children.push(p("则：", { indent: true }));
children.push(formula("S_between(d) = \u03A3_c  n_c \u00D7 (\u03BC_c - \u03BC_global)\u00B2"));
children.push(formula("S_within(d) = \u03A3_c  n_c \u00D7 \u03C3\u00B2_c"));
children.push(formula("F(d) = S_between(d) / (S_within(d) + \u03B5)"));

children.push(p("其中 \u03B5 = 1e-10 是一个极小常数，作用是防止分母为零（当所有样本在某维度完全相同时 S_within = 0）。", { indent: true }));

children.push(subTitle("4. 为什么用加权版本（n_c 作权重）"));
children.push(p("我们代码中使用的是加权 Fisher 比，即 S_between 和 S_within 中都乘以了类别样本数 n_c。这样做的好处是：当类别不平衡时（比如某类只有10个样本，另一类有200个样本），大类的统计量更可靠，加权后不会被小类的不稳定估计主导。", { indent: true }));

children.push(subTitle("5. 源代码对应（fwpfcm.py 第160-188行）"));
children.push(codeBlock([
  "# 全局均值",
  "global_mean = np.mean(X, axis=0)",
  "",
  "# 类间方差 S_between_f = \u03A3_c n_c \u00D7 (\u03BC_c - \u03BC_global)\u00B2",
  "S_between = np.zeros(n_features)",
  "for ci in range(n_classes):",
  "    S_between += class_counts[ci] * (class_means[ci] - global_mean) ** 2",
  "",
  "# 类内方差 S_within_f = \u03A3_c n_c \u00D7 \u03C3\u00B2_c",
  "S_within = np.zeros(n_features)",
  "for ci in range(n_classes):",
  "    S_within += class_counts[ci] * class_vars[ci]",
  "",
  "# Fisher 比",
  "F_ratio = S_between / (S_within + 1e-10)",
]));

children.push(subTitle("6. 与技术方案原始公式的对比"));
children.push(p("技术方案中最初写的是类间均值差的简单形式：D_f = \u03A3_{c\u2260d} |mean(f,c) - mean(f,d)| / (var(f,c) + var(f,d) + \u03B5)。在代码实现时，我们改用了更标准的 Fisher 判别比形式，因为：（1）加权版 Fisher 比是统计学中的经典公式，有完整的理论支撑；（2）更好地处理多类别（>2类）的情况；（3）对类别不平衡更鲁棒。两者的本质思想完全一致 \u2014\u2014 都是\"类间大 / 类内小 = 好特征\"。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 问题2：高斯隶属度
// ============================================================
children.push(heading("问题二：高斯隶属度的位置和替换原因", HeadingLevel.HEADING_1));
children.push(questionBox("高斯隶属度：这个部分具体是指哪里，以及高斯函数 g(x) = exp(-0.5\u00D7((x-\u03BC)/\u03C3)\u00B2) 为什么要替换？哪里出现问题或者什么思考角度呢？"));

children.push(subTitle("1. 具体位置"));
children.push(p("高斯隶属度出现在两处：", { indent: true }));
children.push(pMulti([
  { text: "位置一 \u2014\u2014 GBPA 权重初始化（fwpfcm.py 第190-205行）：", bold: true },
  { text: "在 _initialize_weights_gbpa() 方法中，计算每个特征维度上各样本对各类别的隶属度，用于估算 m(\u2205)_f（该特征维度的空集质量）。这里用高斯函数替代了三角形隶属度函数。" }
], { indent: true }));
children.push(pMulti([
  { text: "位置二 \u2014\u2014 Enhanced GBPA 模块（enhanced_gbpa.py）：", bold: true },
  { text: "在 calculate_gbpa() 方法中，作为三角形隶属度的备选方案，当三角形函数出现问题时自动切换到高斯函数。" }
], { indent: true }));

children.push(subTitle("2. 替换三角形函数的原因"));
children.push(p("原始 GET 文献使用的是三角形隶属度函数（基于 min/mean/max 构建三角形区间）。三角形函数有一个致命的缺陷：存在硬边界。", { indent: true }));

children.push(pMulti([
  { text: "问题本质：", bold: true },
  { text: "三角形隶属度函数在 [min, max] 区间外直接返回 0。也就是说，如果一个样本的某个特征值稍微超出训练集的范围，它对该类的隶属度就直接变成 0 了。" }
], { indent: true }));

children.push(p("这在实际使用中会导致以下严重问题：", { indent: true }));

children.push(pMulti([
  { text: "（1）数据标准化后范围扩展：", bold: true },
  { text: "我们的流程中对数据做了 z-score 标准化。标准化后测试样本很容易出现超出训练集 [min, max] 范围的值（因为标准化是基于训练集统计量计算的），这时三角形隶属度直接为 0，导致大量样本\"不属于任何类\"。" }
], { indent: true }));

children.push(pMulti([
  { text: "（2）隶属度突变不连续：", bold: true },
  { text: "三角形函数在边界处的导数不连续（从正斜率突变为 0），这种不连续性会让后续的权重计算和证据融合产生不稳定的结果。" }
], { indent: true }));

children.push(pMulti([
  { text: "（3）对新数据的泛化差：", bold: true },
  { text: "开放世界场景中，测试数据本来就可能包含未知类别的样本，这些样本在多个特征上都可能超出已知类别的范围。三角形函数会让这些样本在所有类别上隶属度都为 0，无法区分\"略微偏离已知类\"和\"完全属于未知类\"。" }
], { indent: true }));

children.push(subTitle("3. 高斯函数的优势"));
children.push(formula("g(x) = exp( -(x - \u03BC)\u00B2 / (2\u03C3\u00B2) )"));

children.push(p("高斯函数没有硬边界 \u2014\u2014 它随着距离增大渐近趋向 0，但永远不会精确等于 0。这意味着：", { indent: true }));
children.push(p("\u2022 离类中心稍远的样本仍有一定隶属度，过渡平滑", { indent: true }));
children.push(p("\u2022 距离非常远的样本隶属度接近 0 但不是 0，不会导致计算崩溃", { indent: true }));
children.push(p("\u2022 函数处处可导，数值稳定性好", { indent: true }));
children.push(p("\u2022 只需要均值 \u03BC 和标准差 \u03C3 两个参数，不需要 min/max，参数估计更稳健", { indent: true }));

children.push(subTitle("4. 源代码对应（fwpfcm.py 第193-205行）"));
children.push(codeBlock([
  "# 对每个特征维度，用高斯隶属度计算 m(\u2205)_f",
  "for f in range(n_features):",
  "    total_membership = np.zeros(n_samples)",
  "    for ci, c in enumerate(classes):",
  "        mu_c = class_means[ci, f]",
  "        sigma_c = np.sqrt(class_vars[ci, f])",
  "        # 高斯隶属度：exp(-(x-\u03BC)\u00B2 / (2\u03C3\u00B2))",
  "        total_membership += np.exp(",
  "            -((X[:, f] - mu_c) ** 2) / (2 * sigma_c ** 2 + 1e-10))",
  "    ",
  "    # m(\u2205)_f = mean(max(0, 1 - total_membership))",
  "    empty_mass_per_sample = np.clip(1.0 - total_membership, 0.0, 1.0)",
  "    feature_empty_mass[f] = np.mean(empty_mass_per_sample)",
]));

children.push(subTitle("5. 总结"));
children.push(p("简单来说：三角形隶属度有\"非0即全\"的硬判断问题，在数据标准化和开放世界场景下容易产生大量零值，导致权重计算失败。高斯隶属度用平滑的钟形曲线替代了硬边界的三角形，从根本上解决了这个问题。这是一个实用性驱动的工程改进，数学思路并不复杂。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 问题3：自适应b
// ============================================================
children.push(heading("问题三：自适应b参数的设计思路", HeadingLevel.HEADING_1));
children.push(questionBox("自适应b：b_adaptive = b_base \u00D7 overlap_factor \u00D7 balance_factor \u00D7 dim_factor 这个式子咋出来的，就是怎么考虑然后写出来的啊"));

children.push(subTitle("1. b 参数的作用"));
children.push(p("在 FWPFCM 的目标函数 J = \u03A3 (a\u00B7u^m + b\u00B7t^\u03B7) \u00D7 d\u00B2 中，a 和 b 分别控制\"模糊隶属度\"和\"典型性\"对聚类结果的影响权重。b 越大，典型性（typicality）对结果影响越大；b 越小，算法越接近纯 FCM（只看隶属度）。", { indent: true }));
children.push(p("问题是：不同的数据集特征差异很大，用同一个固定 b 值不可能都表现好。比如类别重叠严重的数据集需要小的 b（让 FCM 隶属度主导），而类别分离良好的数据集可以用大的 b。所以我们需要让 b 能根据数据的特征自动调整。", { indent: true }));

children.push(subTitle("2. 乘法组合的设计逻辑"));
children.push(p("我们选择乘法组合而不是加法组合，是因为：", { indent: true }));
children.push(p("\u2022 各因子独立作用：每个因子衡量数据的一个方面，互不干扰", { indent: true }));
children.push(p("\u2022 任一因子报警都能有效缩小 b：如果某个因子返回 0.1，不管其他因子多大，最终 b 都会被大幅缩小", { indent: true }));
children.push(p("\u2022 所有因子上限为 1.0，所以只能缩小不能放大（b_base 是用户设定的上限）", { indent: true }));
children.push(p("这种\"安全阀\"设计确保了自适应不会让 b 变得比用户设定值更大。", { indent: true }));

children.push(subTitle("3. 三个因子的详细解释"));

children.push(pMulti([
  { text: "（1）overlap_factor \u2014\u2014 类间分离度因子", bold: true, color: BLUE_MID }
], { spaceBefore: 200 }));
children.push(p("衡量标准：类间距离 / 类内标准差 = separation_ratio", { indent: true }));
children.push(codeBlock([
  "# 计算平均类间距离",
  "for i in range(n_classes):",
  "    for j in range(i+1, n_classes):",
  "        inter_dists.append(np.linalg.norm(class_means[i] - class_means[j]))",
  "avg_inter_dist = np.mean(inter_dists)",
  "",
  "# 分离比 = 类间距离 / 平均类内标准差",
  "separation_ratio = avg_inter_dist / (avg_intra_std + 1e-10)",
]));
children.push(p("直觉：如果类别之间距离很近（重叠严重），典型性会把边界样本错误地拉走，所以需要减小 b。阈值的设定基于经验：", { indent: true }));
children.push(p("\u2022 separation_ratio > 3.0 \u2192 overlap_factor = 1.0（分离很好，保持 b）", { indent: true }));
children.push(p("\u2022 separation_ratio > 2.0 \u2192 overlap_factor = 0.8（较好分离）", { indent: true }));
children.push(p("\u2022 separation_ratio > 1.0 \u2192 overlap_factor = 0.5（有重叠，缩小 b）", { indent: true }));
children.push(p("\u2022 separation_ratio \u2264 1.0 \u2192 overlap_factor = 0.1（严重重叠，如 Haberman，大幅缩小）", { indent: true }));

children.push(pMulti([
  { text: "（2）balance_factor \u2014\u2014 类别平衡度因子", bold: true, color: BLUE_MID }
], { spaceBefore: 200 }));
children.push(p("衡量标准：类别样本数的变异系数（CV = 标准差 / 均值）", { indent: true }));
children.push(codeBlock([
  "balance_cv = np.std(class_counts) / (np.mean(class_counts) + 1e-10)",
]));
children.push(p("直觉：当类别严重不平衡时（比如一个类只有 20 个样本，另一个有 500 个），大类的典型性会\"吞噬\"小类 \u2014\u2014 因为典型性是绝对度量，大类中心附近的样本更多，典型性天然更高。缩小 b 可以减少这种不公平的影响。", { indent: true }));
children.push(p("\u2022 CV > 0.6 \u2192 balance_factor = 0.3（严重不平衡）", { indent: true }));
children.push(p("\u2022 CV > 0.3 \u2192 balance_factor = 0.6（中度不平衡）", { indent: true }));
children.push(p("\u2022 CV \u2264 0.3 \u2192 balance_factor = 1.0（基本平衡）", { indent: true }));

children.push(pMulti([
  { text: "（3）dim_factor \u2014\u2014 维度因子", bold: true, color: BLUE_MID }
], { spaceBefore: 200 }));
children.push(p("衡量标准：特征维度数 n_features", { indent: true }));
children.push(p("直觉：高维空间中的距离度量容易失效（\"维度灾难\"），典型性依赖于距离计算，高维时典型性估计的噪声更大。适度缩小 b 可以降低不可靠的典型性对结果的影响。", { indent: true }));
children.push(p("\u2022 n_features > 15 \u2192 dim_factor = 0.8（高维，缩小 b）", { indent: true }));
children.push(p("\u2022 n_features \u2264 5 \u2192 dim_factor = 0.9（低维也适度缩小）", { indent: true }));
children.push(p("\u2022 其他 \u2192 dim_factor = 1.0（中等维度保持）", { indent: true }));

children.push(subTitle("4. 完整源代码（fwpfcm.py 第720-808行）"));
children.push(codeBlock([
  "def _compute_adaptive_b(self, X, y_train=None):",
  "    b_base = self.b  # 用户设定的基准值",
  "    ...",
  "    # 综合计算",
  "    b_adaptive = b_base * overlap_factor * balance_factor * dim_factor",
  "    # 约束范围 [0.001, 1.0]",
  "    b_adaptive = np.clip(b_adaptive, 0.001, 1.0)",
  "    return b_adaptive",
]));

children.push(subTitle("5. 设计总结"));
children.push(p("这个公式不是从某篇论文中直接拿来的，而是针对我们算法在不同数据集上遇到的具体问题设计的。核心思路很简单：b 参数对数据的三个方面敏感（分离度、平衡度、维度），所以各给一个因子来量化，乘法组合保证\"只缩小不放大\"。阈值的选择通过在 7 个 UCI 数据集上的实验验证和调优确定。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 问题4：簇退化检测与多策略修复
// ============================================================
children.push(heading("问题四：簇退化检测与多策略修复", HeadingLevel.HEADING_1));
children.push(questionBox("簇退化检测与多策略修复：这部分没看懂，动态阈值是指谁，为什么要双重检测"));

children.push(subTitle("1. 什么是\"簇退化\""));
children.push(p("在 FCM / FWPFCM 迭代过程中，有时候某些簇会\"退化\" \u2014\u2014 也就是说，某个聚类中心变得\"名存实亡\"，几乎没有样本被分配到它那里。这会导致：", { indent: true }));
children.push(p("\u2022 浪费一个簇的名额（本来应该有 K 个簇，实际只有 K-1 个在工作）", { indent: true }));
children.push(p("\u2022 聚类结果不准确（某个真实类别的样本被迫分到其他簇）", { indent: true }));
children.push(p("\u2022 后续的 FGS 估计受影响（因为有些簇是空的）", { indent: true }));

children.push(subTitle("2. 动态阈值是什么"));
children.push(p("动态阈值是指判断一个簇是否退化的标准。我们用的是：", { indent: true }));
children.push(formula("min_size = max(3, int(N/K \u00D7 0.10))"));
children.push(p("其中 N 是总样本数，K 是聚类数。含义是：期望每个簇应该有 N/K 个样本，如果某个簇的实际样本数低于期望值的 10%（且至少 3 个），就认为它退化了。", { indent: true }));

children.push(pMulti([
  { text: "为什么叫\"动态\"：", bold: true },
  { text: "因为这个阈值会根据数据集大小 N 和聚类数 K 自动变化。比如 Iris 数据集 150 个样本分 3 簇，期望每簇 50 个，min_size = max(3, 5) = 5；Robot 数据集 5456 个样本分 4 簇，期望每簇 1364 个，min_size = max(3, 136) = 136。这比使用固定阈值（如\"低于 5 个就退化\"）要合理得多。" }
], { indent: true }));

children.push(subTitle("3. 为什么需要双重检测"));
children.push(p("我们用两个标准来检测退化簇：", { indent: true }));

children.push(pMulti([
  { text: "标准1 \u2014\u2014 硬标签计数：", bold: true },
  { text: "对每个样本取隶属度最大的簇作为\"硬标签\"，统计每个簇被分配了多少个样本。如果某簇样本数 < min_size，就是退化。" }
], { indent: true }));
children.push(codeBlock([
  "# 标准1: 硬标签分配的样本数过少",
  "hard_labels = np.argmax(self.U, axis=0)",
  "cluster_sizes = [np.sum(hard_labels == k) for k in range(K)]",
  "size_degenerate = set(np.where(cluster_sizes < min_size)[0])",
]));

children.push(pMulti([
  { text: "标准2 \u2014\u2014 隶属度集中度：", bold: true },
  { text: "检查每个簇的\"最忠实\"样本的隶属度。如果某个簇对所有样本的最大隶属度都低于 1.5/K，说明没有任何样本\"强烈属于\"该簇 \u2014\u2014 这个簇虽然可能通过硬标签分到了一些样本，但这些样本其实是被\"勉强\"分配的。" }
], { indent: true }));
children.push(codeBlock([
  "# 标准2: 隶属度集中度过低",
  "for k in range(K):",
  "    max_membership_k = np.max(self.U[k, :])",
  "    membership_threshold = 1.5 / K",
  "    if max_membership_k < membership_threshold:",
  "        degenerate_clusters.add(k)",
]));

children.push(pMulti([
  { text: "为什么需要两个标准？", bold: true },
  { text: "因为它们各自能捕获不同类型的退化：" }
], { indent: true, spaceBefore: 200 }));
children.push(p("\u2022 标准1能检测\"显性退化\"：某个簇明显没有样本了", { indent: true }));
children.push(p("\u2022 标准2能检测\"隐性退化\"：某个簇看起来有样本（硬标签分配了一些），但实际上这些样本对它的隶属度都很低，它们只是因为\"没有更好的选择\"才被分到这里。这种情况下仅靠标准1检测不出来。", { indent: true }));

children.push(subTitle("4. 退化后如何修复"));
children.push(p("检测到退化簇后，采用两种修复策略：", { indent: true }));
children.push(pMulti([
  { text: "策略A（优先）\u2014\u2014 从最大簇的边缘拆分：", bold: true },
  { text: "找到样本最多的簇，在其边缘区域（距离中心 1~2\u03C3 范围内）中寻找密度最高的点作为新的簇中心。这样做的好处是，拆分出来的子簇通常是有实际意义的（可能是原来被合并在一起的两个真实类别）。" }
], { indent: true }));
children.push(pMulti([
  { text: "策略B（备选）\u2014\u2014 全局最远点重置：", bold: true },
  { text: "如果策略A找不到合适的拆分区域（比如源簇太小），就从全局中选择离所有正常中心最远的点作为新的簇中心。" }
], { indent: true }));

children.push(subTitle("5. 检测频率"));
children.push(p("退化检测不是每次迭代都做的，而是有一个频率控制：前30次迭代每3次检测一次（因为早期簇还不稳定，退化频繁），之后每5次检测一次（后期算法趋于收敛，不需要太频繁）。这平衡了检测的及时性和计算开销。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 问题5：模糊指数退火
// ============================================================
children.push(heading("问题五：模糊指数退火与衰减策略", HeadingLevel.HEADING_1));
children.push(questionBox("模糊指数退火：为什么采用余弦衰减策略"));

children.push(subTitle("1. 什么是模糊指数退火"));
children.push(p("模糊指数 m 控制着 FCM 算法中隶属度的\"模糊程度\"。m 越大，隶属度越均匀（样本看起来\"同等属于\"所有簇）；m 越接近 1，隶属度越锐利（接近硬聚类，样本几乎只属于一个簇）。", { indent: true }));
children.push(p("\"退火\"（Annealing）的思想来自物理学中的模拟退火算法：先在\"高温\"状态下（m 较大）广泛搜索，再逐步\"降温\"（减小 m）到精确收敛。具体来说：", { indent: true }));
children.push(p("\u2022 早期 m 较大（如 2.5）：隶属度模糊，每个样本对多个簇都有较高隶属度 \u2192 算法能\"看到\"更多可能性，不容易陷入局部最优", { indent: true }));
children.push(p("\u2022 后期 m 减小到目标值（如 2.0）：隶属度变锐利 \u2192 算法做出明确的聚类决策，收敛到精确解", { indent: true }));

children.push(subTitle("2. 实际采用的衰减策略"));
children.push(p("从源代码来看（fwpfcm.py 第893-901行），实际实现采用的是线性衰减策略：", { indent: true }));
children.push(codeBlock([
  "if self.anneal_m:",
  "    m_start = min(self.m + 0.5, 3.0)  # 起始m = 目标m + 0.5",
  "    progress = min(iteration / (self.max_iter * 0.5), 1.0)",
  "    current_m = m_start - (m_start - self.m) * progress",
]));
children.push(p("这里 progress 从 0 线性增长到 1（在前半程迭代完成），current_m 从 m_start 线性下降到 self.m。", { indent: true }));

children.push(subTitle("3. 为什么用渐进衰减而非突变"));
children.push(p("无论是线性衰减还是余弦衰减，核心思路是一样的 \u2014\u2014 渐进变化。如果突然把 m 从 2.5 降到 2.0，会导致：", { indent: true }));
children.push(p("\u2022 隶属度矩阵突变：所有样本的隶属度分布瞬间改变，聚类中心被迫大幅调整", { indent: true }));
children.push(p("\u2022 目标函数跳跃：优化过程中出现不连续性，可能导致收敛失败", { indent: true }));
children.push(p("\u2022 簇退化风险增加：突变可能让某些边界样本瞬间\"跳槽\"，导致某些簇突然变空", { indent: true }));
children.push(p("渐进衰减则保证了每次迭代 m 只有微小变化，隶属度矩阵平滑过渡，算法始终在稳定的轨道上运行。", { indent: true }));

children.push(subTitle("4. 线性衰减 vs 余弦衰减"));
children.push(p("技术方案中最初设计了余弦衰减（类似深度学习中的 cosine annealing learning rate），公式为：", { indent: true }));
children.push(formula("m(t) = m_target + 0.5 \u00D7 (m_start - m_target) \u00D7 (1 + cos(\u03C0 \u00D7 t / T))"));
children.push(p("余弦衰减的特点是\"两头慢、中间快\" \u2014\u2014 刚开始缓慢降温（充分探索），中间加速，最后又慢慢收敛。但在实际实验中，简单的线性衰减已经能达到很好的效果，而且更容易理解和调参，所以代码中最终采用了线性版本。两者的效果差异在我们的数据集上并不显著。", { indent: true }));

children.push(subTitle("5. 退火的触发条件"));
children.push(p("退火策略通过 anneal_m=True 参数启用。从消融实验结果来看（w/o Anneal 变体），退火在大多数数据集上影响较小，主要在 Glass 和 Robot 上有轻微影响。这说明在当前的参数配置和FCM热身策略下，退火更多是一个\"保险机制\" \u2014\u2014 在遇到特别困难的初始化时防止陷入局部最优。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 问题6：可视化视图
// ============================================================
children.push(heading("问题六：可视化视图", HeadingLevel.HEADING_1));
children.push(questionBox("可视化视图：是不是我的也需要这种图啊，这种可以加吗？"));

children.push(subTitle("1. 回答"));
children.push(p("是的，可视化图表对于论文和报告来说是非常重要的，建议一定要加。可视化能让评审/读者直观理解算法的效果和行为，比纯数字表格更有说服力。", { indent: true }));
children.push(p("当然可以加！我们的项目已经生成了 5 种可视化图表，存放在 results/figures/ 目录下，可以直接使用。", { indent: true }));

children.push(subTitle("2. 已有的 5 种可视化图表"));
children.push(emptyLine());

const figDir = path.join(__dirname, "results", "figures");
function tryReadImage(name) {
  const fp = path.join(figDir, name);
  if (fs.existsSync(fp)) return fs.readFileSync(fp);
  return null;
}

const figureDescs = [
  {
    file: "clustering_scatter.png",
    title: "（1）聚类结果散点图（clustering_scatter.png）",
    desc: "将高维数据通过 PCA 降维到 2D 后，用不同颜色标记各簇的样本。可以直观看到簇的分布、边界和重叠情况。这是聚类论文中最常见的图，几乎是必须的。"
  },
  {
    file: "convergence_curve.png",
    title: "（2）收敛曲线（convergence_curve.png）",
    desc: "展示目标函数 J 随迭代次数的变化。能说明算法的收敛速度和稳定性。如果曲线平滑下降并趋于稳定，说明算法行为良好。"
  },
  {
    file: "feature_weights.png",
    title: "（3）特征权重分布（feature_weights.png）",
    desc: "以柱状图展示各特征维度的权重值。能直观看出哪些特征对聚类贡献最大，验证 GBPA 权重引导的效果。这是本文创新点的重要佐证。"
  },
  {
    file: "fgs_curve.png",
    title: "（4）FGS 模糊间隙统计曲线（fgs_curve.png）",
    desc: "展示 Gap(K) 随 K 值变化的曲线。峰值位置对应最优聚类数。能说明 FGS 对聚类数目估计的准确性。"
  },
  {
    file: "m_empty_distribution.png",
    title: "（5）m(\u2205) 证据分布（m_empty_distribution.png）",
    desc: "展示各样本的空集质量 m(\u2205) 的分布，以及动态阈值 \u03C4 的位置。高于阈值的是疑似未知类别样本。这是开放世界识别能力的核心可视化。"
  }
];

for (const fig of figureDescs) {
  children.push(pMulti([
    { text: fig.title, bold: true, color: BLUE_MID }
  ], { spaceBefore: 200 }));
  children.push(p(fig.desc, { indent: true }));
  
  const imgData = tryReadImage(fig.file);
  if (imgData) {
    const ext = fig.file.split(".").pop();
    children.push(new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 160, after: 160 },
      children: [new ImageRun({
        type: ext,
        data: imgData,
        transformation: { width: 480, height: 340 },
        altText: { title: fig.title, description: fig.desc, name: fig.file }
      })]
    }));
  }
}

children.push(subTitle("3. 论文中建议使用的图表"));
children.push(p("对于写论文来说，建议至少包含以下可视化：", { indent: true }));
children.push(p("\u2022 必须：聚类散点图（展示效果）、对比实验柱状图/表格（展示优越性）", { indent: true }));
children.push(p("\u2022 推荐：收敛曲线（证明收敛性）、特征权重图（验证创新点）、FGS 曲线（验证 K 值估计）", { indent: true }));
children.push(p("\u2022 可选：m(\u2205) 分布图（如果强调开放世界能力）、消融实验对比图、运行时间对比图", { indent: true }));

children.push(subTitle("4. 如何生成这些图"));
children.push(p("这些图表的生成代码已经集成在项目中（通过 matplotlib 实现），运行实验脚本时会自动生成并保存到 results/figures/ 目录。如果需要自定义样式（如更改颜色方案、字体大小等），可以修改可视化代码部分的参数。", { indent: true }));

// ============================================================
// 构建文档
// ============================================================
const doc = new Document({
  styles: {
    default: {
      document: {
        run: { font: "Microsoft YaHei", size: 21 }
      }
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Microsoft YaHei", color: BLUE_DARK },
        paragraph: { spacing: { before: 360, after: 240 }, outlineLevel: 0 }
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Microsoft YaHei", color: BLUE_MID },
        paragraph: { spacing: { before: 240, after: 180 }, outlineLevel: 1 }
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Microsoft YaHei", color: BLUE_LIGHT },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 2 }
      }
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1440, right: 1200, bottom: 1440, left: 1200 }
      }
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ text: "GET-FWPFCM-FGS \u6280\u672F\u95EE\u9898\u56DE\u590D", font: "Microsoft YaHei", size: 16, color: "999999", italics: true })]
        })]
      })
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "- ", font: "Microsoft YaHei", size: 16, color: "999999" }),
            new TextRun({ children: [PageNumber.CURRENT], font: "Microsoft YaHei", size: 16, color: "999999" }),
            new TextRun({ text: " -", font: "Microsoft YaHei", size: 16, color: "999999" })
          ]
        })]
      })
    },
    children
  }]
});

// ============================================================
// 输出
// ============================================================
const outPath = path.join(__dirname, "GET-FWPFCM-FGS_\u95EE\u9898\u56DE\u590D.docx");
Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync(outPath, buffer);
  console.log("QA Report generated:", outPath);
  console.log("Size:", (buffer.length / 1024).toFixed(1), "KB");
}).catch(err => {
  console.error("Error:", err);
});
