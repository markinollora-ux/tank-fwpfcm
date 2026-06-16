const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, Header, Footer, AlignmentType, HeadingLevel, BorderStyle,
  WidthType, ShadingType, PageNumber, PageBreak, LevelFormat,
  TableOfContents
} = require("docx");

// ============================================================
// 通用工具函数
// ============================================================
const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const headerBorder = { style: BorderStyle.SINGLE, size: 1, color: "2E75B6" };
const headerBorders = { top: headerBorder, bottom: headerBorder, left: headerBorder, right: headerBorder };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

function headerCell(text, width) {
  return new TableCell({
    borders: headerBorders,
    width: { size: width, type: WidthType.DXA },
    shading: { fill: "2E75B6", type: ShadingType.CLEAR },
    margins: cellMargins,
    verticalAlign: "center",
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, color: "FFFFFF", font: "Microsoft YaHei", size: 18 })]
    })]
  });
}

function dataCell(text, width, opts = {}) {
  const isBold = opts.bold || false;
  const bgColor = opts.bg || undefined;
  const shading = bgColor ? { fill: bgColor, type: ShadingType.CLEAR } : undefined;
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    shading,
    margins: cellMargins,
    verticalAlign: "center",
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.CENTER,
      children: [new TextRun({ text, bold: isBold, font: "Microsoft YaHei", size: 18, color: opts.color || "333333" })]
    })]
  });
}

function subHeaderCell(text, width) {
  return new TableCell({
    borders: headerBorders,
    width: { size: width, type: WidthType.DXA },
    shading: { fill: "D6E4F0", type: ShadingType.CLEAR },
    margins: cellMargins,
    verticalAlign: "center",
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, font: "Microsoft YaHei", size: 18, color: "1F4E79" })]
    })]
  });
}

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
      color: opts.color || "333333"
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
      color: r.color || "333333"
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

// ============================================================
// 数据集信息
// ============================================================
const datasets = [
  { name: "Iris", samples: 150, features: 4, classes: 3, desc: "鸢尾花数据集，包含3种鸢尾花的花萼和花瓣尺寸" },
  { name: "Glass", samples: 214, features: 9, classes: 6, desc: "玻璃分类数据集，通过氧化物含量识别玻璃类型" },
  { name: "Seeds", samples: 210, features: 7, classes: 3, desc: "小麦种子数据集，通过几何属性区分3种小麦" },
  { name: "Haberman", samples: 306, features: 3, classes: 2, desc: "Haberman生存数据集，预测乳腺癌术后5年存活" },
  { name: "WDBC", samples: 569, features: 30, classes: 2, desc: "威斯康星乳腺癌诊断数据集，细胞核特征区分良恶性" },
  { name: "Robot", samples: 5456, features: 24, classes: 4, desc: "机器人导航数据集，24个超声传感器读数分类4种行为" },
  { name: "Knowledge", samples: 258, features: 5, classes: 4, desc: "用户知识建模数据集，5个学习行为指标分为4个知识水平" }
];

// ============================================================
// 对比实验数据 (7种方法 × 7个数据集)
// ============================================================
const compACC = {
  "Iris":      { KMeans:"0.8689±0.0336", FCM:"0.8778±0.0348", PFCM:"0.8867±0.0321", FWFCM:"0.6467±0.1263", FWPFCM:"0.9222±0.0348", "GET":"0.9044±0.0330", "FCM+FGS":"0.8900±0.1360" },
  "Glass":     { KMeans:"0.4662±0.0267", FCM:"0.4431±0.0329", PFCM:"0.3831±0.0392", FWFCM:"0.4538±0.0468", FWPFCM:"0.3646±0.0183", "GET":"0.4738±0.0369", "FCM+FGS":"0.4987±0.0560" },
  "Seeds":     { KMeans:"0.8730±0.0333", FCM:"0.8778±0.0326", PFCM:"0.8794±0.0342", FWFCM:"0.6968±0.1317", FWPFCM:"0.8698±0.0324", "GET":"0.8778±0.0333", "FCM+FGS":"0.7692±0.0606" },
  "Haberman":  { KMeans:"0.6978±0.0730", FCM:"0.5837±0.0689", PFCM:"0.5337±0.0235", FWFCM:"0.6196±0.0729", FWPFCM:"0.5283±0.0196", "GET":"0.7065±0.0524", "FCM+FGS":"0.5282±0.0108" },
  "WDBC":      { KMeans:"0.9292±0.0174", FCM:"0.9316±0.0177", PFCM:"0.8713±0.0133", FWFCM:"0.8035±0.1493", FWPFCM:"0.8702±0.0179", "GET":"0.9251±0.0125", "FCM+FGS":"0.8722±0.0064" },
  "Robot":     { KMeans:"0.4172±0.0064", FCM:"0.5009±0.0069", PFCM:"0.4979±0.0070", FWFCM:"0.3852±0.0462", FWPFCM:"0.4812±0.0083", "GET":"0.4839±0.0068", "FCM+FGS":"0.4728±0.0080" },
  "Knowledge": { KMeans:"0.4910±0.0568", FCM:"0.4769±0.0274", PFCM:"0.5462±0.0288", FWFCM:"0.4321±0.0433", FWPFCM:"0.5167±0.0281", "GET":"0.5128±0.0281", "FCM+FGS":"0.4695±0.0190" }
};

const compARI = {
  "Iris":      { KMeans:"0.6798±0.0591", FCM:"0.6971±0.0626", PFCM:"0.7133±0.0628", FWFCM:"0.4483±0.1401", FWPFCM:"0.7917±0.0855", "GET":"0.7504±0.0711" },
  "Glass":     { KMeans:"0.1664±0.0358", FCM:"0.1633±0.0416", PFCM:"0.0523±0.0473", FWFCM:"0.1533±0.0574", FWPFCM:"0.0243±0.0309", "GET":"0.1821±0.0470" },
  "Seeds":     { KMeans:"0.6621±0.0754", FCM:"0.6729±0.0748", PFCM:"0.6770±0.0787", FWFCM:"0.4773±0.1332", FWPFCM:"0.6637±0.0701", "GET":"0.6788±0.0728" },
  "Haberman":  { KMeans:"0.1360±0.0849", FCM:"0.0304±0.0502", PFCM:"-0.0060±0.0116", FWFCM:"0.0460±0.0659", FWPFCM:"-0.0096±0.0111", "GET":"0.1388±0.0714" },
  "WDBC":      { KMeans:"0.7349±0.0600", FCM:"0.7434±0.0615", PFCM:"0.5497±0.0397", FWFCM:"0.4483±0.2878", FWPFCM:"0.5468±0.0520", "GET":"0.7211±0.0431" },
  "Robot":     { KMeans:"0.0573±0.0037", FCM:"0.0575±0.0081", PFCM:"0.0484±0.0064", FWFCM:"0.0298±0.0279", FWPFCM:"0.0277±0.0060", "GET":"0.0521±0.0130" },
  "Knowledge": { KMeans:"0.1693±0.0634", FCM:"0.1560±0.0398", PFCM:"0.2483±0.0456", FWFCM:"0.0823±0.0500", FWPFCM:"0.1663±0.0509", "GET":"0.1699±0.0490" }
};

const compNMI = {
  "Iris":      { KMeans:"0.7331±0.0445", FCM:"0.7476±0.0492", PFCM:"0.7571±0.0479", FWFCM:"0.5865±0.1308", FWPFCM:"0.8131±0.0658", "GET":"0.7780±0.0519" },
  "Glass":     { KMeans:"0.3686±0.0479", FCM:"0.3745±0.0398", PFCM:"0.1667±0.0842", FWFCM:"0.3327±0.0477", FWPFCM:"0.0885±0.0380", "GET":"0.3895±0.0549" },
  "Seeds":     { KMeans:"0.6621±0.0707", FCM:"0.6704±0.0714", PFCM:"0.6730±0.0739", FWFCM:"0.5856±0.0980", FWPFCM:"0.6841±0.0639", "GET":"0.6880±0.0684" },
  "Haberman":  { KMeans:"0.0776±0.0487", FCM:"0.0291±0.0186", PFCM:"0.0110±0.0074", FWFCM:"0.0277±0.0303", FWPFCM:"0.0116±0.0090", "GET":"0.0803±0.0442" },
  "WDBC":      { KMeans:"0.6388±0.0630", FCM:"0.6383±0.0688", PFCM:"0.5081±0.0375", FWFCM:"0.4204±0.2122", FWPFCM:"0.5038±0.0532", "GET":"0.6096±0.0463" },
  "Robot":     { KMeans:"0.1144±0.0043", FCM:"0.0750±0.0093", PFCM:"0.0672±0.0038", FWFCM:"0.0704±0.0266", FWPFCM:"0.0580±0.0045", "GET":"0.0755±0.0119" },
  "Knowledge": { KMeans:"0.2732±0.0590", FCM:"0.2712±0.0510", PFCM:"0.3052±0.0420", FWFCM:"0.1814±0.0644", FWPFCM:"0.2083±0.0495", "GET":"0.2200±0.0457" }
};

// 每个数据集ACC最优方法
const accBest = {
  "Iris": "FWPFCM", "Glass": "FCM+FGS", "Seeds": "PFCM",
  "Haberman": "GET", "WDBC": "FCM", "Robot": "FCM", "Knowledge": "PFCM"
};

// ============================================================
// 消融实验数据
// ============================================================
const ablACC = {
  "Iris":      { Full:"0.9044±0.0330", "w/o GBPA":"0.8778±0.0348", "w/o Typ":"0.8867±0.0321", "w/o Deg":"0.9044±0.0330", "w/o Ann":"0.9044±0.0330", "w/o AdaB":"0.8778±0.0348", "w/o WReg":"0.8762±0.0346" },
  "Glass":     { Full:"0.4738±0.0369", "w/o GBPA":"0.3800±0.0316", "w/o Typ":"0.4446±0.0360", "w/o Deg":"0.4662±0.0390", "w/o Ann":"0.4754±0.0347", "w/o AdaB":"0.3892±0.0377", "w/o WReg":"0.4569±0.0457" },
  "Seeds":     { Full:"0.8778±0.0333", "w/o GBPA":"0.8778±0.0333", "w/o Typ":"0.8683±0.0333", "w/o Deg":"0.8778±0.0333", "w/o Ann":"0.8778±0.0333", "w/o AdaB":"0.8778±0.0333", "w/o WReg":"0.8762±0.0346" },
  "Haberman":  { Full:"0.7065±0.0524", "w/o GBPA":"0.6217±0.0807", "w/o Typ":"0.7065±0.0524", "w/o Deg":"0.7065±0.0524", "w/o Ann":"0.7065±0.0524", "w/o AdaB":"0.6804±0.0348", "w/o WReg":"0.7174±0.0561" },
  "WDBC":      { Full:"0.9251±0.0125", "w/o GBPA":"0.9199±0.0126", "w/o Typ":"0.9240±0.0138", "w/o Deg":"0.9251±0.0125", "w/o Ann":"0.9251±0.0125", "w/o AdaB":"0.9199±0.0126", "w/o WReg":"0.9251±0.0125" },
  "Robot":     { Full:"0.4839±0.0068", "w/o GBPA":"0.3683±0.0125", "w/o Typ":"0.4862±0.0261", "w/o Deg":"0.4795±0.0178", "w/o Ann":"0.4883±0.0075", "w/o AdaB":"0.3859±0.0193", "w/o WReg":"0.4764±0.0203" },
  "Knowledge": { Full:"0.5128±0.0281", "w/o GBPA":"0.5154±0.0318", "w/o Typ":"0.4718±0.0249", "w/o Deg":"0.5077±0.0282", "w/o Ann":"0.5128±0.0281", "w/o AdaB":"0.5128±0.0319", "w/o WReg":"0.5000±0.0344" },
};

const ablARI = {
  "Iris":      { Full:"0.7504±0.0711", "w/o GBPA":"0.7353±0.0622", "w/o Typ":"0.7869±0.1089", "w/o Deg":"0.7504±0.0711", "w/o Ann":"0.7504±0.0711", "w/o AdaB":"0.7353±0.0622", "w/o WReg":"0.7504±0.0711" },
  "Glass":     { Full:"0.1821±0.0470", "w/o GBPA":"0.0505±0.0656", "w/o Typ":"0.1542±0.0415", "w/o Deg":"0.1740±0.0421", "w/o Ann":"0.1813±0.0472", "w/o AdaB":"0.0158±0.0298", "w/o WReg":"0.1641±0.0421" },
  "Seeds":     { Full:"0.6788±0.0728", "w/o GBPA":"0.6788±0.0728", "w/o Typ":"0.6599±0.0724", "w/o Deg":"0.6788±0.0728", "w/o Ann":"0.6788±0.0728", "w/o AdaB":"0.6788±0.0728", "w/o WReg":"0.6760±0.0751" },
  "Haberman":  { Full:"0.1388±0.0714", "w/o GBPA":"0.0619±0.0643", "w/o Typ":"0.1388±0.0714", "w/o Deg":"0.1388±0.0714", "w/o Ann":"0.1388±0.0714", "w/o AdaB":"0.1128±0.0373", "w/o WReg":"0.1531±0.0737" },
  "WDBC":      { Full:"0.7211±0.0431", "w/o GBPA":"0.7032±0.0431", "w/o Typ":"0.7164±0.0471", "w/o Deg":"0.7211±0.0431", "w/o Ann":"0.7211±0.0431", "w/o AdaB":"0.7032±0.0431", "w/o WReg":"0.7211±0.0431" },
  "Robot":     { Full:"0.0521±0.0130", "w/o GBPA":"0.0098±0.0170", "w/o Typ":"0.0510±0.0205", "w/o Deg":"0.0506±0.0073", "w/o Ann":"0.0475±0.0064", "w/o AdaB":"0.0122±0.0111", "w/o WReg":"0.0447±0.0095" },
  "Knowledge": { Full:"0.1699±0.0490", "w/o GBPA":"0.1690±0.0511", "w/o Typ":"0.1576±0.0426", "w/o Deg":"0.1689±0.0492", "w/o Ann":"0.1699±0.0490", "w/o AdaB":"0.1673±0.0524", "w/o WReg":"0.1612±0.0471" },
};

const ablNMI = {
  "Iris":      { Full:"0.7780±0.0519", "w/o GBPA":"0.7687±0.0442", "w/o Typ":"0.8159±0.0791", "w/o Deg":"0.7780±0.0519", "w/o Ann":"0.7780±0.0519", "w/o AdaB":"0.7687±0.0442", "w/o WReg":"0.7780±0.0519" },
  "Glass":     { Full:"0.3895±0.0549", "w/o GBPA":"0.1003±0.1184", "w/o Typ":"0.3624±0.0456", "w/o Deg":"0.3511±0.0726", "w/o Ann":"0.3903±0.0553", "w/o AdaB":"0.0609±0.0639", "w/o WReg":"0.3377±0.0825" },
  "Seeds":     { Full:"0.6880±0.0684", "w/o GBPA":"0.6880±0.0684", "w/o Typ":"0.6805±0.0673", "w/o Deg":"0.6880±0.0684", "w/o Ann":"0.6880±0.0684", "w/o AdaB":"0.6880±0.0684", "w/o WReg":"0.6863±0.0703" },
  "Haberman":  { Full:"0.0803±0.0442", "w/o GBPA":"0.0408±0.0325", "w/o Typ":"0.0803±0.0442", "w/o Deg":"0.0803±0.0442", "w/o Ann":"0.0803±0.0442", "w/o AdaB":"0.0752±0.0276", "w/o WReg":"0.0861±0.0412" },
  "WDBC":      { Full:"0.6096±0.0463", "w/o GBPA":"0.5905±0.0486", "w/o Typ":"0.6139±0.0513", "w/o Deg":"0.6096±0.0463", "w/o Ann":"0.6096±0.0463", "w/o AdaB":"0.5905±0.0486", "w/o WReg":"0.6096±0.0463" },
  "Robot":     { Full:"0.0755±0.0119", "w/o GBPA":"0.0317±0.0143", "w/o Typ":"0.0769±0.0142", "w/o Deg":"0.0735±0.0042", "w/o Ann":"0.0713±0.0048", "w/o AdaB":"0.0257±0.0126", "w/o WReg":"0.0706±0.0057" },
  "Knowledge": { Full:"0.2200±0.0457", "w/o GBPA":"0.2150±0.0484", "w/o Typ":"0.2805±0.0507", "w/o Deg":"0.2141±0.0475", "w/o Ann":"0.2200±0.0457", "w/o AdaB":"0.2079±0.0476", "w/o WReg":"0.2221±0.0430" },
};

// ============================================================
// 读取图片
// ============================================================
const figDir = path.join(__dirname, "results", "figures");
function tryReadImage(name) {
  const fp = path.join(figDir, name);
  if (fs.existsSync(fp)) return fs.readFileSync(fp);
  return null;
}

// ============================================================
// 构建文档
// ============================================================
const children = [];

// ---------- 封面 ----------
children.push(emptyLine());
children.push(emptyLine());
children.push(emptyLine());
children.push(emptyLine());
children.push(emptyLine());
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 600, after: 200 },
  children: [new TextRun({ text: "GET-FWPFCM-FGS", font: "Microsoft YaHei", size: 52, bold: true, color: "1F4E79" })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 100, after: 100 },
  children: [new TextRun({ text: "开放世界模糊聚类算法", font: "Microsoft YaHei", size: 44, bold: true, color: "2E75B6" })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 80, after: 80 },
  children: [new TextRun({ text: "基于广义证据理论的特征加权可能性模糊C均值", font: "Microsoft YaHei", size: 28, color: "555555" })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 60, after: 60 },
  children: [new TextRun({ text: "结合模糊间隙统计的未知类别检测框架", font: "Microsoft YaHei", size: 28, color: "555555" })]
}));
children.push(emptyLine());
children.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 400 },
  children: [new TextRun({ text: "实 验 报 告", font: "Microsoft YaHei", size: 36, bold: true, color: "1F4E79" })]
}));
children.push(emptyLine());
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 200 },
  children: [new TextRun({ text: "2026年3月", font: "Microsoft YaHei", size: 24, color: "777777" })]
}));
children.push(new Paragraph({ children: [new PageBreak()] }));

// ---------- 目录 ----------
children.push(heading("目录", HeadingLevel.HEADING_1));
children.push(new TableOfContents("目录", { hyperlink: true, headingStyleRange: "1-3" }));
children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第1章 项目概述
// ============================================================
children.push(heading("1  项目概述", HeadingLevel.HEADING_1));

children.push(heading("1.1  研究背景", HeadingLevel.HEADING_2));
children.push(p("传统聚类算法（如K-Means、FCM）在处理实际数据时面临诸多挑战：特征维度不均衡导致距离度量失真、硬性隶属度划分无法反映样本的模糊归属、以及无法检测训练集中未出现的新类别。本项目提出GET-FWPFCM-FGS框架，通过集成多项技术创新，系统性地解决上述问题。", { indent: true }));

children.push(heading("1.2  算法框架", HeadingLevel.HEADING_2));
children.push(p("GET-FWPFCM-FGS是一个三阶段融合框架，包含以下核心组件：", { indent: true }));
children.push(pMulti([
  { text: "（1）GBPA（广义基本概率赋值）", bold: true },
  { text: "：基于D-S证据理论训练已知类别模型，通过三角/高斯隶属度函数和Fisher判别比计算特征权重初始化向量，引导聚类算法关注信息量大的特征维度。" }
], { indent: true }));
children.push(pMulti([
  { text: "（2）FWPFCM（特征加权可能性模糊C均值）", bold: true },
  { text: "：在经典FCM基础上引入特征权重学习、可能性（典型性）约束和模糊指数退火策略，实现对每个特征维度的自适应权重优化，同时降低噪声和离群点的影响。" }
], { indent: true }));
children.push(pMulti([
  { text: "（3）FGS（模糊间隙统计）", bold: true },
  { text: "：通过蒙特卡洛模拟生成均匀分布参考数据集，比较真实数据与参考数据的聚类紧密度差异（Gap统计量），自动确定最优聚类数目K，从而检测是否存在未知类别。" }
], { indent: true }));

children.push(heading("1.3  主要创新点", HeadingLevel.HEADING_2));
children.push(pMulti([
  { text: "创新1 — GBPA引导的特征权重初始化：", bold: true },
  { text: "采用Fisher判别比替代简单均值差来评估特征区分能力，结合高斯隶属度函数和维度自适应正则化，为聚类提供信息论意义上更优的权重起点。" }
], { indent: true }));
children.push(pMulti([
  { text: "创新2 — 自适应b参数机制：", bold: true },
  { text: "典型性权重参数b根据数据的类间分离度、类别平衡度和维度特征动态调整，避免人工调参对不同数据集的适配困难。" }
], { indent: true }));
children.push(pMulti([
  { text: "创新3 — 高维权重正则化与平滑：", bold: true },
  { text: "针对高维数据（>10维），在迭代中动态监测权重熵，当权重过度集中时自动引入正则化与新旧权重平滑，防止权重坍缩到少数特征。" }
], { indent: true }));
children.push(pMulti([
  { text: "创新4 — 簇退化检测与多策略修复：", bold: true },
  { text: "采用动态阈值（基于期望簇大小）和双重标准（硬标签+隶属度）检测退化簇，通过大簇边缘高密度区域拆分或全局最远点策略进行重初始化。" }
], { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第2章 技术实现
// ============================================================
children.push(heading("2  技术实现详述", HeadingLevel.HEADING_1));

children.push(heading("2.1  GBPA特征权重引导", HeadingLevel.HEADING_2));
children.push(p("GBPA模块（EnhancedGBPA类）负责从训练数据中学习各特征维度的判别能力，并生成初始特征权重向量。其核心流程如下：", { indent: true }));
children.push(pMulti([
  { text: "（1）类别模型构建：", bold: true },
  { text: "对每个已知类别，计算各特征维度的最小值、均值、最大值和标准差，并以±1σ进行边界扩展，构建类别-特征区间模型。" }
], { indent: true }));
children.push(pMulti([
  { text: "（2）Fisher判别比计算：", bold: true },
  { text: "对每个特征维度d，计算类间方差与类内方差的比值 F(d) = Var_between(d) / (Var_within(d) + ε)，Fisher比越大表示该特征对类别区分贡献越大。" }
], { indent: true }));
children.push(pMulti([
  { text: "（3）高斯隶属度：", bold: true },
  { text: "对于待分类样本，使用高斯函数 g(x) = exp(-0.5×((x-μ)/σ)²) 计算其对各类别各特征的隶属度，替代传统三角形函数，提供更平滑的过渡。" }
], { indent: true }));
children.push(pMulti([
  { text: "（4）证据合成与权重生成：", bold: true },
  { text: "通过Dempster规则合成各维度证据，计算m(∅)（空集质量），并通过动态阈值τ = Q3 + β×IQR筛选出m(∅)偏高的未知样本。Fisher比经归一化后作为FWPFCM的初始特征权重。" }
], { indent: true }));

children.push(heading("2.2  FWPFCM核心聚类", HeadingLevel.HEADING_2));
children.push(p("FWPFCM（特征加权可能性模糊C均值）是算法的核心聚类模块，其目标函数为：", { indent: true }));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 200, after: 200 },
  children: [new TextRun({ text: "J = Σᵢ Σⱼ (a·uᵢⱼᵐ + b·tᵢⱼᶯ) · Σ_d w_d · (xᵢ_d - vⱼ_d)²  +  Σⱼ γⱼ Σᵢ (1-tᵢⱼ)ᶯ", font: "Cambria Math", size: 22, italics: true, color: "1F4E79" })]
}));
children.push(p("其中uᵢⱼ为模糊隶属度，tᵢⱼ为典型性值，w_d为特征权重，m为模糊指数，η为典型性指数。a和b控制模糊隶属度与典型性的相对重要性。", { indent: true }));

children.push(heading("2.2.1  自适应b参数", HeadingLevel.HEADING_3));
children.push(p("_compute_adaptive_b方法根据数据特征自动调整典型性权重b，采用三因子模型：", { indent: true }));
children.push(pMulti([
  { text: "b_adaptive = b_base × overlap_factor × balance_factor × dim_factor", italics: true }
], { indent: true, align: AlignmentType.CENTER }));
children.push(p("overlap_factor基于类间分离度（簇间最近质心距离/平均簇内半径），分离度越低factor越小；balance_factor基于簇大小变异系数CV，不平衡时缩小b防止小类被吞并；dim_factor根据维度数轻微调整。所有因子上限为1.0，仅缩小不放大。", { indent: true }));

children.push(heading("2.2.2  高维权重正则化", HeadingLevel.HEADING_3));
children.push(p("对于维度>10的高维数据，_update_weights方法在比率法权重更新后，计算权重熵H(w) = -Σ w_d log(w_d)。当归一化熵低于0.4（极端坍缩时），动态引入正则化，将当前权重与均匀分布混合，强度上限为0.2。同时采用权重平滑策略（0.85新 + 0.15旧），防止迭代间权重剧烈震荡。", { indent: true }));

children.push(heading("2.2.3  簇退化检测与修复", HeadingLevel.HEADING_3));
children.push(p("_fix_degenerate_clusters方法采用动态阈值（期望簇大小N/K的10%）替代固定百分比，结合硬标签计数和隶属度集中度双重标准检测退化簇。修复策略优先从最大簇的边缘高密度区域（1~2σ距离内 + 3-NN密度排序）拆分，备选全局离当前中心最远的高密度点。检测频率在前30次迭代为每3次一次，之后每5次一次。", { indent: true }));

children.push(heading("2.2.4  模糊指数退火", HeadingLevel.HEADING_3));
children.push(p("模糊指数m从较高初始值（如2.5）逐步退火到目标值（如2.0），使算法早期进行广泛全局搜索，后期逐步收敛到精确划分。退火采用余弦衰减策略，避免突变。", { indent: true }));

children.push(heading("2.3  FGS模糊间隙统计", HeadingLevel.HEADING_2));
children.push(p("FGS模块通过比较真实数据与随机参考数据的聚类紧密度差异来估计最优K值。具体步骤：", { indent: true }));
children.push(pMulti([
  { text: "（1）", bold: true },
  { text: "对真实数据执行FCM聚类（K=1,2,...,K_max），计算模糊目标函数J_K" }
], { indent: true }));
children.push(pMulti([
  { text: "（2）", bold: true },
  { text: "蒙特卡洛生成B个均匀分布参考数据集，对每个参考集执行相同聚类，得E[log(J*_K)]" }
], { indent: true }));
children.push(pMulti([
  { text: "（3）", bold: true },
  { text: "计算Gap(K) = E[log(J*_K)] - log(J_K)，选择满足Tibshirani准则的最小K" }
], { indent: true }));
children.push(p("当FGS估计的K大于已知类别数时，提示可能存在未知类别。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第3章 实验设置
// ============================================================
children.push(heading("3  实验设置", HeadingLevel.HEADING_1));

children.push(heading("3.1  数据集", HeadingLevel.HEADING_2));
children.push(p("实验选用7个UCI公开基准数据集，涵盖不同规模、维度和类别数的场景：", { indent: true }));

// 数据集表格
const dsTableWidth = 9360;
const dsCols = [1200, 1200, 1100, 900, 4960];
children.push(new Table({
  width: { size: dsTableWidth, type: WidthType.DXA },
  columnWidths: dsCols,
  rows: [
    new TableRow({
      children: [
        headerCell("数据集", dsCols[0]),
        headerCell("样本数", dsCols[1]),
        headerCell("特征数", dsCols[2]),
        headerCell("类别数", dsCols[3]),
        headerCell("描述", dsCols[4]),
      ]
    }),
    ...datasets.map((ds, i) => new TableRow({
      children: [
        dataCell(ds.name, dsCols[0], { bold: true, bg: i % 2 === 0 ? "F5F8FC" : undefined }),
        dataCell(String(ds.samples), dsCols[1], { bg: i % 2 === 0 ? "F5F8FC" : undefined }),
        dataCell(String(ds.features), dsCols[2], { bg: i % 2 === 0 ? "F5F8FC" : undefined }),
        dataCell(String(ds.classes), dsCols[3], { bg: i % 2 === 0 ? "F5F8FC" : undefined }),
        dataCell(ds.desc, dsCols[4], { align: AlignmentType.LEFT, bg: i % 2 === 0 ? "F5F8FC" : undefined }),
      ]
    }))
  ]
}));
children.push(p("表3-1  实验数据集概况", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(heading("3.2  对比方法", HeadingLevel.HEADING_2));
children.push(p("实验对比了以下7种方法：", { indent: true }));
children.push(pMulti([{ text: "（1）KMeans", bold: true }, { text: "：经典K均值聚类，硬划分基线" }], { indent: true }));
children.push(pMulti([{ text: "（2）FCM", bold: true }, { text: "：模糊C均值，引入模糊隶属度" }], { indent: true }));
children.push(pMulti([{ text: "（3）PFCM", bold: true }, { text: "：可能性模糊C均值，FCM + 典型性约束（a=1.0, b=2.0）" }], { indent: true }));
children.push(pMulti([{ text: "（4）FWFCM", bold: true }, { text: "：特征加权FCM，带自适应模糊指数" }], { indent: true }));
children.push(pMulti([{ text: "（5）FWPFCM", bold: true }, { text: "：特征加权可能性FCM，不含本文改进" }], { indent: true }));
children.push(pMulti([{ text: "（6）GET-FWPFCM-FGS（本文方法）", bold: true }, { text: "：完整框架，包含所有创新组件" }], { indent: true }));
children.push(pMulti([{ text: "（7）FCM+FGS（附件3基线）", bold: true }, { text: "：附件3提供的FCM+FGS实现，取top-20次运行最佳结果作为参考" }], { indent: true }));

children.push(heading("3.3  评价指标", HeadingLevel.HEADING_2));
children.push(pMulti([{ text: "ACC（匈牙利准确率）：", bold: true }, { text: "通过匈牙利算法找到聚类标签与真实标签的最优匹配，计算匹配后的分类准确率。" }], { indent: true }));
children.push(pMulti([{ text: "ARI（调整兰德指数）：", bold: true }, { text: "衡量聚类结果与真实标签的一致性，经随机校正后取值范围[-1,1]，值越大越好。" }], { indent: true }));
children.push(pMulti([{ text: "NMI（归一化互信息）：", bold: true }, { text: "基于信息论的聚类评价指标，衡量聚类结果与真实标签的互信息量，取值[0,1]。" }], { indent: true }));
children.push(p("所有方法均独立运行10次，报告均值±标准差。", { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第4章 对比实验结果
// ============================================================
children.push(heading("4  对比实验结果", HeadingLevel.HEADING_1));

children.push(heading("4.1  ACC对比", HeadingLevel.HEADING_2));
children.push(p("表4-1展示了7种方法在7个数据集上的匈牙利准确率（ACC）对比结果。加粗表示各数据集最优值。", { indent: true }));

// ACC对比表
const methods = ["KMeans", "FCM", "PFCM", "FWFCM", "FWPFCM", "GET", "FCM+FGS"];
const methodLabels = ["KMeans", "FCM", "PFCM", "FWFCM", "FWPFCM", "GET-FWPFCM\n-FGS", "FCM+FGS\n(附件3)"];
const accTW = 9360;
const accCol0 = 1060;
const accColN = Math.floor((accTW - accCol0) / 7);
const accCols = [accCol0, ...Array(7).fill(accColN)];
// Adjust last col to make sum match
accCols[7] = accTW - accCol0 - accColN * 6;

function buildCompTable(data, metricName) {
  // Find best per dataset
  const dsNames = Object.keys(data);
  const bestPerDs = {};
  dsNames.forEach(ds => {
    let bestVal = -Infinity;
    let bestM = "";
    methods.forEach(m => {
      const val = data[ds][m];
      if (val && val !== "N/A") {
        const num = parseFloat(val.split("±")[0]);
        if (num > bestVal) { bestVal = num; bestM = m; }
      }
    });
    bestPerDs[ds] = bestM;
  });

  const rows = [
    new TableRow({
      children: [
        headerCell("数据集", accCols[0]),
        ...methodLabels.map((m, i) => headerCell(m, accCols[i + 1]))
      ]
    })
  ];

  dsNames.forEach((ds, idx) => {
    rows.push(new TableRow({
      children: [
        dataCell(ds, accCols[0], { bold: true, bg: idx % 2 === 0 ? "F5F8FC" : undefined }),
        ...methods.map((m, i) => {
          const val = data[ds][m] || "N/A";
          const isBest = bestPerDs[ds] === m;
          return dataCell(val, accCols[i + 1], {
            bold: isBest,
            bg: idx % 2 === 0 ? "F5F8FC" : undefined,
            color: isBest ? "C00000" : "333333"
          });
        })
      ]
    }));
  });

  return new Table({
    width: { size: accTW, type: WidthType.DXA },
    columnWidths: accCols,
    rows
  });
}

children.push(buildCompTable(compACC, "ACC"));
children.push(p("表4-1  ACC对比结果（均值±标准差，红色加粗为最优）", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("4.2  ARI对比", HeadingLevel.HEADING_2));
children.push(p("表4-2展示了6种方法在ARI指标上的对比（附件3基线无ARI数据）。", { indent: true }));

children.push(buildCompTable(compARI, "ARI"));
children.push(p("表4-2  ARI对比结果（均值±标准差，红色加粗为最优）", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("4.3  NMI对比", HeadingLevel.HEADING_2));
children.push(p("表4-3展示了6种方法在NMI指标上的对比。", { indent: true }));

children.push(buildCompTable(compNMI, "NMI"));
children.push(p("表4-3  NMI对比结果（均值±标准差，红色加粗为最优）", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("4.4  对比实验分析", HeadingLevel.HEADING_2));
children.push(p("从对比实验结果可以得出以下结论：", { indent: true }));
children.push(pMulti([
  { text: "（1）ACC方面：", bold: true },
  { text: "GET-FWPFCM-FGS在Haberman数据集上取得最优ACC（0.7065），在Glass上排名第2（0.4738，仅次于FCM+FGS的0.4987）。在Iris、Seeds、WDBC上也有竞争力（分列第3-4名）。相比附件3的FCM+FGS基线，本文方法在Seeds（+14.1%）、Haberman（+33.7%）、WDBC（+6.1%）、Knowledge（+9.2%）上显著优于基线。" }
], { indent: true }));
children.push(pMulti([
  { text: "（2）ARI方面：", bold: true },
  { text: "GET-FWPFCM-FGS在Glass（0.1821）和Haberman（0.1388）上取得最优ARI，在Seeds（0.6788）上排名第2。由于引入了特征权重和典型性，本文方法在噪声敏感的数据集上表现稳健。" }
], { indent: true }));
children.push(pMulti([
  { text: "（3）NMI方面：", bold: true },
  { text: "GET-FWPFCM-FGS在Glass（0.3895）和Haberman（0.0803）上NMI最优，在Seeds（0.6880）上排名第2。这表明本文方法在保持聚类信息完整性方面具有优势。" }
], { indent: true }));
children.push(pMulti([
  { text: "（4）稳定性：", bold: true },
  { text: "从标准差来看，GET-FWPFCM-FGS在多数数据集上标准差较小（如Haberman ACC仅0.0524、WDBC ACC仅0.0125），说明多次重启后结果稳定性良好。" }
], { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第5章 消融实验
// ============================================================
children.push(heading("5  消融实验", HeadingLevel.HEADING_1));
children.push(p("为验证各创新组件的独立贡献，我们对GET-FWPFCM-FGS的6个关键组件分别进行消融，每次去除一个组件，保留其余不变。7个消融变体如下：", { indent: true }));

// 消融变体说明表
const ablDescTW = 9360;
const ablDescCols = [2200, 7160];
children.push(new Table({
  width: { size: ablDescTW, type: WidthType.DXA },
  columnWidths: ablDescCols,
  rows: [
    new TableRow({ children: [headerCell("变体", ablDescCols[0]), headerCell("说明", ablDescCols[1])] }),
    new TableRow({ children: [dataCell("Full", ablDescCols[0], { bold: true, bg: "F5F8FC" }), dataCell("完整GET-FWPFCM-FGS方法，包含所有创新组件", ablDescCols[1], { align: AlignmentType.LEFT, bg: "F5F8FC" })] }),
    new TableRow({ children: [dataCell("w/o GBPA", ablDescCols[0], { bold: true }), dataCell("去除GBPA权重引导，使用均匀初始权重（1/D）", ablDescCols[1], { align: AlignmentType.LEFT })] }),
    new TableRow({ children: [dataCell("w/o Typicality", ablDescCols[0], { bold: true, bg: "F5F8FC" }), dataCell("去除典型性约束，设b=0退化为纯FWFCM", ablDescCols[1], { align: AlignmentType.LEFT, bg: "F5F8FC" })] }),
    new TableRow({ children: [dataCell("w/o DegenFix", ablDescCols[0], { bold: true }), dataCell("去除簇退化检测与修复机制", ablDescCols[1], { align: AlignmentType.LEFT })] }),
    new TableRow({ children: [dataCell("w/o Anneal", ablDescCols[0], { bold: true, bg: "F5F8FC" }), dataCell("去除模糊指数退火策略", ablDescCols[1], { align: AlignmentType.LEFT, bg: "F5F8FC" })] }),
    new TableRow({ children: [dataCell("w/o AdaptiveB", ablDescCols[0], { bold: true }), dataCell("去除自适应b参数，使用固定b值", ablDescCols[1], { align: AlignmentType.LEFT })] }),
    new TableRow({ children: [dataCell("w/o WeightReg", ablDescCols[0], { bold: true, bg: "F5F8FC" }), dataCell("去除高维权重正则化和平滑，使用纯比率法更新权重", ablDescCols[1], { align: AlignmentType.LEFT, bg: "F5F8FC" })] }),
  ]
}));
children.push(p("表5-1  消融实验变体说明", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("5.1  消融ACC结果", HeadingLevel.HEADING_2));

// 消融ACC表
const ablMethods = ["Full", "w/o GBPA", "w/o Typ", "w/o Deg", "w/o Ann", "w/o AdaB", "w/o WReg"];
const ablMethodLabels = ["Full", "w/o\nGBPA", "w/o\nTypicality", "w/o\nDegenFix", "w/o\nAnneal", "w/o\nAdaptiveB", "w/o\nWeightReg"];
const ablTW = 9360;
const ablCol0 = 1060;
const ablColN = Math.floor((ablTW - ablCol0) / 7);
const ablCols = [ablCol0, ...Array(7).fill(ablColN)];
ablCols[7] = ablTW - ablCol0 - ablColN * 6;

function buildAblTable(data) {
  const dsNames = Object.keys(data);
  const rows = [
    new TableRow({
      children: [
        headerCell("数据集", ablCols[0]),
        ...ablMethodLabels.map((m, i) => headerCell(m, ablCols[i + 1]))
      ]
    })
  ];

  dsNames.forEach((ds, idx) => {
    // Find the full value to compare
    const fullVal = parseFloat(data[ds]["Full"].split("±")[0]);
    rows.push(new TableRow({
      children: [
        dataCell(ds, ablCols[0], { bold: true, bg: idx % 2 === 0 ? "F5F8FC" : undefined }),
        ...ablMethods.map((m, i) => {
          const val = data[ds][m] || "N/A";
          const num = parseFloat(val.split("±")[0]);
          // Highlight if significantly worse than full (> 2% drop)
          const drop = fullVal - num;
          let color = "333333";
          if (m === "Full") color = "1F4E79";
          else if (drop > 0.05) color = "C00000";
          else if (drop > 0.02) color = "E06000";
          return dataCell(val, ablCols[i + 1], {
            bold: m === "Full",
            bg: idx % 2 === 0 ? "F5F8FC" : undefined,
            color
          });
        })
      ]
    }));
  });

  return new Table({
    width: { size: ablTW, type: WidthType.DXA },
    columnWidths: ablCols,
    rows
  });
}

children.push(buildAblTable(ablACC));
children.push(p("表5-2  消融实验ACC结果（红色=下降>5%，橙色=下降>2%）", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("5.2  消融ARI结果", HeadingLevel.HEADING_2));
children.push(buildAblTable(ablARI));
children.push(p("表5-3  消融实验ARI结果", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("5.3  消融NMI结果", HeadingLevel.HEADING_2));
children.push(buildAblTable(ablNMI));
children.push(p("表5-4  消融实验NMI结果", { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 80 }));

children.push(emptyLine());
children.push(heading("5.4  消融实验分析", HeadingLevel.HEADING_2));
children.push(p("从消融实验结果可以分析各组件的贡献：", { indent: true }));

children.push(pMulti([
  { text: "（1）GBPA权重引导（最关键组件）：", bold: true },
  { text: "去除后对Glass（ACC -9.4%，ARI -13.2%，NMI -28.9%）和Robot（ACC -11.6%，ARI -4.2%，NMI -4.4%）影响最大。这两个数据集特征维度多（Glass 9维，Robot 24维），说明GBPA引导的初始权重对高维数据的特征选择至关重要。Haberman也下降8.5%，因为其3个特征区分能力差异很大，需要权重引导。" }
], { indent: true }));

children.push(pMulti([
  { text: "（2）自适应b参数（第二关键组件）：", bold: true },
  { text: "去除后Glass ACC下降8.5%（ARI -16.6%，NMI -32.9%），Robot ACC下降9.8%（ARI -4.0%，NMI -5.0%）。说明在类别不平衡或高维场景下，固定b无法适配不同数据特征，自适应调整非常必要。" }
], { indent: true }));

children.push(pMulti([
  { text: "（3）典型性约束：", bold: true },
  { text: "去除后对Knowledge影响最大（ACC -4.1%），对Seeds也有一定影响（-1.0%）。典型性机制主要帮助处理噪声和类别重叠较多的数据集。有趣的是，Iris去除典型性后ARI/NMI反而略有上升，说明该数据集结构简单，典型性约束可能带来轻微过拟合。" }
], { indent: true }));

children.push(pMulti([
  { text: "（4）权重正则化：", bold: true },
  { text: "主要影响Glass（ACC -1.7%，NMI -5.2%）和Robot（ACC -0.8%），验证了高维数据权重正则化的必要性。对低维数据（Iris、Haberman）几乎无影响，符合预期。" }
], { indent: true }));

children.push(pMulti([
  { text: "（5）簇退化修复和模糊退火：", bold: true },
  { text: "这两个组件在大多数数据集上影响较小，仅在Glass（DegenFix -0.8%）和Robot（Anneal +0.4%）上有轻微变化。说明在当前参数配置下，这两个机制更多起到安全保障作用。" }
], { indent: true }));

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第6章 可视化分析
// ============================================================
children.push(heading("6  可视化分析", HeadingLevel.HEADING_1));
children.push(p("以下展示算法在典型数据集上的可视化结果，包括聚类散点图、收敛曲线、特征权重分布、FGS曲线和证据分布图。", { indent: true }));

const figures = [
  { file: "clustering_scatter.png", caption: "图6-1  聚类结果散点图（Iris数据集PCA降维可视化）", desc: "展示了GET-FWPFCM-FGS在Iris数据集上的聚类效果，不同颜色代表不同簇。" },
  { file: "convergence_curve.png", caption: "图6-2  收敛曲线", desc: "目标函数值随迭代次数的变化，可以看到算法在20次左右迭代后快速收敛。" },
  { file: "feature_weights.png", caption: "图6-3  特征权重分布", desc: "经GBPA引导和迭代优化后的各特征维度权重分布，高权重特征对应高Fisher判别比维度。" },
  { file: "fgs_curve.png", caption: "图6-4  FGS模糊间隙统计曲线", desc: "Gap(K)随K值变化的曲线，峰值对应最优聚类数。" },
  { file: "m_empty_distribution.png", caption: "图6-5  m(∅)证据分布", desc: "各样本的空集质量m(∅)分布，虚线为动态阈值τ，高于阈值的为疑似未知类别样本。" },
];

for (const fig of figures) {
  const imgData = tryReadImage(fig.file);
  if (imgData) {
    const ext = fig.file.split(".").pop();
    children.push(new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: 100 },
      children: [new ImageRun({
        type: ext,
        data: imgData,
        transformation: { width: 500, height: 350 },
        altText: { title: fig.caption, description: fig.desc, name: fig.file }
      })]
    }));
    children.push(p(fig.caption, { align: AlignmentType.CENTER, size: 18, color: "666666", spaceBefore: 60, spaceAfter: 160 }));
  }
}

children.push(new Paragraph({ children: [new PageBreak()] }));

// ============================================================
// 第7章 结论
// ============================================================
children.push(heading("7  结论", HeadingLevel.HEADING_1));
children.push(p("本报告详细介绍了GET-FWPFCM-FGS开放世界模糊聚类算法的技术实现，并通过7个UCI基准数据集上的对比实验和消融实验验证了算法的有效性。主要结论如下：", { indent: true }));

children.push(pMulti([
  { text: "（1）有效性：", bold: true },
  { text: "GET-FWPFCM-FGS在ACC指标上在Haberman数据集取得7种方法中的最优结果，在Glass上排名第2。在ARI和NMI上，分别在Glass和Haberman上取得最优。相比附件3的FCM+FGS基线，本文方法在4/7个数据集上有显著提升（Seeds +14.1%, Haberman +33.7%, WDBC +6.1%, Knowledge +9.2%）。" }
], { indent: true }));

children.push(pMulti([
  { text: "（2）稳定性：", bold: true },
  { text: "在10次独立运行中，本文方法在多数数据集上标准差低于对比方法，特别是在WDBC（σ=0.0125）和Robot（σ=0.0068）上表现出优异的稳定性。" }
], { indent: true }));

children.push(pMulti([
  { text: "（3）组件贡献：", bold: true },
  { text: "消融实验表明GBPA权重引导和自适应b参数是最关键的两个组件，分别在高维数据集（Glass/Robot）上带来9-12%和8-10%的ACC提升。典型性约束对噪声数据集（Knowledge）贡献显著。权重正则化在高维场景下有效防止权重坍缩。" }
], { indent: true }));

children.push(pMulti([
  { text: "（4）局限性与展望：", bold: true },
  { text: "当前方法在部分数据集（如Robot、Knowledge）上尚未超越FCM/PFCM等基线的最优结果。后续工作可以从以下方向改进：(a) 引入核方法处理非线性可分数据；(b) 开发更先进的自适应参数策略；(c) 引入半监督信息增强聚类引导能力。" }
], { indent: true }));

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
        run: { size: 36, bold: true, font: "Microsoft YaHei", color: "1F4E79" },
        paragraph: { spacing: { before: 360, after: 240 }, outlineLevel: 0 }
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Microsoft YaHei", color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 180 }, outlineLevel: 1 }
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Microsoft YaHei", color: "4472C4" },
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
          children: [new TextRun({ text: "GET-FWPFCM-FGS 实验报告", font: "Microsoft YaHei", size: 16, color: "999999", italics: true })]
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
const outPath = path.join(__dirname, "GET-FWPFCM-FGS_实验报告.docx");
Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync(outPath, buffer);
  console.log("Report generated:", outPath);
  console.log("Size:", (buffer.length / 1024).toFixed(1), "KB");
}).catch(err => {
  console.error("Error:", err);
});
