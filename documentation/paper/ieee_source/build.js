const fs = require('fs');
process.chdir(__dirname);
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, SectionType, TabStopType, ShadingType, VerticalAlign, LevelFormat,
  Math: OMath, MathRun, MathFraction, MathSum, MathSubScript, MathSuperScript, MathRoundBrackets, MathSquareBrackets,
} = require('docx');
const C = require('./content.js');
const REFS = require('./refs.js');

const FONT = 'Times New Roman';
const PAGE_W = 12240, PAGE_H = 15840, MARGIN_LR = 900, MARGIN_T = 1080, MARGIN_B = 1440, GAP = 288;
const COL_W = (PAGE_W - 2 * MARGIN_LR - GAP) / 2;   // 5076 twips, about 3.52 in

// ---- citations: numbered by position in the alphabetical reference list
const NUM = {}; REFS.forEach(([k], i) => { NUM[k] = i + 1; });
function citeText(keys) {
  const n = keys.map(k => { if (!NUM[k]) throw new Error('missing ref ' + k); return NUM[k]; }).sort((a, b) => a - b);
  const parts = []; let i = 0;
  while (i < n.length) {
    let j = i; while (j + 1 < n.length && n[j + 1] === n[j] + 1) j++;
    parts.push(j - i >= 2 ? `[${n[i]}]–[${n[j]}]` : n.slice(i, j + 1).map(x => `[${x}]`).join(', '));
    i = j + 1;
  }
  return parts.join(', ');
}
const USED = new Set();
// ---- inline markup -> runs
function runs(text, base = {}) {
  text = text.replace(/\[\[([^\]]+)\]\]/g, (_, ks) => { ks.split(',').forEach(k => USED.add(k.trim())); return citeText(ks.split(',').map(s => s.trim())); });
  const out = []; const re = /(\*[^*]+\*|\^\{[^}]+\}|_\{[^}]+\})/g; let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t[0] === '*') out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (t[0] === '^') out.push(new TextRun({ text: t.slice(2, -1), superScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -1), subScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const body = (text) => new Paragraph({ children: runs(text, { size: 20 }), alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 202 }, spacing: { after: 0, line: 228 } });

const ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII'];
let h1n = 0, h2n = 0;
function h1(text) {
  h2n = 0; const r = ROMAN[h1n++];
  return new Paragraph({ style: 'IEEEH1', children: [new TextRun({ text: `${r}. ${text}`, font: FONT, size: 20, smallCaps: true })] });
}
function h2(text) {
  const l = String.fromCharCode(65 + h2n++);
  return new Paragraph({ style: 'IEEEH2', children: [new TextRun({ text: `${l}. ${text}`, font: FONT, size: 20, italics: true })] });
}

// ---- equations
const mr = (t) => new MathRun(t);
const sub = (b, s) => new MathSubScript({ children: [mr(b)], subScript: [mr(s)] });
const EQ = { bce: ['figures/eq1.png', 192.302, 29.906], ntxent: ['figures/eq2.png', 140.654, 29.238] };
function equation(kind, n) {
  const [file, wpt, hpt] = EQ[kind];
  const img = new ImageRun({ type: 'png', data: fs.readFileSync(file),
    transformation: { width: Math.round(wpt * 96 / 72), height: Math.round(hpt * 96 / 72) },
    altText: { title: `Equation ${n}`, description: kind === 'bce' ? 'class-weighted cross-entropy loss' : 'NT-Xent loss', name: `eq${n}` } });
  return new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: Math.round(COL_W / 2) }, { type: TabStopType.RIGHT, position: COL_W }],
    spacing: { before: 60, after: 60 },
    children: [new TextRun({ text: '\t', font: FONT, size: 20 }), img, new TextRun({ text: `\t(${n})`, font: FONT, size: 20 })] });
}

// ---- tables
const thin = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
let tabN = 0;
function table(spec) {
  const R = ROMAN[tabN++];
  const total = spec.widths.reduce((a, b) => a + b, 0);
  const cap = [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
      children: [new TextRun({ text: `TABLE ${R}`, font: FONT, size: 16 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
      children: [new TextRun({ text: spec.caption, font: FONT, size: 16, smallCaps: true })] }),
  ];
  const mk = (cells, isHead, isLast) => new TableRow({ cantSplit: true, children: cells.map((c, i) => new TableCell({
    width: { size: spec.widths[i], type: WidthType.DXA },
    margins: { top: 15, bottom: 15, left: 50, right: 50 },
    borders: { top: isHead ? thin : none, bottom: (isHead || isLast) ? thin : none, left: none, right: none },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, keepNext: !isLast,
      children: runs(c, { size: 15, bold: isHead }) })] })) });
  const rows = [mk(spec.head, true, false), ...spec.rows.map((r, i) => mk(r, false, i === spec.rows.length - 1))];
  const out = [...cap, new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: spec.widths, rows,
    alignment: AlignmentType.CENTER })];
  if (spec.note) out.push(new Paragraph({ spacing: { before: 40, after: 120 }, alignment: AlignmentType.JUSTIFIED,
    children: runs(spec.note, { size: 15 }) }));
  else out.push(new Paragraph({ spacing: { after: 80 }, children: [] }));
  return out;
}

// ---- figures
let figN = 0;
function pngSize(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function figure(spec) {
  figN++;
  const [w, h] = pngSize(spec.file); const wpx = 326; const hpx = Math.round(wpx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(spec.file), transformation: { width: wpx, height: hpx },
        altText: { title: `Fig. ${figN}`, description: spec.caption, name: `fig${figN}` } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
      children: [new TextRun({ text: `Fig. ${figN}.  `, font: FONT, size: 16 }), ...runs(spec.caption, { size: 16 })] }),
  ];
}

// ---- assemble
const titleBlock = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: C.title, font: FONT, size: 44 })] }),
];
const authorTable = new Table({ width: { size: 7200, type: WidthType.DXA }, columnWidths: [3600, 3600], alignment: AlignmentType.CENTER,
  rows: [new TableRow({ children: C.authors.map(a => new TableCell({ width: { size: 3600, type: WidthType.DXA },
    borders: { top: none, bottom: none, left: none, right: none },
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: a.name, font: FONT, size: 22 })] }),
      ...a.aff.map((t, i) => new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: t, font: FONT, size: 20, italics: i === 0 })] }))] })) })] });

const col = [];
col.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
  children: [new TextRun({ text: 'Abstract—', bold: true, italics: true, font: FONT, size: 18 }), ...runs(C.abstract, { size: 18, bold: true })] }));
col.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
  children: [new TextRun({ text: 'Index Terms—', bold: true, italics: true, font: FONT, size: 18 }), new TextRun({ text: C.keywords, bold: true, font: FONT, size: 18 })] }));
let eqN = 0;
for (const s of C.sections) {
  col.push(h1(s.h1));
  for (const b of s.body) {
    if (typeof b === 'string') col.push(body(b));
    else if (b.h2) col.push(h2(b.h2));
    else if (b.bullets) b.bullets.forEach(t => col.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, alignment: AlignmentType.JUSTIFIED,
      spacing: { after: 0, line: 228 }, children: runs(t, { size: 20 }) })));
    else if (b.eq) col.push(equation(b.eq, ++eqN));
    else if (b.table) col.push(...table(C.tables[b.table]));
    else if (b.figure) col.push(...figure(C.figures[b.figure]));
  }
}
col.push(new Paragraph({ style: 'IEEEH1', children: [new TextRun({ text: 'References', font: FONT, size: 20, smallCaps: true })] }));
REFS.forEach(([k, parts], i) => {
  if (!USED.has(k)) throw new Error('reference not cited: ' + k);
  col.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 20 }, indent: { left: 400, hanging: 400 },
    tabStops: [{ type: TabStopType.LEFT, position: 400 }],
    children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 16 }),
      ...parts.map(([t, it]) => new TextRun({ text: t, italics: !!it, font: FONT, size: 16 }))] }));
});
for (const k of USED) if (!NUM[k]) throw new Error('cited but missing: ' + k);

const page = { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN_T, bottom: MARGIN_B, left: MARGIN_LR, right: MARGIN_LR } };
const doc = new Document({
  creator: 'Douae Essalhi', title: C.title,
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: 'IEEEH1', name: 'IEEE Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 20, smallCaps: true },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: 'IEEEH2', name: 'IEEE Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 20, italics: true },
        paragraph: { spacing: { before: 100, after: 40 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 360, hanging: 200 } } } }] }] },
  sections: [
    { properties: { page }, children: [...titleBlock, authorTable, new Paragraph({ spacing: { after: 120 }, children: [] })] },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: GAP, equalWidth: true } }, children: col },
  ],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[2] || 'paper.docx', b); console.log('written', USED.size, 'refs cited'); });
