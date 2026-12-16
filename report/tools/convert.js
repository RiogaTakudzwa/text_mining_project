// Convert the combined report markdown (a limited subset) to .docx.
// Usage: NODE_PATH=<dir>/node_modules node convert.js draft.md out.docx <repo root for images>
//        (needs the npm package docx; NODE_PATH points at wherever it is installed)
const fs = require("fs"), path = require("path");
const d = require("docx");
const [, , mdPath, outPath, root] = process.argv;
const md = fs.readFileSync(mdPath, "utf8").split("\n");

const FONT = "Calibri", MONO = "Consolas";
const PAGE_W = 11906, MARGIN = 1134, CONTENT_W = PAGE_W - 2 * MARGIN; // A4, 2 cm margins

// ---- inline: `code`, **bold**, *italic*
function inline(text, st = {}, size) {
  const runs = [];
  let i = 0, buf = "";
  const flush = () => { if (buf) runs.push(new d.TextRun({ text: buf, bold: st.b, italics: st.i, font: st.code ? MONO : FONT, size })); buf = ""; };
  while (i < text.length) {
    if (text[i] === "`") {
      const j = text.indexOf("`", i + 1);
      if (j > i) { flush(); runs.push(new d.TextRun({ text: text.slice(i + 1, j), bold: st.b, italics: st.i, font: MONO, size: size ? size - 2 : 20 })); i = j + 1; continue; }
    }
    if (text.startsWith("**", i)) {
      const j = text.indexOf("**", i + 2);
      if (j > i) { flush(); runs.push(...inline(text.slice(i + 2, j), { ...st, b: true }, size)); i = j + 2; continue; }
    }
    if (text[i] === "*" && text[i + 1] !== "*" && text[i + 1] !== " ") {
      let j = i + 1;
      while (j < text.length) { // closing single * not part of **
        if (text[j] === "`") { const k = text.indexOf("`", j + 1); j = k > j ? k + 1 : j + 1; continue; }
        if (text.startsWith("**", j)) { const k = text.indexOf("**", j + 2); j = k > j ? k + 2 : j + 2; continue; }
        if (text[j] === "*") break;
        j++;
      }
      if (j < text.length) { flush(); runs.push(...inline(text.slice(i + 1, j), { ...st, i: true }, size)); i = j + 1; continue; }
    }
    buf += text[i]; i++;
  }
  flush();
  return runs;
}

// ---- tables
const border = { style: d.BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function splitRow(l) { return l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim()); }
function table(lines) {
  const head = splitRow(lines[0]);
  const aligns = splitRow(lines[1]).map(c => c.endsWith(":") ? d.AlignmentType.RIGHT : d.AlignmentType.LEFT);
  const rows = lines.slice(2).map(splitRow);
  const n = head.length;
  const plain = s => s.replace(/[`*]/g, "");
  const len = Array.from({ length: n }, (_, c) => Math.max(plain(head[c]).length * 0.8, ...rows.map(r => plain(r[c] || "").length), 3));
  // minimum: the longest word fits on one line (about 100 DXA per character at 8.5 pt, plus cell margins)
  const word = Array.from({ length: n }, (_, c) => Math.max(...[head[c], ...rows.map(r => r[c] || "")].map(s => Math.max(...plain(s).split(/\s+/).map(w => w.length)))));
  let mins = word.map(w => w * 100 + 200);
  const msum = mins.reduce((a, b) => a + b, 0);
  if (msum > CONTENT_W) mins = mins.map(m => m * CONTENT_W / msum);
  const extra = CONTENT_W - mins.reduce((a, b) => a + b, 0);
  const weight = len.map((x, c) => Math.max(Math.min(x, 60) * 100 - mins[c], 0));
  const tot = weight.reduce((a, b) => a + b, 0) || 1;
  let widths = mins.map((m, c) => Math.floor(m + extra * weight[c] / tot));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const cell = (txt, c, hdr) => new d.TableCell({
    width: { size: widths[c], type: d.WidthType.DXA }, borders,
    shading: hdr ? { type: d.ShadingType.CLEAR, color: "auto", fill: "E8EEF4" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new d.Paragraph({ alignment: hdr ? d.AlignmentType.LEFT : aligns[c], spacing: { before: 0, after: 0 },
      children: inline(txt || "", hdr ? { b: true } : {}, 17) })],
  });
  return new d.Table({
    width: { size: CONTENT_W, type: d.WidthType.DXA }, columnWidths: widths,
    rows: [new d.TableRow({ tableHeader: true, children: head.map((h, c) => cell(h, c, true)) }),
           ...rows.map(r => new d.TableRow({ cantSplit: true, children: head.map((_, c) => cell(r[c], c, false)) }))],
  });
}

// ---- images
function pngSize(buf) { return [buf.readUInt32BE(16), buf.readUInt32BE(20)]; }
function image(alt, src) {
  const buf = fs.readFileSync(path.join(root, src));
  const [w, h] = pngSize(buf);
  const maxW = 640; // px at 96 dpi, about 15.9 cm
  const width = Math.min(maxW, w), height = Math.round(h * width / w);
  return [
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new d.ImageRun({ type: "png", data: buf, transformation: { width, height }, altText: { title: alt, description: alt, name: path.basename(src) } })] }),
    new d.Paragraph({ spacing: { after: 200 }, children: inline(alt, { i: true }, 18) }),
  ];
}

// ---- blocks
const children = [
  new d.Paragraph({ heading: d.HeadingLevel.TITLE, children: [new d.TextRun("Does Machine Translation Preserve Sentiment?")] }),
  new d.Paragraph({ spacing: { after: 360 }, children: [new d.TextRun({ text: "Report draft for review · 12 December 2026 · sections 3.3, 4.3, 5.1–5.2, 6.1 and Appendix B", color: "595959", font: FONT })] }),
];
let i = 0, listInstance = 0, inList = null;
const isBlockStart = l => /^(#{1,3} |\|)|^!\[/.test(l) || /^\s*(- |\d+\. )/.test(l);
while (i < md.length) {
  const l = md[i];
  if (!l.trim()) { i++; inList = null; continue; }
  let m;
  if ((m = l.match(/^(#{1,3}) (.*)/))) {
    const lvl = [d.HeadingLevel.HEADING_1, d.HeadingLevel.HEADING_2, d.HeadingLevel.HEADING_3][m[1].length - 1];
    const pageBreak = m[1].length === 1 && children.length > 2;
    children.push(new d.Paragraph({ heading: lvl, pageBreakBefore: pageBreak, children: inline(m[2]) }));
    i++; continue;
  }
  if (l.startsWith("|")) {
    const tl = []; while (i < md.length && md[i].startsWith("|")) tl.push(md[i++]);
    children.push(table(tl), new d.Paragraph({ spacing: { after: 120 }, children: [] }));
    continue;
  }
  if ((m = l.match(/^!\[(.*)\]\((.*)\)$/))) { children.push(...image(m[1], m[2])); i++; continue; }
  if ((m = l.match(/^\s*(- |(\d+)\. )(.*)/))) {
    const numbered = !!m[2];
    if (inList !== (numbered ? "num" : "bul")) { inList = numbered ? "num" : "bul"; listInstance++; }
    let text = m[3]; i++;
    while (i < md.length && md[i].trim() && !isBlockStart(md[i])) text += " " + md[i++].trim();
    children.push(new d.Paragraph({ numbering: { reference: numbered ? "num" : "bul", level: 0, instance: listInstance }, spacing: { after: 60 }, children: inline(text) }));
    continue;
  }
  let text = l.trim(); i++;
  while (i < md.length && md[i].trim() && !isBlockStart(md[i])) text += " " + md[i++].trim();
  const caption = /^\*(Table|Figure) /.test(text);
  children.push(new d.Paragraph({ keepNext: caption, spacing: { after: caption ? 80 : 160 }, children: inline(text, {}, caption ? 19 : undefined) }));
}

const hd = (size, color) => ({ run: { font: FONT, size, bold: true, color }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, keepLines: true } });
const doc = new d.Document({
  creator: "Takudzwa Rioga", title: "Does Machine Translation Preserve Sentiment? Report draft",
  styles: {
    default: {
      document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } },
      title: { run: { font: FONT, size: 40, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      heading1: hd(32, "1F3864"), heading2: hd(26, "2E5597"), heading3: hd(23, "2E5597"),
    },
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: d.LevelFormat.BULLET, text: "•", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: d.LevelFormat.DECIMAL, text: "%1.", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new d.Footer({ children: [new d.Paragraph({ alignment: d.AlignmentType.CENTER, children: [new d.TextRun({ children: [d.PageNumber.CURRENT], size: 18, color: "7F7F7F" })] })] }) },
    children,
  }],
});
d.Packer.toBuffer(doc).then(b => { fs.writeFileSync(outPath, b); console.log("wrote", outPath, b.length); });
