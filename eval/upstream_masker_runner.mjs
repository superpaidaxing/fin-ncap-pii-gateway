// 直接调用未修改的原版 upstream pii-mask v0.7.19 TypeScript 核心引擎 (repo/hooks/masker.ts & patterns.ts)
// 输入为 benchmark 文本 + Google Colab 真实跑出的 urchade/gliner_multi_pii-v1 实体预测
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { stripTypeScriptTypes } from 'node:module'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const repoHooks = path.resolve(__dirname, 'repo/hooks')

function loadTsModule(tsPath, injectedExports = {}) {
  let code = fs.readFileSync(tsPath, 'utf-8')
  code = code.replace(/import\s+type\s+\{[^}]*\}\s+from\s+['"][^'"]+['"]\s*;?/g, '')
  code = code.replace(/import\s+\{\s*PATTERNS\s*\}\s+from\s+['"]\.\/patterns['"]\s*;?/, 'const { PATTERNS } = __injected__;')
  const js = stripTypeScriptTypes(code, { mode: 'strip' })
  const exportedNames = []
  const cjs = js
    .replace(/\bexport\s+function\s+(\w+)/g, (_, n) => { exportedNames.push(n); return `function ${n}` })
    .replace(/\bexport\s+class\s+(\w+)/g, (_, n) => { exportedNames.push(n); return `class ${n}` })
    .replace(/\bexport\s+const\s+(\w+)/g, (_, n) => { exportedNames.push(n); return `const ${n}` })
    .replace(/\bexport\s+let\s+(\w+)/g, (_, n) => { exportedNames.push(n); return `let ${n}` })
    + '\n' + exportedNames.map(n => `exports.${n} = ${n};`).join('\n')
  const mod = { exports: {} }
  const fn = new Function('exports', 'module', '__injected__', cjs)
  fn(mod.exports, mod, injectedExports)
  return mod.exports
}

const patternsMod = loadTsModule(path.join(repoHooks, 'patterns.ts'))
const maskerMod = loadTsModule(path.join(repoHooks, 'masker.ts'), { PATTERNS: patternsMod.PATTERNS })

const [benchPath, glinerPath, outPath] = process.argv.slice(2)
const bench = JSON.parse(fs.readFileSync(benchPath, 'utf-8'))
const gliner = JSON.parse(fs.readFileSync(glinerPath, 'utf-8'))

function evalUpstreamCase(text, rawNerEntities) {
  const vault = new maskerMod.Vault()
  const nerRes = maskerMod.nerFinds(rawNerEntities)
  const rules = [...patternsMod.PATTERNS, ...maskerMod.findRules(nerRes, vault)]
  const masked = maskerMod.mask(text, rules, vault)
  const keptValues = new Set(nerRes.map(x => x.value))
  const droppedByShape = rawNerEntities.filter(e => !keptValues.has(e.text.trim()))
  return {
    masked,
    ner_raw_count: rawNerEntities.length,
    ner_kept_count: nerRes.length,
    ner_dropped_by_shape: droppedByShape,
    vault_entries: vault.found(),
  }
}

const caseOutputs = {}
for (const c of bench.cases) {
  const rawNer = gliner.cases[c.id]?.upstream_ner ?? []
  caseOutputs[c.id] = evalUpstreamCase(c.text, rawNer)
}

// 原版扫描 PDF 硬编码限制：前 2 页 (maxPages = 2 in hooks/media.ts)
const pdfOutputs = []
for (const p of bench.pdf_case.pages) {
  const ptext = p.lines.join('\n')
  const rawNer = gliner.pdf_pages.find(x => x.page === p.page)?.upstream_ner ?? []
  if (p.page <= 2) {
    pdfOutputs.push({ page: p.page, processed: true, ...evalUpstreamCase(ptext, rawNer) })
  } else {
    pdfOutputs.push({
      page: p.page,
      processed: false,
      skip_reason: 'upstream scanned PDF hard-capped at first 2 pages',
      masked: ptext,
      ner_raw_count: rawNer.length,
      ner_kept_count: 0,
      ner_dropped_by_shape: [],
      vault_entries: [],
    })
  }
}

fs.writeFileSync(
  outPath,
  JSON.stringify(
    {
      upstream_version: '0.7.19',
      model: gliner.model,
      revision: gliner.revision,
      cases: caseOutputs,
      pdf_pages: pdfOutputs,
    },
    null,
    2,
  ),
  'utf-8',
)
console.log('✅ Upstream pii-mask v0.7.19 真实执行完成:', outPath)
