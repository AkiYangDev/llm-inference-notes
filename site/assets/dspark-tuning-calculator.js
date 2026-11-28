const absolute = new Intl.NumberFormat("zh-CN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const signed = new Intl.NumberFormat("zh-CN", {minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero"});
const fields = ["base-b", "base-a", "base-t", "next-b", "next-a", "next-t"]
  .map(id => document.getElementById(id));
const result = document.getElementById("calc-result");

function compareRounds() {
  const values = fields.map(field => field.valueAsNumber);
  const valid = fields.every((field, i) => field.validity.valid && Number.isFinite(values[i]) && values[i] > 0);
  if (!valid) {
    result.textContent = "请填写六个正数。活跃请求数至少为 1。";
    return;
  }
  const [baseBatch, baseAdvance, baseMs, nextBatch, nextAdvance, nextMs] = values;
  const baseTokens = baseBatch * baseAdvance;
  const nextTokens = nextBatch * nextAdvance;
  const baseRate = 1000 * baseTokens / baseMs;
  const nextRate = 1000 * nextTokens / nextMs;
  const delta = 100 * (nextRate / baseRate - 1);
  const tieMs = baseMs * nextTokens / baseTokens;
  if (![baseRate, nextRate, delta, tieMs].every(Number.isFinite) || baseRate <= 0 || tieMs <= 0) {
    result.textContent = "数值超出了试算范围。";
    return;
  }
  result.textContent = `候选 ${absolute.format(nextRate)} tok/s，基线 ${absolute.format(baseRate)} tok/s（${signed.format(delta)}%）。轮时低于 ${absolute.format(tieMs)} ms 才能超过基线。`;
}
for (const field of fields) field.addEventListener("input", compareRounds);
compareRounds();


(() => {
  const batchesField = document.getElementById('graph-batches');
  const widthField = document.getElementById('graph-width');
  const oldField = document.getElementById('graph-old');
  const newField = document.getElementById('graph-new');
  const summary = document.getElementById('graph-summary');
  const padding = document.getElementById('graph-padding');
  const number = new Intl.NumberFormat('zh-CN');

  function readList(value, minimum) {
    const entries = value.trim().split(/[\s,，]+/);
    if (entries.some(entry => !/^\d+$/.test(entry))) return null;
    const values = entries.map(Number);
    return values.every(n => Number.isSafeInteger(n) && n >= minimum) ? values : null;
  }

  function selectTier(tiers, actual) {
    const eligible = tiers.filter(tier => tier >= actual);
    return eligible.length ? eligible.reduce((minimum, tier) => Math.min(minimum, tier)) : null;
  }

  function updateGraph() {
    const batches = readList(batchesField.value, 0);
    const oldTiers = readList(oldField.value, 1);
    const newTiers = readList(newField.value, 1);
    const width = widthField.valueAsNumber;
    padding.textContent = '';
    if (!batches || !oldTiers || !newTiers || !Number.isSafeInteger(width) || width < 1) {
      summary.textContent = '请填写非负整数批量、正整数档位和正整数验证宽度。';
      return;
    }
    const largest = batches.reduce((best, n) => Math.max(best, n), 0);
    if (largest === 0) {
      summary.textContent = '这一轮没有正在生成的请求。';
      return;
    }
    const oldTier = selectTier(oldTiers, largest);
    const newTier = selectTier(newTiers, largest);
    if (oldTier === null || newTier === null) {
      const missing = oldTier === null && newTier === null ? '两组档位' : oldTier === null ? '旧档位' : '新档位';
      summary.textContent = `最大批量 ${number.format(largest)}，${missing}没有能装下它的图。`;
      return;
    }
    const activeRequestCount = batches.reduce((sum, count) => sum + count, 0);
    const activeRows = activeRequestCount * width;
    const oldRows = oldTier * width;
    const newRows = newTier * width;
    const oldTotalRows = batches.length * oldRows;
    const newTotalRows = batches.length * newRows;
    if (![activeRows, oldTotalRows, newTotalRows].every(Number.isSafeInteger)) {
      summary.textContent = '计算结果超出了可精确表示的整数范围。';
      return;
    }
    const oldPadding = oldTotalRows - activeRows;
    const newPadding = newTotalRows - activeRows;
    const change = oldPadding - newPadding;
    const delta = change === 0 ? '填充行数相同' : change > 0 ? `少 ${number.format(change)} 行` : `多 ${number.format(-change)} 行`;
    summary.textContent = `最大批量 ${number.format(largest)}，请求档 ${number.format(oldTier)} → ${number.format(newTier)}。每 rank 图形状 ${number.format(oldRows)} → ${number.format(newRows)} 行。`;
    padding.textContent = `全组有效行 ${number.format(activeRows)}，填充行 ${number.format(oldPadding)} → ${number.format(newPadding)}，${delta}。`;
  }

  for (const field of [batchesField, widthField, oldField, newField]) {
    field.addEventListener('input', updateGraph);
  }
  updateGraph();
})();
