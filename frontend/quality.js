"use strict";

const qualityClasses = ["D00", "D10", "D20", "D40"];

function averagePrecision(ranked, targets, bit) {
  if (!ranked.length) return 0;
  const hits = new Uint32Array(ranked.length);
  const envelope = new Float64Array(ranked.length);
  let found = 0;
  for (const [index, row] of ranked.entries()) {
    if (row[1] & bit) found++;
    hits[index] = found;
    envelope[index] = found / (index + 1);
  }
  for (let index = envelope.length - 2; index >= 0; index--) {
    envelope[index] = Math.max(envelope[index], envelope[index + 1]);
  }
  let area = 0;
  let index = 0;
  for (let recall = 0; recall <= 100; recall++) {
    while (index < hits.length && hits[index] * 100 < recall * targets) index++;
    if (index < hits.length) area += envelope[index];
  }
  return area / 101;
}

function summarizeQuality(frames) {
  if (!frames.length) return null;
  const classification = frames.map((frame) => qualityClasses.map((code) => ({
    expected: frame.targets[code] > 0,
    score: frame.ranked[code]?.[0]?.[0] ?? -Infinity,
  })));
  const ranked = [];
  let targets = 0;
  let classes = 0;
  let map50 = 0;
  let map95 = 0;
  for (const code of qualityClasses) {
    let count = 0;
    const boxes = [];
    for (const frame of frames) {
      count += frame.targets[code] || 0;
      for (const box of frame.ranked[code] || []) boxes.push(box);
    }
    targets += count;
    ranked.push(boxes);
    if (!count) continue;

    classes++;
    boxes.sort((a, b) => b[0] - a[0]);
    for (let index = 0; index < 10; index++) {
      const ap = averagePrecision(boxes, count, 1 << index);
      if (!index) map50 += ap;
      map95 += ap;
    }
  }
  return {
    ranked, targets, classification, frames: frames.length,
    map50: classes ? map50 / classes : null,
    map95: classes ? map95 / (classes * 10) : null,
  };
}

function qualityAtThreshold(summary, confidence) {
  if (!summary) return null;
  let tp = 0;
  let fp = 0;
  for (const boxes of summary.ranked) {
    for (const [score, matches] of boxes) {
      if (score >= confidence) {
        if (matches & 1) tp++;
        else fp++;
      }
    }
  }
  const fn = summary.targets - tp;
  const f1Denominator = 2 * tp + fp + fn;
  const correctFrames = summary.classification.filter((classes) =>
    classes.every(({ expected, score }) => (score >= confidence) === expected)
  ).length;
  return {
    tp, fp, fn,
    accuracy: correctFrames / summary.frames,
    precision: tp + fp ? tp / (tp + fp) : null,
    recall: summary.targets ? tp / summary.targets : null,
    f1: f1Denominator ? 2 * tp / f1Denominator : null,
  };
}
