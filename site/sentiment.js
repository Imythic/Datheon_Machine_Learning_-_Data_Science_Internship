// Runs the Task 4 Logistic Regression sentiment model in the browser.
// Same steps as the notebook: clean -> lemmatise -> TF-IDF (l2-normalised) -> logistic regression.
(function (root) {
  function createModel(m) {
    const index = new Map(m.vocab.map((w, i) => [w, i]));
    const stop = new Set(m.stopwords);
    const lemmas = m.lemmas;

    function clean(text) {
      return text
        .replace(/<[^>]+>/g, " ")
        .toLowerCase()
        .replace(/[^a-z\s]/g, " ")
        .split(/\s+/)
        .filter((t) => t.length > 1 && !stop.has(t))
        .map((t) => lemmas[t] || t);
    }

    function predict(text) {
      const counts = new Map();
      for (const t of clean(text)) {
        if (index.has(t)) counts.set(t, (counts.get(t) || 0) + 1);
      }
      let norm = 0;
      const weights = [];
      for (const [t, c] of counts) {
        const i = index.get(t);
        const w = c * m.idf[i];
        weights.push([t, i, w]);
        norm += w * w;
      }
      norm = Math.sqrt(norm) || 1;
      let z = m.intercept;
      const contributions = [];
      for (const [t, i, w] of weights) {
        const c = (w / norm) * m.coef[i];
        z += c;
        contributions.push({ word: t, effect: c });
      }
      const positive = 1 / (1 + Math.exp(-z));
      contributions.sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));
      return {
        label: positive >= 0.5 ? "positive" : "negative",
        positive,
        confidence: Math.max(positive, 1 - positive),
        known: weights.length,
        contributions,
      };
    }

    return { clean, predict };
  }

  if (typeof module !== "undefined") module.exports = { createModel };
  else root.createSentimentModel = createModel;
})(this);
