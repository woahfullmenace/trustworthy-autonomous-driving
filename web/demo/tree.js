(function (root) {
  'use strict';
  function classify(tree, values) {
    if (values.length !== 5 || values.some(v => v !== 0 && v !== 1)) throw new Error('Five binary concepts required');
    let node = 0; const steps = [];
    while (tree.left[node] !== -1) {
      const f = tree.feature[node], left = values[f] <= tree.threshold[node];
      steps.push(`${tree.concepts[f]}=${values[f]} ${left ? '≤' : '>'} ${tree.threshold[node]}`);
      node = left ? tree.left[node] : tree.right[node];
    }
    return {action: tree.leaf_actions[node], steps, leaf: node};
  }
  if (typeof module !== 'undefined') module.exports = {classify};
  else root.ConceptTree = {classify};
})(typeof window !== 'undefined' ? window : globalThis);
