/**
 * Pure-JS exact XGBoost tree prediction and Lundberg TreeSHAP recursion.
 */

export function predictXGB(modelJson, xVec) {
  let sum = modelJson.base_score;
  for (const tree of modelJson.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      const f = tree.feat[node];
      const val = xVec[f];
      const goLeft = (val === null || val === undefined || Number.isNaN(val))
        ? tree.def_left[node] === 1
        : val < tree.cond[node];
      node = goLeft ? tree.left[node] : tree.right[node];
    }
    sum += tree.cond[node];
  }
  return sum;
}

function expectedLeafValue(tree, node) {
  if (tree.left[node] === -1) return tree.cond[node];
  const cNode = tree.cover[node] || 1;
  const l = tree.left[node];
  const r = tree.right[node];
  return (
    (tree.cover[l] / cNode) * expectedLeafValue(tree, l) +
    (tree.cover[r] / cNode) * expectedLeafValue(tree, r)
  );
}

function extendPath(path, pZ, pO, pI) {
  const l = path.length;
  const next = path.map((e) => ({ ...e }));
  next.push({ d: pI, z: pZ, o: pO, w: l === 0 ? 1 : 0 });
  for (let i = l - 1; i >= 0; i -= 1) {
    next[i + 1].w += (pO * next[i].w * (i + 1)) / (l + 1);
    next[i].w = (pZ * next[i].w * (l - i)) / (l + 1);
  }
  return next;
}

function unwindPath(path, idx) {
  const n = path.length - 1;
  const out = path.slice(0, n).map((e) => ({ ...e }));
  const pO = path[idx].o;
  const pZ = path[idx].z;
  let d = path[n].w;
  for (let i = n - 1; i >= 0; i -= 1) {
    const tmp = path[i].w;
    if (pO !== 0) {
      out[i].w = (d * (n + 1)) / (pO * (i + 1));
      d = tmp - (out[i].w * pZ * (n - i)) / (n + 1);
    } else {
      out[i].w = (tmp * (n + 1)) / (pZ * (n - i));
    }
  }
  for (let i = idx; i < n; i += 1) {
    out[i].d = path[i + 1].d;
    out[i].z = path[i + 1].z;
    out[i].o = path[i + 1].o;
  }
  return out;
}

function unwoundPathSum(path, idx) {
  let total = 0;
  const n = path.length - 1;
  const pO = path[idx].o;
  const pZ = path[idx].z;
  let d = path[n].w;
  for (let i = n - 1; i >= 0; i -= 1) {
    const tmp = path[i].w;
    if (pO !== 0) {
      const w = (d * (n + 1)) / (pO * (i + 1));
      total += w;
      d = tmp - (w * pZ * (n - i)) / (n + 1);
    } else {
      total += (tmp * (n + 1)) / (pZ * (n - i));
    }
  }
  return total;
}

function recurseTreeShap(tree, xVec, phi, node, m, pZ, pO, pI) {
  const mNext = extendPath(m, pZ, pO, pI);
  if (tree.left[node] === -1) {
    const leafVal = tree.cond[node];
    for (let i = 1; i < mNext.length; i += 1) {
      const w = unwoundPathSum(mNext, i);
      phi[mNext[i].d] += w * (mNext[i].o - mNext[i].z) * leafVal;
    }
    return;
  }

  const splitIdx = tree.feat[node];
  const val = xVec[splitIdx];
  const isMissing = val === null || val === undefined || Number.isNaN(val);
  const goLeft = isMissing ? tree.def_left[node] === 1 : val < tree.cond[node];
  const hot = goLeft ? tree.left[node] : tree.right[node];
  const cold = goLeft ? tree.right[node] : tree.left[node];

  const cNode = tree.cover[node] || 1;
  const cHot = tree.cover[hot];
  const cCold = tree.cover[cold];

  let iZ = 1;
  let iO = 1;
  let mBase = mNext;
  const existingIdx = mNext.findIndex((e, idx) => idx > 0 && e.d === splitIdx);
  if (existingIdx !== -1) {
    iZ = mNext[existingIdx].z;
    iO = mNext[existingIdx].o;
    mBase = unwindPath(mNext, existingIdx);
  }

  recurseTreeShap(tree, xVec, phi, hot, mBase, (iZ * cHot) / cNode, iO, splitIdx);
  recurseTreeShap(tree, xVec, phi, cold, mBase, (iZ * cCold) / cNode, 0, splitIdx);
}

export function treeShapXGB(modelJson, xVec) {
  const phi = new Array(xVec.length).fill(0);
  let expectedValue = modelJson.base_score;
  for (const tree of modelJson.trees) {
    expectedValue += expectedLeafValue(tree, 0);
    recurseTreeShap(tree, xVec, phi, 0, [], 1, 1, -1);
  }
  const prediction = phi.reduce((acc, v) => acc + v, expectedValue);
  return { expectedValue, prediction, shapValues: phi };
}
