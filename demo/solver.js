/* Exact pure-JS port of temporal_softbus/energy_core.py for zero-server browser execution.
 * Mirrors every solver formula, tie-break, and edge case 1:1.
 */
(function (global) {
  "use strict";

  function nll(prob, eps) {
    return -Math.log(Math.max(Number(prob) || 0, 0) + (eps === undefined ? 1e-4 : eps));
  }

  function normTriple(triple) {
    const pF = Math.max(Number(triple[0]) || 0, 0);
    const pT = Math.max(Number(triple[1]) || 0, 0);
    const pU = Math.max(Number(triple[2]) || 0, 0);
    const s = pF + pT + pU;
    if (s <= 1e-12) return [1 / 3, 1 / 3, 1 / 3];
    return [pF / s, pT / s, pU / s];
  }

  function unaryLogOddsCosts(triple, eps) {
    const e = eps === undefined ? 1e-4 : eps;
    const [pF, pT, pU] = normTriple(triple);
    const c0 = -Math.log(Math.max(pF + 0.5 * pU, e));
    const c1 = -Math.log(Math.max(pT + 0.5 * pU, e));
    const m = Math.min(c0, c1);
    return [c0 - m, c1 - m];
  }

  function normalizeLocProbs(probs, locations) {
    const out = {};
    let s = 0;
    for (const loc of locations) {
      const v = Math.max(Number(probs[loc]) || 0, 0);
      out[loc] = v;
      s += v;
    }
    const vn = Math.max(Number(probs.NONE) || 0, 0);
    out.NONE = vn;
    s += vn;
    if (s <= 1e-12) {
      const u = 1 / (locations.length + 1);
      for (const loc of locations) out[loc] = u;
      out.NONE = u;
      return out;
    }
    for (const k of Object.keys(out)) out[k] /= s;
    return out;
  }

  // -------------------------------------------------------------------------
  // Solver A: Temporal Epistemic Belief Tracking (Viterbi min-sum DP)
  // -------------------------------------------------------------------------
  function solveTemporalEpistemicBelief(scenes, locations, cfg) {
    const o = Object.assign(
      {
        lam_move: 0.2,
        lam_obs: 0.2,
        lam_phys: 1.5,
        lam_init: 1.5,
        obs_bias: 0.0,
        move_bias: 0.0,
        eps: 1e-4,
      },
      cfg || {}
    );
    const locs = Array.from(locations);
    const L = locs.length;
    if (L === 0) throw new Error("locations must be non-empty");
    if (!scenes || scenes.length === 0) {
      const energies = {};
      for (const loc of locs) energies[loc] = 0;
      return { predIdx: 0, energies, trajectory: [] };
    }

    const T = scenes.length;
    const normPhys = scenes.map((sc) => normalizeLocProbs(sc.phys_probs, locs));
    const normObs = scenes.map((sc) => normalizeLocProbs(sc.obs_probs, locs));
    const INF = 1e18;

    const dp = Array.from({ length: T }, () =>
      Array.from({ length: L }, () => new Array(L).fill(INF))
    );
    const back = Array.from({ length: T }, () =>
      Array.from({ length: L }, () => new Array(L).fill(null))
    );

    let tInit = 0;
    for (let t = 0; t < T; t++) {
      if (normPhys[t].NONE < 0.9) {
        tInit = t;
        break;
      }
    }

    const priorDp = Array.from({ length: L }, (_, xi) =>
      Array.from({ length: L }, (_, bi) => (xi === bi ? 0 : o.lam_phys))
    );

    for (let t = 0; t < T; t++) {
      const prevDp = t === 0 ? priorDp : dp[t - 1];
      const pt = normPhys[t];
      const ot = normObs[t];
      const cM0 = nll(pt.NONE, o.eps);
      const cO0 = nll(ot.NONE, o.eps);
      const cM1 = locs.map((loc) => nll(pt[loc], o.eps) + o.lam_move - o.move_bias);
      const cO1 = locs.map((loc) => nll(ot[loc], o.eps) + o.lam_obs - o.obs_bias);

      const bestAnyXForB = new Array(L);
      const bestAnyBForX = new Array(L);
      let bestAnyVal = INF;
      let bestAnyPair = [0, 0];

      for (let bi = 0; bi < L; bi++) {
        let bv = INF;
        let bx = 0;
        for (let xp = 0; xp < L; xp++) {
          const v = prevDp[xp][bi];
          if (v < bv) {
            bv = v;
            bx = xp;
          }
        }
        bestAnyXForB[bi] = [bv, bx];
      }

      for (let xi = 0; xi < L; xi++) {
        let bv = INF;
        let bb = 0;
        for (let bp = 0; bp < L; bp++) {
          const v = prevDp[xi][bp];
          if (v < bv) {
            bv = v;
            bb = bp;
          }
          if (v < bestAnyVal) {
            bestAnyVal = v;
            bestAnyPair = [xi, bp];
          }
        }
        bestAnyBForX[xi] = [bv, bb];
      }

      for (let xi = 0; xi < L; xi++) {
        for (let bi = 0; bi < L; bi++) {
          const alignPen = xi !== bi ? o.lam_phys : 0;
          const initPen = t === tInit && xi !== bi ? o.lam_init : 0;

          let bestE = prevDp[xi][bi] + cM0 + cO0 + initPen;
          let bestInfo = [xi, bi, 0, 0];

          const [pvx, px] = bestAnyXForB[bi];
          const e10 = pvx + cM1[xi] + cO0 + initPen;
          if (e10 < bestE) {
            bestE = e10;
            bestInfo = [px, bi, 1, 0];
          }

          const [pvb, pb] = bestAnyBForX[xi];
          const e01 = pvb + cM0 + cO1[bi] + alignPen + initPen;
          if (e01 < bestE) {
            bestE = e01;
            bestInfo = [xi, pb, 0, 1];
          }

          const e11 = bestAnyVal + cM1[xi] + cO1[bi] + alignPen + initPen;
          if (e11 < bestE) {
            bestE = e11;
            bestInfo = [bestAnyPair[0], bestAnyPair[1], 1, 1];
          }

          dp[t][xi][bi] = bestE;
          back[t][xi][bi] = bestInfo;
        }
      }
    }

    const energies = {};
    const bestXForB = new Array(L).fill(0);
    let predIdx = 0;
    let minEnergy = INF;
    for (let bi = 0; bi < L; bi++) {
      let bv = INF;
      let bxi = 0;
      for (let xi = 0; xi < L; xi++) {
        if (dp[T - 1][xi][bi] < bv) {
          bv = dp[T - 1][xi][bi];
          bxi = xi;
        }
      }
      energies[locs[bi]] = bv;
      bestXForB[bi] = bxi;
      if (bv < minEnergy) {
        minEnergy = bv;
        predIdx = bi;
      }
    }

    const traj = [];
    let curX = bestXForB[predIdx];
    let curB = predIdx;
    for (let t = T - 1; t >= 0; t--) {
      const info = back[t][curX][curB];
      const [prevX, prevB, mEv, oEv] = info || [curX, curB, 1, 1];
      traj.push({
        scene_idx: scenes[t].scene_idx,
        phys_loc: locs[curX],
        belief_loc: locs[curB],
        move_event: mEv,
        obs_event: oEv,
        cum_energy: dp[t][curX][curB],
      });
      curX = prevX;
      curB = prevB;
    }
    traj.reverse();
    return { predIdx, energies, trajectory: traj };
  }

  function hardStateEpistemicBelief(scenes, locations) {
    const locs = Array.from(locations);
    if (!scenes || scenes.length === 0) return { predIdx: 0, conflict: true };
    let curX = null;
    let curB = null;
    let conflict = false;

    for (const sc of scenes) {
      const pt = normalizeLocProbs(sc.phys_probs, locs);
      const ot = normalizeLocProbs(sc.obs_probs, locs);
      let pArg = locs[0];
      let pBest = -1;
      for (const k of locs.concat(["NONE"])) {
        if (pt[k] > pBest) {
          pBest = pt[k];
          pArg = k;
        }
      }
      let oArg = locs[0];
      let oBest = -1;
      for (const k of locs.concat(["NONE"])) {
        if (ot[k] > oBest) {
          oBest = ot[k];
          oArg = k;
        }
      }
      if (pArg !== "NONE") {
        curX = pArg;
        if (curB === null) curB = pArg;
      }
      if (oArg !== "NONE") {
        if (curX !== null && oArg !== curX) conflict = true;
        curB = oArg;
      }
    }

    if (curB === null) {
      const o0 = normalizeLocProbs(scenes[0].obs_probs, locs);
      let bestLoc = locs[0];
      let bestV = -1;
      for (const loc of locs) {
        if (o0[loc] > bestV) {
          bestV = o0[loc];
          bestLoc = loc;
        }
      }
      curB = bestLoc;
      conflict = true;
    }
    return { predIdx: locs.indexOf(curB), conflict };
  }

  // -------------------------------------------------------------------------
  // Solver B: Unreliable-Narrator Whodunit
  // -------------------------------------------------------------------------
  function precomputeSuspectTable(suspect, claims, lamLie, selfDiscountWeight, eps) {
    const sClaims = claims.filter((c) => c.suspect === suspect);
    const out = {};
    for (let M = 0; M <= 1; M++) {
      for (let V = 0; V <= 1; V++) {
        for (let O = 0; O <= 1; O++) {
          for (let r = 0; r <= 1; r++) {
            let e = r === 0 ? lamLie : 0;
            for (const cl of sClaims) {
              const wSelf = Math.min(Math.max(Number(cl.speaker_is_self) || 0, 0), 1);
              const wObj = 1 - wSelf;
              const wEff = wObj + wSelf * (r === 1 ? 1 : 1 - selfDiscountWeight);
              if (wEff <= 0) continue;
              const cm = unaryLogOddsCosts(cl.p_means, eps)[M];
              const cv = unaryLogOddsCosts(cl.p_motive, eps)[V];
              const co = unaryLogOddsCosts(cl.p_opp, eps)[O];
              e += wEff * (cm + cv + co);
            }
            out[`${M}${V}${O}${r}`] = e;
          }
        }
      }
    }
    return out;
  }

  function solveUnreliableNarratorWhodunit(suspects, claims, cfg) {
    const o = Object.assign(
      {
        lam_lie_guilty: 0.6,
        lam_lie_innocent: 1.8,
        lam_uniq: 1e6,
        self_discount_weight: 1.0,
        eps: 1e-4,
      },
      cfg || {}
    );
    const susList = Array.from(suspects);
    const bestG = {};
    const bestI = {};
    for (const s of susList) {
      const gt = precomputeSuspectTable(s, claims, o.lam_lie_guilty, o.self_discount_weight, o.eps);
      const it = precomputeSuspectTable(s, claims, o.lam_lie_innocent, o.self_discount_weight, o.eps);
      bestG[s] = gt["1110"] < gt["1111"] ? [gt["1110"], [1, 1, 1, 0]] : [gt["1111"], [1, 1, 1, 1]];
      let bi = [1e18, [0, 0, 0, 1]];
      for (let M = 0; M <= 1; M++) {
        for (let V = 0; V <= 1; V++) {
          for (let O = 0; O <= 1; O++) {
            for (let r = 0; r <= 1; r++) {
              const pen = M === 1 && V === 1 && O === 1 ? o.lam_uniq : 0;
              const val = it[`${M}${V}${O}${r}`] + pen;
              if (val < bi[0]) bi = [val, [M, V, O, r]];
            }
          }
        }
      }
      bestI[s] = bi;
    }

    const totalInn = susList.reduce((acc, s) => acc + bestI[s][0], 0);
    const energies = {};
    let predIdx = 0;
    let minE = 1e18;
    const rAsGuilty = {};
    for (let i = 0; i < susList.length; i++) {
      const h = susList[i];
      const eh = totalInn - bestI[h][0] + bestG[h][0];
      energies[h] = eh;
      rAsGuilty[h] = bestG[h][1][3];
      if (eh < minE) {
        minE = eh;
        predIdx = i;
      }
    }
    return { predIdx, energies, rAsGuilty, winner: susList[predIdx] };
  }

  function hardSatWhodunit(suspects, claims) {
    const susList = Array.from(suspects);
    const sat = [];
    const tScores = [];
    const fCounts = [];
    for (let i = 0; i < susList.length; i++) {
      let fc = 0;
      let tc = 0;
      for (const cl of claims) {
        if (cl.suspect !== susList[i]) continue;
        for (const tr of [cl.p_means, cl.p_motive, cl.p_opp]) {
          const [pF, pT, pU] = normTriple(tr);
          if (pF >= pT && pF >= pU) fc++;
          else if (pT >= pF && pT >= pU) tc++;
        }
      }
      tScores.push(tc);
      fCounts.push(fc);
      if (fc === 0) sat.push(i);
    }
    if (sat.length === 1) return { predIdx: sat[0], status: "sat_unique", fCounts };
    if (sat.length > 1) {
      let best = sat[0];
      for (const idx of sat) {
        if (tScores[idx] > tScores[best] || (tScores[idx] === tScores[best] && idx < best)) best = idx;
      }
      return { predIdx: best, status: "sat_tie", fCounts };
    }
    let best = 0;
    for (let i = 1; i < susList.length; i++) {
      if (
        fCounts[i] < fCounts[best] ||
        (fCounts[i] === fCounts[best] && tScores[i] > tScores[best])
      ) {
        best = i;
      }
    }
    return { predIdx: best, status: "unsat", fCounts };
  }

  // -------------------------------------------------------------------------
  // Solver C: Per-Scene Lie + Recency + Conspiracy Pair (Novels)
  // -------------------------------------------------------------------------
  function perClaimSuspectEnergy(sClaims, M, V, O, lamLie, selfDisc, recencyGamma, maxCh, normSqrt, eps) {
    const normFactor = normSqrt ? 1 / Math.sqrt(Math.max(sClaims.length, 1)) : 1;
    let total = 0;
    let nLies = 0;
    let nSelf = 0;
    for (const cl of sClaims) {
      const ch = Math.floor(Number(cl.scene_idx) / 100);
      const dt = Math.max(0, maxCh - ch);
      const wRec = Math.pow(recencyGamma, dt);
      const wSelf = Math.min(Math.max(Number(cl.speaker_is_self) || 0, 0), 1);
      const wObj = 1 - wSelf;
      const raw =
        unaryLogOddsCosts(cl.p_means, eps)[M] +
        unaryLogOddsCosts(cl.p_motive, eps)[V] +
        unaryLogOddsCosts(cl.p_opp, eps)[O];
      const eTruth = (wObj + wSelf) * raw;
      const eLie = (wObj + (1 - selfDisc) * wSelf) * raw + lamLie * wSelf;
      if (wSelf >= 0.5) {
        nSelf++;
        if (eLie < eTruth - 1e-12) {
          nLies++;
          total += wRec * eLie;
        } else {
          total += wRec * eTruth;
        }
      } else {
        total += wRec * Math.min(eTruth, eLie);
      }
    }
    return { energy: total * normFactor, nLies, nSelf };
  }

  function collusionEdgeStrength(h1, h2, edges) {
    if (!edges || edges.length === 0) return 0;
    const pk = h1 < h2 ? `${h1}||${h2}` : `${h2}||${h1}`;
    const relSet = new Set();
    let bestConf = 0;
    for (const e of edges) {
      const k = e.src < e.dst ? `${e.src}||${e.dst}` : `${e.dst}||${e.src}`;
      if (k !== pk) continue;
      relSet.add(e.relation);
      if (
        e.relation === "secret_or_suspicious" ||
        e.relation === "alibi_or_witness" ||
        e.relation === "financial_or_inheritance_motive"
      ) {
        bestConf = Math.max(bestConf, Number(e.confidence) || 0);
      }
    }
    if (
      relSet.has("conflict_or_hostile") &&
      (relSet.has("alibi_or_witness") || relSet.has("secret_or_suspicious"))
    ) {
      return Math.max(bestConf, 0.9);
    }
    return bestConf;
  }

  function solveConspiracyWhodunit(suspects, claims, edges, cfg) {
    const o = Object.assign(
      {
        lam_lie_per_claim: 0.6,
        lam_lie_innocent_mult: 2.5,
        self_discount_weight: 0.5,
        recency_gamma: 0.95,
        normalize_by_sqrt_n: true,
        lam_pair_penalty: 0.8,
        collusion_edge_bonus: 0.6,
        eps: 1e-4,
      },
      cfg || {}
    );
    const susList = Array.from(suspects);
    const byS = {};
    for (const s of susList) byS[s] = [];
    let maxCh = 0;
    for (const cl of claims) {
      if (byS[cl.suspect]) byS[cl.suspect].push(cl);
      maxCh = Math.max(maxCh, Math.floor(Number(cl.scene_idx) / 100));
    }

    const gTable = {};
    const iTable = {};
    for (const s of susList) {
      gTable[s] = {};
      iTable[s] = {};
      for (let M = 0; M <= 1; M++) {
        for (let V = 0; V <= 1; V++) {
          for (let O = 0; O <= 1; O++) {
            const key = `${M}${V}${O}`;
            gTable[s][key] = perClaimSuspectEnergy(
              byS[s], M, V, O,
              o.lam_lie_per_claim, o.self_discount_weight,
              o.recency_gamma, maxCh, o.normalize_by_sqrt_n, o.eps
            );
            iTable[s][key] = perClaimSuspectEnergy(
              byS[s], M, V, O,
              o.lam_lie_per_claim * o.lam_lie_innocent_mult, o.self_discount_weight,
              o.recency_gamma, maxCh, o.normalize_by_sqrt_n, o.eps
            );
          }
        }
      }
    }

    const bestInn = {};
    let totalInn = 0;
    for (const s of susList) {
      let best = 1e18;
      for (let M = 0; M <= 1; M++) {
        for (let V = 0; V <= 1; V++) {
          for (let O = 0; O <= 1; O++) {
            if (M + V + O <= 2) {
              const v = iTable[s][`${M}${V}${O}`].energy;
              if (v < best) best = v;
            }
          }
        }
      }
      bestInn[s] = best;
      totalInn += best;
    }

    const singleEnergies = {};
    const lieRates = {};
    for (const h of susList) {
      const g = gTable[h]["111"];
      singleEnergies[h] = totalInn - bestInn[h] + g.energy;
      lieRates[h] = g.nLies / Math.max(g.nSelf, 1);
    }

    const singleRanking = susList
      .slice()
      .sort((a, b) => singleEnergies[a] - singleEnergies[b])
      .map((s) => ({ suspect: s, energy: singleEnergies[s], lie_rate: lieRates[s] }));

    const allMvo = [];
    for (let M = 0; M <= 1; M++)
      for (let V = 0; V <= 1; V++)
        for (let O = 0; O <= 1; O++) allMvo.push([M, V, O]);

    const pairRanking = [];
    for (let i = 0; i < susList.length; i++) {
      for (let j = i + 1; j < susList.length; j++) {
        const h1 = susList[i];
        const h2 = susList[j];
        let bestPairE = 1e18;
        for (const s1 of allMvo) {
          for (const s2 of allMvo) {
            if ((s1[0] | s2[0]) === 1 && (s1[1] | s2[1]) === 1 && (s1[2] | s2[2]) === 1) {
              const ep =
                gTable[h1][`${s1[0]}${s1[1]}${s1[2]}`].energy +
                gTable[h2][`${s2[0]}${s2[1]}${s2[2]}`].energy;
              if (ep < bestPairE) bestPairE = ep;
            }
          }
        }
        const coll = collusionEdgeStrength(h1, h2, edges);
        const eTot = totalInn - bestInn[h1] - bestInn[h2] + bestPairE + o.lam_pair_penalty - o.collusion_edge_bonus * coll;
        pairRanking.push({ pair: [h1, h2], energy: eTot, collusion: coll });
      }
    }
    pairRanking.sort((a, b) => a.energy - b.energy);

    const bestHypothesis =
      pairRanking.length === 0 || singleRanking[0].energy <= pairRanking[0].energy
        ? { k: 1, culprits: [singleRanking[0].suspect], energy: singleRanking[0].energy }
        : { k: 2, culprits: pairRanking[0].pair, energy: pairRanking[0].energy };

    return {
      best_hypothesis: bestHypothesis,
      single_ranking: singleRanking,
      pair_ranking: pairRanking.slice(0, 6),
      lie_rates_as_guilty: lieRates,
    };
  }

  // -------------------------------------------------------------------------
  // Solver D: Team Allocation Soft-Energy
  // -------------------------------------------------------------------------
  function solveTeamAllocationSoftEnergy(pot, cfg) {
    const o = Object.assign(
      { lam_syn: 1.0, lam_skill: 1.0, pair_conflict_boost: 1.0, eps: 1e-4 },
      cfg || {}
    );
    const energies = {};
    let predIdx = 0;
    let minE = 1e18;
    for (let ci = 0; ci < pot.choices.length; ci++) {
      const assign = pot.choices[ci];
      let e = 0;
      const people = Object.keys(assign).sort();
      for (const p of people) {
        const key = `${p}||${assign[p]}`;
        if (pot.skill_probs[key]) {
          e += o.lam_skill * unaryLogOddsCosts(pot.skill_probs[key], o.eps)[1];
        }
      }
      for (let i = 0; i < people.length; i++) {
        for (let j = i + 1; j < people.length; j++) {
          const pk = `${people[i]}||${people[j]}`;
          if (!pot.pair_probs[pk]) continue;
          const [cClash, cSyn] = unaryLogOddsCosts(pot.pair_probs[pk], o.eps);
          if (assign[people[i]] === assign[people[j]]) e += o.lam_syn * cSyn;
          else e += o.lam_syn * o.pair_conflict_boost * cClash;
        }
      }
      energies[ci] = e;
      if (e < minE) {
        minE = e;
        predIdx = ci;
      }
    }
    return { predIdx, energies };
  }

  function hardSatTeamAllocation(pot) {
    const sat = [];
    const viols = [];
    const poss = [];
    for (let ci = 0; ci < pot.choices.length; ci++) {
      const assign = pot.choices[ci];
      let v = 0;
      let po = 0;
      const people = Object.keys(assign).sort();
      for (const p of people) {
        const key = `${p}||${assign[p]}`;
        if (pot.skill_probs[key]) {
          const [pF, pT, pU] = normTriple(pot.skill_probs[key]);
          if (pF >= pT && pF >= pU) v++;
          else if (pT >= pF && pT >= pU) po++;
        }
      }
      for (let i = 0; i < people.length; i++) {
        for (let j = i + 1; j < people.length; j++) {
          const pk = `${people[i]}||${people[j]}`;
          if (!pot.pair_probs[pk]) continue;
          const [pF, pT, pU] = normTriple(pot.pair_probs[pk]);
          if (assign[people[i]] === assign[people[j]]) {
            if (pF >= pT && pF >= pU) v++;
            else if (pT >= pF && pT >= pU) po++;
          } else {
            if (pT >= pF && pT >= pU) v++;
          }
        }
      }
      viols.push(v);
      poss.push(po);
      if (v === 0) sat.push(ci);
    }
    if (sat.length === 1) return { predIdx: sat[0], status: "sat_unique", viols };
    if (sat.length > 1) {
      let best = sat[0];
      for (const idx of sat) {
        if (poss[idx] > poss[best] || (poss[idx] === poss[best] && idx < best)) best = idx;
      }
      return { predIdx: best, status: "sat_tie", viols };
    }
    let best = 0;
    for (let i = 1; i < pot.choices.length; i++) {
      if (viols[i] < viols[best] || (viols[i] === viols[best] && poss[i] > poss[best])) best = i;
    }
    return { predIdx: best, status: "unsat", viols };
  }

  global.TemporalSolver = {
    normTriple,
    unaryLogOddsCosts,
    normalizeLocProbs,
    solveTemporalEpistemicBelief,
    hardStateEpistemicBelief,
    solveUnreliableNarratorWhodunit,
    hardSatWhodunit,
    solveConspiracyWhodunit,
    solveTeamAllocationSoftEnergy,
    hardSatTeamAllocation,
  };
})(typeof window !== "undefined" ? window : globalThis);
