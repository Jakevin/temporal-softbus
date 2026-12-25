/* Temporal SoftBus Interactive Demo — Zero-Server Pure JS Frontend */
(function () {
  "use strict";

  const I18N = {
    en: {
      eyebrow: "Zero-Server Interactive Demo · Exact In-Browser Factor-Graph Solvers",
      heroTitle: "Temporal SoftBus: Soft-Energy Factor Graphs & Pluggable Cartridges for Multi-Step Narrative Reasoning",
      heroSub: 'Explore real <strong>Qwen3-1.7B</strong> Soft-IR potentials across <strong>ToMi (n=200 zero-shot)</strong>, <strong>MuSR (708 held-out stories)</strong>, and full-length detective novel hot-swap — including the <strong>100% entity-anonymized <em>Styles</em> contamination audit</strong> — solved live in pure JavaScript.',
      affiliation: "Department of Industrial Engineering and Management, National Taipei University of Technology, Taipei, Taiwan",
      venueBadge: "Preprint Interactive Demo",
      btnColab: "Open in Colab (Free T4 · Custom Stories)",
      btnGithub: "GitHub (Code + 5.03 MB FP16 Weights)",
      btnPaper: "Zenodo Preprint (DOI)",
      kpi1Lbl: "MuSR 708 Held-Out · 0.01–0.54 ms solve",
      kpi2Lbl: "ToMi Zero-Shot All / False-Belief (vs 23% CoT)",
      kpi3Lbl: "Llama-3.2-3B+SB vs 27B Direct (OP n=120)",
      kpi4Lbl: "Styles Anonymization Audit (MRR₂)",
      tab1: "1. Epistemic Belief & ToMi Lab",
      tab2: "2. Whodunit, Deception & Novel Hot-Swap",
      tab3: "3. Team Allocation Lab",
      tab4: "4. Benchmarks, Controls & Cartridges",
      loading: "Loading <code>data/demo_bundle.json</code> (real ToMi, MuSR OP/MM/TA, 3 full-length novel cartridge series, verified stats)…",
      epSrcTomi: "ToMi Zero-Shot (12 real)",
      epSrcOp: "MuSR OP (14 held-out)",
      scenarioLbl: "Story:",
      resetBtn: "Reset",
      epVerdictTitle: "Live Verdict Comparison (In-Browser Exact Viterbi DP vs. Baselines)",
      epVerdictDesc: "Compare Temporal SoftBus Viterbi DP against Hard-State argmax and cached Qwen3-1.7B Direct / CoT / SymbCoT predictions.",
      epParamsTitle: "Viterbi DP Energy Parameters",
      epParamsDesc: "Tune physical-belief alignment λ<sub>phys</sub>, initial coupling λ<sub>init</sub>, and event costs (λ<sub>move</sub>, λ<sub>obs</sub>).",
      presetCal: "MuSR-Calibrated (Frozen on ToMi)",
      presetDef: "Zero-Tuning Default",
      epTrajTitle: "Exact Joint Trajectory (xₜ Physical vs. bₜ Belief)",
      epTrajDesc: "Decoupled states preserve false beliefs when an unseen move happens (m=1, o=0).",
      epTraceTitle: "Verbatim Qwen3-1.7B CoT Reality-Bias Failure Trace",
      epTraceDesc: "Exact generated output showing how chain-of-thought collapses onto physical reality rather than agent belief.",
      epScenesTitle: "Per-Scene Soft-IR Potentials & Noise Injection",
      epScenesDesc: "Click \"Inject Noise\" on any scene to simulate a spurious LLM observation spike and compare Hard-State vs. Viterbi DP.",
      whModeNovel: "Novel Hot-Swap & Anonymization Audit",
      whModeMm: "MuSR Murder Mysteries (11 held-out)",
      nvChLbl: "Hot-Swap Chapters 1..k",
      nvGammaLbl: "Recency γ",
      nvPairLbl: "Pair Penalty λₚₐᵢᵣ",
      nvTrajTitle: "Chapter-by-Chapter Culprit Rank Trajectory",
      nvTrajDesc: "Rank 1 is top suspect. Compare Original Styles vs. 100% Entity-Anonymized Styles to see memorization collapse live.",
      nvRankTableTitle: "Live Suspect Ranking & Hard-SAT Status",
      thSuspect: "Suspect",
      thEnergy: "Energy",
      thLieRate: "Lie Rate",
      thHardF: "Hard F",
      mmDiscLbl: "Self-Discount w_disc",
      mmClaimsTitle: "Extracted Suspect Claims (Click to Flip Self-Alibi)",
      mmClaimsDesc: "Test how latent speaker reliability r_s rescues SoftBus when a killer lies on opportunity, whereas Hard-SAT hits UNSAT.",
      taBoostLbl: "Conflict Boost",
      taChoicesTitle: "Candidate Assignments & Exact Soft-Energy",
      thAssign: "Assignment",
      thHardViol: "Hard Viol.",
      taEdgesTitle: "Skill & Pairwise Synergy Potentials (Click to Perturb)",
      taEdgesDesc: "Inject a noisy clash or poor-fit flip to watch Hard-SAT hit UNSAT while Soft-Energy degrades gracefully.",
      chartMusrTitle: "MuSR 708 Held-Out & ToMi False-Belief Accuracy",
      chartMusrDesc: "Frozen Qwen3-1.7B across all 3 MuSR splits plus zero-shot transfer to ToMi False-Belief (n=100).",
      chartDecTitle: "Controlled Deception Phase Transition (rₛ Ablation)",
      chartDecDesc: "500 4-suspect cases per level: conservative at low p_lie, crosses over at p_lie=0.4 (+3.6 pp), rescues +13.4 pp at p_lie=1.0.",
      tblMusrTitle: "MuSR Full Held-Out (n=708), 5-Fold Nested CV & Cross-Backbone Summary",
      thMethod: "Method / Backbone",
      thMean: "3-Task Mean",
      tblCtrlTitle: "3-Seed Feature-Matched Controls (No-Graph + Soft-IR)",
      tblCtrlDesc: "Cartridge advantage concentrates specifically on temporal OP (+22.4 pp over SeqConv+Soft-IR), candidly reported at parity/below on MM & TA.",
      thTask: "Task",
      thControl: "Control Model",
      thAcc: "3-Seed Mean",
      tblNovelTitle: "Novel Audit: Original vs. 100% Entity-Anonymized",
      tblNovelDesc: "Replacing every original name in Styles exposes classic detective pretraining memorization.",
      thNovel: "Novel",
      manifestTitle: "Exported FP16 Cartridges & MLX↔PyTorch Parity (<code>cartridges/manifest.json</code>)",
      manifestDesc: "All 5 checkpoints verified across MLX and PyTorch (B=16 unit-norm inputs, FP32 eval).",
      thFile: "Checkpoint",
      thRole: "Role",
      thSize: "FP16 MB",
      g6Title: "Gate 6: Lossless 2-Bit Cartridges (<code>753.2 KB</code>, 6.84×) & Shortcomings Closure",
      g7Title: "Gate 7: Auto-Compiled Soft-Factor Graphs (Auto-SoftBus) & Diagnostics",
      g7Desc: "Zero per-task solver code beyond selecting one of five reusable IR families: Auto-SoftBus prevents Logic-LM-style UNSAT collapse under uniform untruncated CoT-512 baselines.",
      thBenchModel: "Benchmark / Model",
      g6Desc: "Real bit-packed uint8 weights (148–152 KB each), exact shared-prefix KV compile speedup, and few-shot / variable-scale OOD boundary.",
      limTitle: "Honest Scope & Limitations",
      footer: "Temporal SoftBus Zero-Server Interactive Demo · Exact pure-JS factor-graph solvers verified against Python · Deployed on Cloudflare Pages",
      injectNoise: "Inject Noise",
      clearNoise: "Clear Noise",
      flipAlibi: "Flip Opp (Lie)",
      restoreClaim: "Restore",
      perturbBtn: "Flip",
    },
    zh: {
      eyebrow: "零伺服器純前端互動展示 · 瀏覽器內精確因子圖求解",
      heroTitle: "Temporal SoftBus：統一軟能量因子圖與可插拔相容性卡匣之多步敘事推理",
      heroSub: '即時瀏覽真實 <strong>Qwen3-1.7B</strong> 抽取的 Soft-IR 機率勢能，涵蓋 <strong>ToMi（n=200 零樣本）</strong>、<strong>MuSR（708 篇測試集）</strong>與兩本長篇偵探小說逐章熱插拔（含 <strong>100% 實體匿名化 <em>Styles</em> 記憶污染稽核</strong>），全程於瀏覽器內精確求解。',
      affiliation: "國立臺北科技大學 工業工程與管理系（Taipei, Taiwan）",
      venueBadge: "預印本互動展示",
      btnColab: "Open in Colab（免費 T4 · 自訂故事）",
      btnGithub: "GitHub（程式碼 + 5.03 MB FP16 權重）",
      btnPaper: "Zenodo 預印本 (DOI)",
      kpi1Lbl: "MuSR 708 測試集平均 · 0.01–0.54 ms 求解",
      kpi2Lbl: "ToMi 零樣本全體 / 錯誤信念（vs 23% CoT）",
      kpi3Lbl: "Llama-3.2-3B+SB vs 27B Direct (OP n=120)",
      kpi4Lbl: "Styles 匿名化稽核（MRR₂）",
      tab1: "1. 信念追蹤與 ToMi 實驗室",
      tab2: "2. 兇手推理、說謊與小說熱插拔",
      tab3: "3. 團隊分派實驗室",
      tab4: "4. 基準數據、對照實驗與卡匣清單",
      loading: "載入 <code>data/demo_bundle.json</code>（真實 ToMi、MuSR OP/MM/TA、3 組小說卡匣與驗證數據）…",
      epSrcTomi: "ToMi 零樣本（12 篇實測）",
      epSrcOp: "MuSR OP（14 篇測試）",
      scenarioLbl: "故事：",
      resetBtn: "重置",
      epVerdictTitle: "即時決策對比（瀏覽器精確 Viterbi DP vs. 實測基線）",
      epVerdictDesc: "並排比較 Temporal SoftBus Viterbi DP、脆弱 Hard-State argmax 與快取之 Qwen3-1.7B Direct / CoT / SymbCoT 預測。",
      epParamsTitle: "Viterbi DP 能量參數",
      epParamsDesc: "即時調整物理／信念對齊懲罰 λ<sub>phys</sub>、初始耦合 λ<sub>init</sub> 與事件成本（λ<sub>move</sub>、λ<sub>obs</sub>）。",
      presetCal: "MuSR 校準參數（零調參遷移 ToMi）",
      presetDef: "零調參預設值",
      epTrajTitle: "精確聯合狀態軌跡（xₜ 物理位置 vs. bₜ 主觀信念）",
      epTrajDesc: "當發生未被看見的移動（m=1, o=0）時，解耦狀態可正確保留錯誤信念。",
      epTraceTitle: "Qwen3-1.7B CoT 現實偏誤逐字失敗紀錄",
      epTraceDesc: "完整呈現原始思維鏈輸出如何坍縮至物理現實而非角色信念。",
      epScenesTitle: "逐幕 Soft-IR 機率勢能與雜訊注入",
      epScenesDesc: "點擊任一幕的「注入雜訊」，模擬單次 LLM 觀察尖峰錯誤，觀察 Hard-State 崩潰與 Viterbi DP 容錯。",
      whModeNovel: "長篇小說熱插拔與匿名化稽核",
      whModeMm: "MuSR 謀殺懸疑（11 篇測試）",
      nvChLbl: "熱插拔章節 1..k",
      nvGammaLbl: "時間衰減 γ",
      nvPairLbl: "雙人共犯懲罰 λₚₐᵢᵣ",
      nvTrajTitle: "逐章真兇排名軌跡",
      nvTrajDesc: "第 1 名為頭號嫌犯。切換 Styles 原文 vs. 100% 實體匿名化版，親眼驗證預訓練記憶坍縮。",
      nvRankTableTitle: "即時嫌犯排名與 Hard-SAT 狀態",
      thSuspect: "嫌疑人",
      thEnergy: "能量",
      thLieRate: "推斷說謊率",
      thHardF: "Hard F 衝突",
      mmDiscLbl: "自述折價 w_disc",
      mmClaimsTitle: "抽取之嫌疑人陳述（點擊翻轉不在場證明）",
      mmClaimsDesc: "測試潛在可靠度變數 r_s 如何在兇手於機會項目說謊時救回 SoftBus，而 Hard-SAT 陷入 UNSAT。",
      taBoostLbl: "衝突加成",
      taChoicesTitle: "候選分派方案與精確軟能量",
      thAssign: "分派方案",
      thHardViol: "Hard 違規數",
      taEdgesTitle: "技能與雙人協作勢能（點擊注入擾動）",
      taEdgesDesc: "注入單一雜訊衝突或技能誤判，觀察 Hard-SAT 陷入 UNSAT 而 Soft-Energy 優雅退化。",
      chartMusrTitle: "MuSR 708 測試集與 ToMi 錯誤信念準確率",
      chartMusrDesc: "凍結 Qwen3-1.7B 於三項 MuSR 任務，以及零樣本遷移至 ToMi 錯誤信念（n=100）之表現。",
      chartDecTitle: "可控說謊相變曲線（rₛ 消融實驗）",
      chartDecDesc: "每級 500 筆 4 嫌犯模擬：低 p_lie 保守、p_lie=0.4 交叉領先（+3.6 pp）、p_lie=1.0 救回 +13.4 pp。",
      tblMusrTitle: "MuSR 完整測試集（n=708）、5-Fold Nested CV 與跨骨幹摘要",
      thMethod: "方法 / 模型骨幹",
      thMean: "三任務平均",
      tblCtrlTitle: "3 種子特徵對齊對照組（無圖模型 + Soft-IR）",
      tblCtrlDesc: "學得卡匣的優勢明確集中於時序 OP（領先 SeqConv+Soft-IR +22.4 pp）；MM 與 TA 誠實報告打平或略低。",
      thTask: "任務",
      thControl: "對照模型",
      thAcc: "3 種子平均",
      tblNovelTitle: "小說稽核：原文 vs. 100% 實體匿名化",
      tblNovelDesc: "完全替換 Styles 原始人名與地名後，直接揭露經典偵探小說之預訓練記憶。",
      thNovel: "小說版本",
      manifestTitle: "已匯出 FP16 卡匣與 MLX↔PyTorch 數值對齊（<code>cartridges/manifest.json</code>）",
      manifestDesc: "全部 5 顆權重皆通過 MLX 與 PyTorch 雙框架驗證（B=16 單位向量輸入，FP32 評估）。",
      thFile: "權重檔案",
      thRole: "功能角色",
      thSize: "FP16 MB",
      g6Title: "Gate 6：無損 2-Bit 真實打包卡匣（<code>753.2 KB</code>，6.84×）與短板補強",
      g7Title: "Gate 7：自動編譯軟因子圖（Auto-SoftBus）與瓶頸診斷",
      g7Desc: "零任務專屬求解器程式碼（從 5 種可重用 IR 家族擇一），全基準統一採用無截斷 CoT-512 對照，有效避免 Logic-LM 式 UNSAT 崩潰。",
      thBenchModel: "基準 / 模型",
      g6Desc: "真實 4 codes/byte uint8 權重（單顆 148–152 KB）、Exact Shared-Prefix KV 編譯加速與少樣本／變動規模邊界。",
      limTitle: "研究邊界與誠實限制",
      footer: "Temporal SoftBus 零伺服器互動展示 · 純 JS 因子圖求解器與 Python 精確對齊 · 部署於 Cloudflare Pages",
      injectNoise: "注入雜訊",
      clearNoise: "清除雜訊",
      flipAlibi: "翻轉為說謊",
      restoreClaim: "復原",
      perturbBtn: "擾動",
    },
  };

  let LANG = new URLSearchParams(window.location.search).get("lang") === "zh" ? "zh" : "en";
  let BUNDLE = null;
  let epSrc = "tomi";
  let epIdx = 0;
  let epCorrupted = {}; // sceneIdx -> true
  let whMode = "novel";
  let nvKey = "styles_orig";
  let mmIdx = 0;
  let mmFlipped = {}; // claimIndex -> true
  let taIdx = 0;
  let taSkillFlipped = {};
  let taPairFlipped = {};

  function t(k) { return (I18N[LANG] && I18N[LANG][k]) || I18N.en[k] || k; }
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function applyLang() {
    document.documentElement.lang = LANG === "zh" ? "zh-Hant" : "en";
    document.querySelectorAll(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === LANG));
    document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
    if (BUNDLE) {
      renderEpistemic();
      renderWhodunit();
      renderTeam();
      renderBenchmarks();
    }
  }

  // -------------------------------------------------------------------------
  // Tab 1: Epistemic Belief & ToMi Lab
  // -------------------------------------------------------------------------
  function getEpItems() { return epSrc === "tomi" ? BUNDLE.tomi_items : BUNDLE.op_items; }

  function populateEpSelect() {
    const sel = document.getElementById("epSelect");
    const items = getEpItems();
    sel.innerHTML = items.map((it, i) => {
      const tag = epSrc === "tomi"
        ? `${it.belief_type === "false_belief" ? "FB" : "TB"}${it.has_verbatim_trace ? " · CoT trace" : ""}`
        : it.tag;
      return `<option value="${i}">[${tag}] ${it.id} — ${it.agent} / ${it.obj}</option>`;
    }).join("");
    if (epIdx >= items.length) epIdx = 0;
    sel.value = String(epIdx);
  }

  function getEpScenes(it) {
    return it.scenes.map((sc) => {
      if (!epCorrupted[sc.scene_idx]) return sc;
      const alt = it.choices.find((c) => c !== it.choices[it.answer_index]) || it.choices[0];
      const obs = { NONE: 0.08 };
      it.choices.forEach((c) => { obs[c] = c === alt ? 0.88 : 0.04 / Math.max(it.choices.length - 1, 1); });
      return Object.assign({}, sc, { obs_probs: obs });
    });
  }

  function renderEpistemic() {
    const items = getEpItems();
    const it = items[epIdx] || items[0];
    const scenes = getEpScenes(it);
    const locs = it.choices;
    const cfg = {
      lam_phys: parseFloat(document.getElementById("epLamPhys").value),
      lam_init: parseFloat(document.getElementById("epLamInit").value),
      lam_move: parseFloat(document.getElementById("epLamMove").value),
      lam_obs: parseFloat(document.getElementById("epLamObs").value),
      obs_bias: epLamPresetBias(),
      move_bias: epLamPresetBias(),
    };
    document.getElementById("epLamPhysVal").textContent = cfg.lam_phys.toFixed(2);
    document.getElementById("epLamInitVal").textContent = cfg.lam_init.toFixed(2);
    document.getElementById("epLamMoveVal").textContent = cfg.lam_move.toFixed(2);
    document.getElementById("epLamObsVal").textContent = cfg.lam_obs.toFixed(2);

    const soft = TemporalSolver.solveTemporalEpistemicBelief(scenes, locs, cfg);
    const hard = TemporalSolver.hardStateEpistemicBelief(scenes, locs);
    const gold = it.answer_index;

    document.getElementById("epQueryText").textContent = epSrc === "tomi"
      ? it.question
      : `Where would ${it.agent} look for the ${it.obj}?`;
    document.getElementById("epMetaBadges").innerHTML =
      `<span class="badge badge-green">GT: ${esc(locs[gold])}</span>` +
      (epSrc === "tomi" ? ` <span class="badge badge-blue">${esc(it.belief_type)}</span>` : ` <span class="badge badge-amber">${esc(it.tag)}</span>`);
    document.getElementById("epPremiseText").textContent = epSrc === "tomi"
      ? it.premise
      : it.scenes.filter((s) => s.active).map((s) => `[s${s.scene_idx}] ${s.text}`).join(" · ").slice(0, 420);

    const bl = it.baselines;
    const cards = [
      { label: "Temporal SoftBus (Live JS)", val: locs[soft.predIdx], ok: soft.predIdx === gold, sub: `E = ${soft.energies[locs[soft.predIdx]].toFixed(2)}` },
      { label: "Hard-State Argmax", val: locs[hard.predIdx], ok: hard.predIdx === gold, sub: `conflict = ${hard.conflict}` },
      { label: "Qwen3-1.7B Direct", val: locs[bl.direct.pred], ok: bl.direct.pred === gold, sub: `${bl.direct.ms} ms` },
      { label: "Qwen3-1.7B CoT", val: locs[bl.cot.pred], ok: bl.cot.pred === gold, sub: `${bl.cot.ms} ms` },
    ];
    if (bl.symbcot) {
      cards.push({ label: "Qwen3-1.7B SymbCoT", val: locs[bl.symbcot.pred], ok: bl.symbcot.pred === gold, sub: `${bl.symbcot.ms} ms` });
    }
    document.getElementById("epVerdictGrid").innerHTML = cards.map((c) => `
      <div class="verdict-card ${c.ok ? "good" : "bad"}">
        <div class="verdict-label">${esc(c.label)}</div>
        <div class="verdict-value">${c.ok ? "✓ " : "✗ "}${esc(c.val)}</div>
        <div class="verdict-sub">${esc(c.sub)}</div>
      </div>`).join("");

    document.getElementById("epStatusBadge").innerHTML = Object.keys(epCorrupted).length > 0
      ? `<span class="badge badge-vermilion">Noise injected: ${Object.keys(epCorrupted).length} scene(s)</span>`
      : `<span class="badge badge-blue">Real Qwen3-1.7B Soft-IR</span>`;

    // Trajectory SVG
    renderEpTrajSvg(soft.trajectory, locs);

    // Energy bars
    const eVals = locs.map((l) => soft.energies[l]);
    const eMin = Math.min(...eVals);
    const eMax = Math.max(...eVals, eMin + 0.1);
    document.getElementById("epEnergyBars").innerHTML = locs.map((l, i) => {
      const e = soft.energies[l];
      const pct = Math.max(4, Math.round((1 - (e - eMin) / Math.max(eMax - eMin, 1e-6)) * 100));
      const color = i === soft.predIdx ? "#0072B2" : "#9CA3AF";
      return `<div style="font-size:12px;margin-bottom:5px;">
        <div style="display:flex;justify-content:space-between;">
          <span>${esc(l)} ${i === gold ? '<span class="badge badge-green">GT</span>' : ""}</span>
          <span class="mono">${e.toFixed(3)}</span>
        </div>
        <div class="mini-bar"><span style="width:${pct}%;background:${color};"></span></div>
      </div>`;
    }).join("");

    // Verbatim CoT failure trace
    const traceCard = document.getElementById("epTraceCard");
    if (it.cot_trace) {
      traceCard.style.display = "";
      document.getElementById("epTraceBox").textContent = it.cot_trace;
    } else {
      traceCard.style.display = "none";
    }

    const sScroll = document.getElementById("epScenesList").scrollTop;
    // Scene cards
    document.getElementById("epScenesList").innerHTML = scenes.map((sc) => {
      const isBad = !!epCorrupted[sc.scene_idx];
      const pt = Object.entries(sc.phys_probs).sort((a, b) => b[1] - a[1]).slice(0, 3);
      const ot = Object.entries(sc.obs_probs).sort((a, b) => b[1] - a[1]).slice(0, 3);
      return `<div class="scene-card ${isBad ? "corrupted" : ""}">
        <div class="scene-head">
          <span class="mono" style="font-weight:700;font-size:11.5px;">Scene ${sc.scene_idx} ${sc.active ? "· active" : "· filler"}</span>
          <button type="button" class="btn btn-xs" data-ep-corrupt="${sc.scene_idx}">${isBad ? t("clearNoise") : t("injectNoise")}</button>
        </div>
        <div style="font-size:12px;color:var(--text-muted);">${esc(sc.text)}</div>
        <div class="prob-pills">
          <span style="font-weight:700;color:var(--text-soft);">phys:</span>
          ${pt.map(([k, v], j) => `<span class="prob-pill ${j === 0 ? "top" : ""}">${esc(k)}: ${v.toFixed(2)}</span>`).join("")}
        </div>
        <div class="prob-pills">
          <span style="font-weight:700;color:var(--text-soft);">obs:</span>
          ${ot.map(([k, v], j) => `<span class="prob-pill ${j === 0 ? "obs" : ""}">${esc(k)}: ${v.toFixed(2)}</span>`).join("")}
        </div>
      </div>`;
    }).join("");
    document.getElementById("epScenesList").scrollTop = sScroll;
    document.querySelectorAll("[data-ep-corrupt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sidx = btn.dataset.epCorrupt;
        if (epCorrupted[sidx]) delete epCorrupted[sidx];
        else epCorrupted[sidx] = true;
        renderEpistemic();
      });
    });
  }

  let epBias = -0.5;
  function epLamPresetBias() { return epBias; }

  function renderEpTrajSvg(traj, locs) {
    const svg = document.getElementById("epTrajSvg");
    const W = 600, H = 220, ml = 128, mr = 24, mt = 38, mb = 34;
    if (!traj || !traj.length) { svg.innerHTML = ""; return; }
    const pw = W - ml - mr, ph = H - mt - mb;
    const xAt = (i) => traj.length === 1 ? ml + pw / 2 : ml + (i / (traj.length - 1)) * pw;
    const yAt = (loc) => {
      const idx = Math.max(0, locs.indexOf(loc));
      return locs.length === 1 ? mt + ph / 2 : mt + (idx / (locs.length - 1)) * ph;
    };
    let s = "";
    locs.forEach((loc) => {
      const y = yAt(loc);
      s += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>`;
      s += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#374151">${esc(loc.slice(0, 17))}</text>`;
    });
    const physPts = traj.map((p, i) => `${xAt(i)},${yAt(p.phys_loc)}`).join(" ");
    const belPts = traj.map((p, i) => `${xAt(i)},${yAt(p.belief_loc) + 4}`).join(" ");
    s += `<polyline fill="none" stroke="#D55E00" stroke-width="2.5" stroke-dasharray="6,4" points="${physPts}"/>`;
    s += `<polyline fill="none" stroke="#0072B2" stroke-width="3" points="${belPts}"/>`;
    traj.forEach((p, i) => {
      const x = xAt(i);
      s += `<circle cx="${x}" cy="${yAt(p.phys_loc)}" r="4.5" fill="#D55E00"/>`;
      s += `<circle cx="${x}" cy="${yAt(p.belief_loc) + 4}" r="4.5" fill="#0072B2"/>`;
      s += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="#6B7280">s${p.scene_idx}</text>`;
    });
    s += `<line x1="${ml}" y1="12" x2="${ml + 20}" y2="12" stroke="#D55E00" stroke-width="2.5" stroke-dasharray="5,3"/>`;
    s += `<text x="${ml + 26}" y="16" font-size="11" fill="#D55E00" font-weight="700">Physical xₜ</text>`;
    s += `<line x1="${ml + 120}" y1="12" x2="${ml + 140}" y2="12" stroke="#0072B2" stroke-width="3"/>`;
    s += `<text x="${ml + 146}" y="16" font-size="11" fill="#0072B2" font-weight="700">Belief bₜ</text>`;
    svg.innerHTML = s;
  }

  // -------------------------------------------------------------------------
  // Tab 2: Whodunit, Deception & Novel Hot-Swap
  // -------------------------------------------------------------------------
  function populateWhSelect() {
    const sel = document.getElementById("whSelect");
    if (whMode === "novel") {
      sel.innerHTML = Object.values(BUNDLE.novels).map((nv) =>
        `<option value="${nv.key}">${esc(nv.title)} (${nv.chapters.length} ch, ${nv.total_kb} KB)</option>`
      ).join("");
      sel.value = nvKey;
    } else {
      sel.innerHTML = BUNDLE.mm_items.map((it, i) =>
        `<option value="${i}">${it.id} — ${it.suspects.join(" vs. ")} (GT: ${it.suspects[it.answer_index]})</option>`
      ).join("");
      if (mmIdx >= BUNDLE.mm_items.length) mmIdx = 0;
      sel.value = String(mmIdx);
    }
  }

  function renderWhodunit() {
    document.querySelectorAll("[data-wh-mode]").forEach((b) => b.classList.toggle("active", b.dataset.whMode === whMode));
    document.getElementById("whNovelPane").style.display = whMode === "novel" ? "" : "none";
    document.getElementById("whMmPane").style.display = whMode === "mm" ? "" : "none";
    if (whMode === "novel") renderNovelHotSwap();
    else renderMmPanel();
  }

  function renderNovelHotSwap() {
    const nv = BUNDLE.novels[nvKey];
    const chSlider = document.getElementById("nvChSlider");
    chSlider.max = String(nv.chapters.length);
    if (parseInt(chSlider.value, 10) > nv.chapters.length) chSlider.value = String(nv.chapters.length);
    const maxCh = parseInt(chSlider.value, 10);
    const lamLie = parseFloat(document.getElementById("nvLieSlider").value);
    const gamma = parseFloat(document.getElementById("nvGammaSlider").value);
    const lamPair = parseFloat(document.getElementById("nvPairSlider").value);

    document.getElementById("nvChVal").textContent = String(maxCh);
    document.getElementById("nvLieVal").textContent = lamLie.toFixed(2);
    document.getElementById("nvGammaVal").textContent = gamma.toFixed(2);
    document.getElementById("nvPairVal").textContent = lamPair.toFixed(2);

    document.getElementById("whContextBox").innerHTML =
      `<div class="profile-label"><span>${esc(nv.title)}</span><span class="badge badge-blue">GT: ${esc(nv.ground_truth)}</span></div>` +
      `<div style="font-size:12.5px;color:var(--text-muted);">${esc(nv.note)}</div>`;

    const cfg = { lam_lie_per_claim: lamLie, recency_gamma: gamma, lam_pair_penalty: lamPair };
    const rankCurve = [];
    let claimsAcc = [];
    let edgesAcc = [];
    let curRes = null;
    let curHard = null;

    nv.chapters.forEach((ch) => {
      claimsAcc = claimsAcc.concat(ch.suspect_claims);
      edgesAcc = edgesAcc.concat(ch.edges);
      const r = TemporalSolver.solveConspiracyWhodunit(nv.suspects, claimsAcc, edgesAcc, cfg);
      const gtRank = r.single_ranking.findIndex((x) => x.suspect === nv.ground_truth) + 1;
      rankCurve.push({ ch: ch.chapter_idx, rank: gtRank });
      if (ch.chapter_idx === maxCh) {
        curRes = r;
        curHard = TemporalSolver.hardSatWhodunit(nv.suspects, claimsAcc);
      }
    });

    const curGtRank = rankCurve.find((p) => p.ch === maxCh).rank;
    document.getElementById("nvAuditBadge").innerHTML = curGtRank === 1
      ? `<span class="badge badge-green">Ch ${maxCh}: GT Rank #1</span>`
      : `<span class="badge badge-vermilion">Ch ${maxCh}: GT Rank #${curGtRank} / ${nv.suspects.length}</span>`;

    document.getElementById("nvHardStatLine").textContent =
      `SoftBus k=${curRes.best_hypothesis.k} top: ${curRes.best_hypothesis.culprits.join(" + ")} | Hard-SAT: ${nv.suspects[curHard.predIdx]} (${curHard.status})`;

    const fMap = {};
    nv.suspects.forEach((s, i) => { fMap[s] = curHard.fCounts[i]; });
    document.querySelector("#nvRankTable tbody").innerHTML = curRes.single_ranking.map((row, i) => {
      const isGt = row.suspect === nv.ground_truth;
      return `<tr>
        <td><span class="rank-badge ${isGt ? "gt" : ""}">#${i + 1}</span></td>
        <td><strong>${esc(row.suspect)}</strong> ${isGt ? '<span class="badge badge-vermilion">GT</span>' : ""}</td>
        <td class="mono">${row.energy.toFixed(3)}</td>
        <td class="mono">${(100 * row.lie_rate).toFixed(1)}%</td>
        <td class="mono">${fMap[row.suspect]}</td>
      </tr>`;
    }).join("");

    const topPair = curRes.pair_ranking[0];
    document.getElementById("nvPairBox").innerHTML = topPair
      ? `<strong>Top conspiracy pair (k=2):</strong> ${esc(topPair.pair.join(" + "))} · E = <span class="mono">${topPair.energy.toFixed(3)}</span> · collusion = <span class="mono">${topPair.collusion.toFixed(2)}</span>`
      : "";

    renderNovelRankSvg(rankCurve, nv.suspects.length, maxCh, nvKey === "styles_anon" ? "#D55E00" : "#0072B2");
  }

  function renderNovelRankSvg(curve, N, maxCh, color) {
    const svg = document.getElementById("nvRankSvg");
    const W = 600, H = 280, ml = 54, mr = 24, mt = 24, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xAt = (i) => curve.length <= 1 ? ml + pw / 2 : ml + (i / (curve.length - 1)) * pw;
    const yAt = (rk) => mt + ((rk - 1) / Math.max(N - 1, 1)) * ph;
    let s = "";
    for (let rk = 1; rk <= N; rk++) {
      const y = yAt(rk);
      s += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>`;
      s += `<text x="${ml - 10}" y="${y + 4}" text-anchor="end" font-size="11" fill="#4B5563">#${rk}</text>`;
    }
    const pts = curve.map((p, i) => `${xAt(i)},${yAt(p.rank)}`).join(" ");
    s += `<polyline fill="none" stroke="${color}" stroke-width="3" points="${pts}"/>`;
    curve.forEach((p, i) => {
      const x = xAt(i), y = yAt(p.rank);
      const isCur = p.ch === maxCh;
      s += `<circle cx="${x}" cy="${y}" r="${isCur ? 7 : 4.2}" fill="${isCur ? "#D55E00" : color}" stroke="#FFF" stroke-width="1.5"/>`;
      s += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="${isCur ? "#111827" : "#6B7280"}" font-weight="${isCur ? "700" : "400"}">C${p.ch}</text>`;
    });
    svg.innerHTML = s;
  }

  function renderMmPanel() {
    const it = BUNDLE.mm_items[mmIdx] || BUNDLE.mm_items[0];
    const gold = it.answer_index;
    const cfg = {
      lam_lie_guilty: parseFloat(document.getElementById("mmLieG").value),
      lam_lie_innocent: parseFloat(document.getElementById("mmLieI").value),
      self_discount_weight: parseFloat(document.getElementById("mmDisc").value),
      lam_uniq: 1e6,
    };
    document.getElementById("mmLieGVal").textContent = cfg.lam_lie_guilty.toFixed(2);
    document.getElementById("mmLieIVal").textContent = cfg.lam_lie_innocent.toFixed(2);
    document.getElementById("mmDiscVal").textContent = cfg.self_discount_weight.toFixed(2);

    const claims = it.claims.map((cl, idx) => {
      if (!mmFlipped[idx]) return cl;
      return Object.assign({}, cl, { speaker_is_self: 1.0, p_opp: [0.94, 0.03, 0.03] });
    });
    const soft = TemporalSolver.solveUnreliableNarratorWhodunit(it.suspects, claims, cfg);
    const hard = TemporalSolver.hardSatWhodunit(it.suspects, claims);

    document.getElementById("whContextBox").innerHTML =
      `<div class="profile-label"><span>${esc(it.id)} · ${it.suspects.join(" vs. ")}</span><span class="badge badge-green">GT: ${esc(it.suspects[gold])}</span></div>` +
      `<div style="font-size:12.5px;color:var(--text-muted);">${claims.length} extracted suspect claims from frozen Qwen3-1.7B (${it.baselines.extract_ms} ms offline compile).</div>`;

    const bl = it.baselines;
    const cards = [
      { label: "Temporal SoftBus (Live JS)", val: it.suspects[soft.predIdx], ok: soft.predIdx === gold, sub: `r_winner = ${soft.rAsGuilty[soft.winner]}` },
      { label: "Hard-SAT (No Lie r_s=1)", val: it.suspects[hard.predIdx], ok: hard.predIdx === gold, sub: `status = ${hard.status}` },
      { label: "Qwen3-1.7B Direct", val: it.suspects[bl.direct.pred], ok: bl.direct.pred === gold, sub: `${bl.direct.ms} ms` },
      { label: "Qwen3-1.7B CoT-1024", val: it.suspects[bl.cot1024.pred], ok: bl.cot1024.pred === gold, sub: `CoT-320: ${it.suspects[bl.cot320.pred]}` },
    ];
    document.getElementById("mmVerdictGrid").innerHTML = cards.map((c) => `
      <div class="verdict-card ${c.ok ? "good" : "bad"}">
        <div class="verdict-label">${esc(c.label)}</div>
        <div class="verdict-value">${c.ok ? "✓ " : "✗ "}${esc(c.val)}</div>
        <div class="verdict-sub">${esc(c.sub)}</div>
      </div>`).join("");

    document.getElementById("mmClaimsList").innerHTML = claims.map((cl, idx) => {
      const fl = !!mmFlipped[idx];
      return `<div class="scene-card ${fl ? "corrupted" : ""}">
        <div class="scene-head">
          <span style="font-size:12px;"><strong>${esc(cl.suspect)}</strong> · s${cl.scene_idx} · <span class="mono">self=${cl.speaker_is_self.toFixed(2)}</span></span>
          <button type="button" class="btn btn-xs" data-mm-flip="${idx}">${fl ? t("restoreClaim") : t("flipAlibi")}</button>
        </div>
        <div style="font-size:11.5px;color:var(--text-muted);">${esc(cl.quote)}</div>
        <div class="prob-pills mono">
          <span class="prob-pill">M:[${cl.p_means.map((x) => x.toFixed(2)).join(",")}]</span>
          <span class="prob-pill">V:[${cl.p_motive.map((x) => x.toFixed(2)).join(",")}]</span>
          <span class="prob-pill ${fl ? "top" : ""}">O:[${cl.p_opp.map((x) => x.toFixed(2)).join(",")}]</span>
        </div>
      </div>`;
    }).join("");
    document.querySelectorAll("[data-mm-flip]").forEach((b) => {
      b.addEventListener("click", () => {
        const i = b.dataset.mmFlip;
        if (mmFlipped[i]) delete mmFlipped[i];
        else mmFlipped[i] = true;
        renderMmPanel();
      });
    });
  }

  // -------------------------------------------------------------------------
  // Tab 3: Team Allocation Lab
  // -------------------------------------------------------------------------
  function populateTaSelect() {
    document.getElementById("taSelect").innerHTML = BUNDLE.ta_items.map((it, i) =>
      `<option value="${i}">${it.id} — ${it.people.join(", ")} (${it.choices.length} choices)</option>`
    ).join("");
  }

  function renderTeam() {
    const it = BUNDLE.ta_items[taIdx] || BUNDLE.ta_items[0];
    const gold = it.answer_index;
    const skillProbs = {};
    Object.entries(it.skill_probs).forEach(([k, v]) => {
      skillProbs[k] = taSkillFlipped[k] ? [0.85, 0.08, 0.07] : v;
    });
    const pairProbs = {};
    Object.entries(it.pair_probs).forEach(([k, v]) => {
      pairProbs[k] = taPairFlipped[k] ? [0.85, 0.08, 0.07] : v;
    });
    const pot = { people: it.people, roles: it.roles, choices: it.choices, skill_probs: skillProbs, pair_probs: pairProbs };
    const cfg = {
      lam_skill: parseFloat(document.getElementById("taLamSkill").value),
      lam_syn: parseFloat(document.getElementById("taLamSyn").value),
      pair_conflict_boost: parseFloat(document.getElementById("taBoost").value),
    };
    document.getElementById("taLamSkillVal").textContent = cfg.lam_skill.toFixed(2);
    document.getElementById("taLamSynVal").textContent = cfg.lam_syn.toFixed(2);
    document.getElementById("taBoostVal").textContent = cfg.pair_conflict_boost.toFixed(2);

    const soft = TemporalSolver.solveTeamAllocationSoftEnergy(pot, cfg);
    const hard = TemporalSolver.hardSatTeamAllocation(pot);
    const bl = it.baselines;
    const cards = [
      { label: "Temporal SoftBus (Live JS)", val: `Choice #${soft.predIdx}`, ok: soft.predIdx === gold, sub: `E = ${soft.energies[soft.predIdx].toFixed(3)}` },
      { label: "Hard-SAT", val: `Choice #${hard.predIdx}`, ok: hard.predIdx === gold, sub: `status = ${hard.status}` },
      { label: "Qwen3-1.7B Direct", val: `Choice #${bl.direct.pred}`, ok: bl.direct.pred === gold, sub: `${bl.direct.ms} ms` },
      { label: "Qwen3-1.7B CoT", val: `Choice #${bl.cot.pred}`, ok: bl.cot.pred === gold, sub: `${bl.cot.ms} ms` },
    ];
    document.getElementById("taVerdictGrid").innerHTML = cards.map((c) => `
      <div class="verdict-card ${c.ok ? "good" : "bad"}">
        <div class="verdict-label">${esc(c.label)}</div>
        <div class="verdict-value">${c.ok ? "✓ " : "✗ "}${esc(c.val)}</div>
        <div class="verdict-sub">${esc(c.sub)}</div>
      </div>`).join("");

    document.querySelector("#taChoicesTable tbody").innerHTML = it.choices.map((assign, ci) => {
      const txt = Object.entries(assign).map(([p, r]) => `${p}→${r}`).join(", ");
      return `<tr>
        <td class="mono">${ci} ${ci === gold ? '<span class="badge badge-green">GT</span>' : ""} ${ci === soft.predIdx ? '<span class="badge badge-blue">SB</span>' : ""}</td>
        <td style="font-size:12px;">${esc(txt)}</td>
        <td class="mono">${soft.energies[ci].toFixed(3)}</td>
        <td class="mono">${hard.viols[ci]}</td>
      </tr>`;
    }).join("");

    document.getElementById("taSkillsGrid").innerHTML = Object.entries(skillProbs).map(([k, v]) => {
      const fl = !!taSkillFlipped[k];
      return `<div class="ta-cell ${fl ? "flipped" : ""}">
        <div><strong>${esc(k.replace("||", " → "))}</strong><div class="mono" style="font-size:10.5px;color:var(--text-soft);">P/G/U: ${v.map((x) => x.toFixed(2)).join("/")}</div></div>
        <button type="button" class="btn btn-xs" data-ta-sk="${esc(k)}">${fl ? "↺" : t("perturbBtn")}</button>
      </div>`;
    }).join("");
    document.getElementById("taPairsGrid").innerHTML = Object.entries(pairProbs).map(([k, v]) => {
      const fl = !!taPairFlipped[k];
      return `<div class="ta-cell ${fl ? "flipped" : ""}">
        <div><strong>${esc(k.replace("||", " ↔ "))}</strong><div class="mono" style="font-size:10.5px;color:var(--text-soft);">C/S/U: ${v.map((x) => x.toFixed(2)).join("/")}</div></div>
        <button type="button" class="btn btn-xs" data-ta-pr="${esc(k)}">${fl ? "↺" : t("perturbBtn")}</button>
      </div>`;
    }).join("");
    document.querySelectorAll("[data-ta-sk]").forEach((b) => b.addEventListener("click", () => {
      const k = b.dataset.taSk;
      if (taSkillFlipped[k]) delete taSkillFlipped[k]; else taSkillFlipped[k] = true;
      renderTeam();
    }));
    document.querySelectorAll("[data-ta-pr]").forEach((b) => b.addEventListener("click", () => {
      const k = b.dataset.taPr;
      if (taPairFlipped[k]) delete taPairFlipped[k]; else taPairFlipped[k] = true;
      renderTeam();
    }));
  }

  // -------------------------------------------------------------------------
  // Tab 4: Benchmarks, Controls & Cartridges
  // -------------------------------------------------------------------------
  function renderBenchmarks() {
    const bm = BUNDLE.benchmarks;
    const findM = (arr, name) => (arr.find((x) => x.name === name) || {}).accuracy || 0;
    const op = bm.musr_full.op.methods;
    const mm = bm.musr_full.mm.methods;
    const ta = bm.musr_full.ta.methods;
    const fb = bm.tomi_200.false_belief_100;

    // Bar chart: MuSR OP/MM/TA + ToMi FB
    renderBarChartSvg(document.getElementById("musrBarSvg"), [
      { label: "OP", vals: [100 * findM(op, "Direct"), 100 * findM(op, "CoT"), 100 * findM(op, "Hard_State"), 100 * findM(op, "SoftBus_Cal")] },
      { label: "MM", vals: [100 * findM(mm, "Direct"), 100 * bm.mm_cot1024.accuracy, 100 * findM(mm, "Hard_SAT"), 100 * findM(mm, "SoftBus_Cal")] },
      { label: "TA", vals: [100 * findM(ta, "Direct"), 100 * findM(ta, "CoT"), 100 * findM(ta, "Hard_SAT"), 100 * findM(ta, "SoftBus_Cal")] },
      { label: "ToMi FB", vals: [100 * fb.direct.accuracy, 100 * fb.cot.accuracy, 100 * fb.hard.accuracy, 100 * fb.soft_cal.accuracy] },
    ], ["Direct", "CoT", "Hard", "SoftBus-Cal"], ["#9CA3AF", "#E69F00", "#D55E00", "#0072B2"]);

    // Deception phase transition SVG
    renderDeceptionSvg(document.getElementById("deceptionSvg"), bm.deception_curve);

    // MuSR summary table
    const mean3 = (a, b, c) => ((a + b + c) / 3).toFixed(1) + "%";
    const op120 = bm.op_120_cross_backbone.methods;
    const rows = [
      ["Direct (Qwen3-1.7B)", 100 * findM(op, "Direct"), 100 * findM(mm, "Direct"), 100 * findM(ta, "Direct")],
      ["RAG Top-3 (0.6B+1.7B)", 100 * findM(op, "RAG_Top3"), 100 * findM(mm, "RAG_Top3"), 100 * findM(ta, "RAG_Top3")],
      ["Zero-Shot CoT (Qwen3-1.7B)", 100 * findM(op, "CoT"), 100 * bm.mm_cot1024.accuracy, 100 * findM(ta, "CoT")],
      ["Hard-State / Hard-SAT", 100 * findM(op, "Hard_State"), 100 * findM(mm, "Hard_SAT"), 100 * findM(ta, "Hard_SAT")],
      ["Temporal SoftBus (Default)", 100 * findM(op, "SoftBus_Def"), 100 * findM(mm, "SoftBus_Def"), 100 * findM(ta, "SoftBus_Def")],
      ["Temporal SoftBus (Calibrated)", 100 * findM(op, "SoftBus_Cal"), 100 * findM(mm, "SoftBus_Cal"), 100 * findM(ta, "SoftBus_Cal")],
    ];
    document.querySelector("#musrSummaryTable tbody").innerHTML = rows.map((r, i) => `
      <tr style="${i === rows.length - 1 ? "background:var(--oi-blue-bg);font-weight:700;" : ""}">
        <td>${esc(r[0])}${i === 2 ? " <span class='badge badge-amber'>MM CoT-1024</span>" : ""}</td>
        <td class="mono">${r[1].toFixed(1)}%</td>
        <td class="mono">${r[2].toFixed(1)}%</td>
        <td class="mono">${r[3].toFixed(1)}%</td>
        <td class="mono">${mean3(r[1], r[2], r[3])}</td>
      </tr>`).join("") + `
      <tr>
        <td>Llama-3.2-3B-4bit + SoftBus (OP n=120)</td>
        <td class="mono"><strong>${(100 * op120.Llama3B_SoftBus_Def.accuracy).toFixed(1)}%</strong></td>
        <td class="mono">—</td><td class="mono">—</td><td class="mono">vs Qwen3.8-27B ${(100 * op120.Qwen27B_Direct.accuracy).toFixed(1)}% (p_cl=0.016)</td>
      </tr>`;

    const m2 = bm.m2_nested_cv;
    document.getElementById("nestedCvNote").textContent =
      `5-Fold Disjoint Nested CV: OP ${(100 * m2.op.nested_5fold.acc).toFixed(1)}% · MM ${(100 * m2.mm.nested_5fold.acc).toFixed(1)}% (zero-tuning uniq=1e6 alone: ${(100 * m2.mm_fixed_uniq1e6.default_all_acc).toFixed(1)}%) · TA ${(100 * m2.ta.nested_5fold.acc).toFixed(1)}%.`;

    // 3-seed Feature-matched controls
    const m1 = bm.m1_softir_controls;
    const ctrlRows = [
      ["OP (n=256)", "SeqConv + Soft-IR (No-Graph, 1.14 MB)", m1.object_placements.SeqConv_SoftIR],
      ["OP (n=256)", "SoftIR-Only SeqConv (0.027 MB)", m1.object_placements.SoftIR_Only_SeqConv],
      ["OP (n=256)", "Hybrid Temporal Cartridge (1.00 MB)", m1.object_placements.Hybrid_Cartridge],
      ["MM (n=250)", "MLP + Soft-IR (No-Graph)", m1.murder_mysteries.MLP_SoftIR],
      ["MM (n=250)", "Hybrid Cartridge (1.01 MB)", m1.murder_mysteries.Hybrid_Cartridge],
      ["TA (n=250)", "ChoiceMLP + Soft-IR (No-Graph, 1.00 MB)", m1.team_allocation.ChoiceMLP_SoftIR],
      ["TA (n=250)", "Hybrid Cartridge (1.01 MB)", m1.team_allocation.Hybrid_Cartridge],
    ];
    document.querySelector("#controlsTable tbody").innerHTML = ctrlRows.filter((r) => r[2]).map((r) => `
      <tr>
        <td class="mono">${esc(r[0])}</td>
        <td>${esc(r[1])}</td>
        <td class="mono">${(100 * r[2].mean).toFixed(1)}% &plusmn; ${(100 * r[2].std).toFixed(1)}%</td>
      </tr>`).join("");

    // Novel audit table
    const na = bm.novel_audit;
    const sOrig = na.styles_orig.summary || na.styles_orig;
    const sAnon = na.styles_anon.summary || na.styles_anon;
    const sHound = na.hound.summary || na.hound;
    const naRows = [
      ["Styles (Original, 7 sus.)", sOrig.softbus_rank, sOrig.mention_freq_rank, sOrig.hard_sat_unsat_chapters, "13"],
      ["Styles (100% Anonymized)", sAnon.softbus_rank, sAnon.mention_freq_rank, sAnon.hard_sat_unsat_chapters, "13"],
      ["Hound (excl. victim, 6 sus.)", sHound.softbus_rank, sHound.mention_freq_rank, sHound.hard_sat_unsat_chapters, "15"],
    ];
    let naHtml = naRows.map((r, i) => `
      <tr style="${i === 1 ? "background:var(--oi-vermilion-bg);" : ""}">
        <td><strong>${esc(r[0])}</strong></td>
        <td class="mono">${r[1].mrr_second_half.toFixed(3)}</td>
        <td class="mono">#${r[1].final_rank}</td>
        <td class="mono">${r[2].mrr_second_half.toFixed(3)}</td>
        <td class="mono">${r[3]}/${r[4]}</td>
      </tr>`).join("");
    if (bm.gate6) {
      const sac = bm.gate6.styles_anon_coref;
      const cw = bm.gate6.clean_whodunit_8x12;
      naHtml += `
        <tr style="background:var(--oi-green-bg);">
          <td><strong>Styles (Anon.+Coref, 0 leaks)</strong></td>
          <td class="mono"><strong>${sac.softbus.mrr_second_half.toFixed(3)}</strong></td>
          <td class="mono">#${sac.softbus.final_rank}</td>
          <td class="mono">${sac.mention_freq.mrr_second_half.toFixed(3)}</td>
          <td class="mono">${sac.hard_sat_unsat_chapters}/13</td>
        </tr>
        <tr style="background:var(--oi-blue-bg);">
          <td><strong>CleanWhodunit-8×12 (0% mem.)</strong></td>
          <td class="mono"><strong>${cw.methods.softbus.mean_mrr_second_half.toFixed(3)}</strong></td>
          <td class="mono">avg ${cw.methods.softbus.mean_final_rank.toFixed(2)}</td>
          <td class="mono">${cw.methods.mention_freq.mean_mrr_second_half.toFixed(3)}</td>
          <td class="mono">${(100 * cw.mean_hard_sat_unsat_rate).toFixed(1)}%</td>
        </tr>`;
    }
    document.querySelector("#novelAuditTable tbody").innerHTML = naHtml;

    // Gate 6: 2-Bit & Prefix-KV
    if (bm.gate6) {
      const g6 = bm.gate6;
      document.getElementById("q2TotalBadge").textContent = `${g6.q2_manifest.count} files · ${g6.q2_manifest.total_q2_kb.toFixed(1)} KB (${g6.q2_manifest.total_compression_ratio}×)`;
      const qRows = [
        ["FP16 Baseline", "FP16"],
        ["Asymmetric 2-bit", "PTQ_Asym_2bit_g64"],
        ["SymMSE 2-bit", "PTQ_SymMSE_2bit_g64"],
        ["Lloyd-Max 2-bit", "PTQ_LloydMax_2bit_g64"],
        ["RHT+Lloyd-Max 2-bit", "PTQ_Hadamard_LloydMax_2bit_g64"],
        ["QAT-STE 2-bit", "QAT_STE_LloydMax_2bit_g64"],
        ["Ternary 1.58-bit", "Ternary_158_g64"],
        ["RHT+LM 2-bit (g=256)", "Hadamard_LM_2bit_g256"],
      ];
      document.querySelector("#q2SummaryTable tbody").innerHTML = qRows.map(([lbl, key]) => {
        const opR = g6.quant_2bit.op_hybrid[key];
        const mmR = g6.quant_2bit.mm_hybrid[key];
        const taR = g6.quant_2bit.ta_hybrid[key];
        return `<tr style="${key === "PTQ_Hadamard_LloydMax_2bit_g64" ? "background:var(--oi-blue-bg);font-weight:700;" : ""}">
          <td>${esc(lbl)}</td>
          <td class="mono">${opR.est_kb.toFixed(0)}</td>
          <td class="mono">${(100 * opR.mean).toFixed(1)}%</td>
          <td class="mono">${(100 * mmR.mean).toFixed(1)}%</td>
          <td class="mono">${(100 * taR.mean).toFixed(1)}%</td>
        </tr>`;
      }).join("");
      const kv = g6.prefix_kv;
      document.querySelector("#prefixKvTable tbody").innerHTML = [["OP", kv.op], ["MM", kv.mm], ["TA", kv.ta]].map(([nm, r]) => `
        <tr>
          <td class="mono"><strong>${nm}</strong></td>
          <td class="mono">${r.unshared_ms_per_story.toFixed(0)} ms</td>
          <td class="mono">${r.cached_ms_per_story.toFixed(0)} ms</td>
          <td class="mono"><strong>${r.speedup_x.toFixed(2)}×</strong></td>
          <td class="mono">${r.argmax_agree_pct.toFixed(1)}%</td>
        </tr>`).join("");
      const fsOp = g6.few_shot_curves.op["16"];
      const fsTa = g6.few_shot_curves.ta["16"];
      const vsTa = g6.variable_scale_ood.ta_variable_scale.P6_H6;
      const vsMm = g6.variable_scale_ood.mm_variable_suspect_p_lie06.S6;
      document.getElementById("g6BoundaryNote").textContent = LANG === "zh"
        ? `結構先驗邊界：16 筆少樣本 OP 2-bit ${(100 * fsOp.hybrid_q2.mean).toFixed(1)}% vs. 無圖 ${(100 * fsOp.nograph_softir.mean).toFixed(1)}%；TA 角色條件化 ${(100 * fsTa.rc_factor_graph.mean).toFixed(1)}% vs. ${(100 * fsTa.nograph_softir.mean).toFixed(1)}%；變動規模 OOD TA(P=6,H=6) ${(100 * vsTa.softbus_acc).toFixed(1)}% vs. 固定3頭上限 ${(100 * vsTa.fixed_arity_3_upper_bound).toFixed(1)}%、MM(S=6) ${(100 * vsMm.softbus_acc).toFixed(1)}% vs. 固定2頭上限 ${(100 * vsMm.fixed_2_head_ceiling).toFixed(1)}%。`
        : `Structural prior boundary: 16-shot OP 2-bit ${(100 * fsOp.hybrid_q2.mean).toFixed(1)}% vs. No-Graph ${(100 * fsOp.nograph_softir.mean).toFixed(1)}%; role-conditioned TA ${(100 * fsTa.rc_factor_graph.mean).toFixed(1)}% vs. ${(100 * fsTa.nograph_softir.mean).toFixed(1)}%; variable-scale OOD TA(P=6,H=6) ${(100 * vsTa.softbus_acc).toFixed(1)}% vs. fixed-3-head ${(100 * vsTa.fixed_arity_3_upper_bound).toFixed(1)}%, MM(S=6) ${(100 * vsMm.softbus_acc).toFixed(1)}% vs. fixed-2-head ${(100 * vsMm.fixed_2_head_ceiling).toFixed(1)}%.`;
    }

    // Gate 7: Auto-Compiled Soft-Factor Graphs (Auto-SoftBus) — Uniform CoT-512 & 5 IR Families
    if (bm.gate7 && bm.gate7.auto_graph) {
      const ag = bm.gate7.auto_graph;
      const ext = bm.gate7.auto_graph_external;
      const v63 = bm.gate7.ta234_and_bbh150;
      const b250 = bm.gate7.bbh250_official;
      const c512 = bm.gate7.cot512_al_folio;
      const rows = [];
      if (b250) {
        rows.push(
          ["Ext. BBH LD-5 n=250 / Qwen3-1.7B", b250.gate7f_ext_bbh_ld5_n250.qwen17b, "v63", b250.gate7f_ext_bbh_ld5_n250.qwen17b.cot_512],
          ["Ext. BBH LD-5 n=250 / Llama-3.2-3B", b250.gate7f_ext_bbh_ld5_n250.llama3b, "v63", b250.gate7f_ext_bbh_ld5_n250.llama3b.cot_512],
        );
      }
      if (v63) {
        rows.push(
          ["Held-Out MuSR TA n=234 / Qwen3-1.7B", v63.gate7d_full_musr_ta_n234.qwen17b, "v63", v63.gate7d_full_musr_ta_n234.qwen17b.cot_512],
          ["Held-Out MuSR TA n=234 / Llama-3.2-3B", v63.gate7d_full_musr_ta_n234.llama3b, "v63", v63.gate7d_full_musr_ta_n234.llama3b.cot_512],
        );
      }
      if (ext) {
        rows.push(
          ["Ext. FOLIO Val n=204 / Qwen3-1.7B", ext.gate7e_folio_val_n204.qwen17b, "folio", c512 ? c512.folio_val_204_cot_512.qwen17b : ext.gate7e_folio_val_n204.qwen17b.cot],
          ["Ext. FOLIO Val n=204 / Llama-3.2-3B*", ext.gate7e_folio_val_n204.llama3b, "folio", c512 ? c512.folio_val_204_cot_512.llama3b : ext.gate7e_folio_val_n204.llama3b.cot],
        );
      }
      rows.push(
        ["Held-Out MM n=60 / Qwen3-1.7B", ag.gate7b_musr_mm_auto_graph_n60.qwen17b, "std", null],
        ["Held-Out MM n=60 / Llama-3.2-3B", ag.gate7b_musr_mm_auto_graph_n60.llama3b, "std", null],
        ["AutoLogic-Noisy-60 / Qwen3-1.7B", ag.gate7c_autologic_60.qwen17b, "std", c512 ? c512.autologic_noisy_60_cot_512.qwen17b : ag.gate7c_autologic_60.qwen17b.cot],
        ["AutoLogic-Noisy-60 / Llama-3.2-3B", ag.gate7c_autologic_60.llama3b, "std", c512 ? c512.autologic_noisy_60_cot_512.llama3b : ag.gate7c_autologic_60.llama3b.cot],
      );
      document.querySelector("#g7AutoTable tbody").innerHTML = rows.map(([lbl, r, kind, cotObj]) => {
        const isFolio = kind === "folio";
        const pmc = isFolio
          ? r.auto_softbus.mcnemar_vs_auto_hardsat_unanimity.p_two_sided
          : r.auto_softbus.mcnemar_vs_auto_hardsat.p_two_sided;
        const pStr = pmc < 0.0001 ? "<10⁻⁴" : pmc.toFixed(4);
        const fmtAcc = (e) => `${(100 * e.correct / r.n).toFixed(1)}%`;
        const cotStr = cotObj ? fmtAcc(cotObj) : "—";
        const hardObj = isFolio ? r.auto_hardsat_unanimity : r.auto_hardsat;
        const cl = kind === "v63"
          ? r.mean_clauses.toFixed(1)
          : (isFolio ? r.mean_checks_per_item.toFixed(1) : r.mean_factors_per_item.toFixed(1));
        return `<tr>
          <td><strong>${esc(lbl)}</strong></td>
          <td class="mono">${(100 * r.strict_json_count / r.n).toFixed(0)}/${(100 * r.json_valid_count / r.n).toFixed(0)}%</td>
          <td class="mono">${cl}</td>
          <td class="mono">${fmtAcc(r.direct)}</td>
          <td class="mono">${cotStr}</td>
          <td class="mono">${fmtAcc(hardObj)} (${(100 * r.auto_hard_unsat_count / r.n).toFixed(0)}%U)</td>
          <td class="mono"><strong>${fmtAcc(r.auto_softbus)}</strong></td>
          <td class="mono">${pStr}</td>
        </tr>`;
      }).join("");
      document.getElementById("g7DiagNote").textContent = LANG === "zh"
        ? "全部基準統一採用 CoT-512（截斷率：BBH-250 0.0%/1.6%、TA 0.0%/0.0%、FOLIO 0.0%/8.8%、AL 0.0%/0.0%）；所有百分比皆由整數正確題數單次四捨五入（100×correct/n）。官方完整 BBH-250 上，3B 同時顯著勝過 Direct、Auto-HardSAT（p<10⁻⁴）與 CoT-512（p=0.0027）；1.7B 顯著勝過 Direct 與 HardSAT（p≤0.0008），並以 2.42× 速度打平 CoT-512。同切片對照（16..75）：3B TA 63.3% vs 75.0%、1.7B MM 50.0% vs 63.3%、3B MM 56.7% vs 53.3%。*FOLIO 3B 因 δ_AB=−2.32 出現 95.6% True 塌縮。"
        : "Uniform CoT-512 across all tasks (trunc. 1.7B/3B: BBH-250 0.0%/1.6%, TA 0.0%/0.0%, FOLIO 0.0%/8.8%, AL 0.0%/0.0%); all percentages are single-rounded from exact counts (100×correct/n). On official full BBH-250, 3B significantly beats Direct, HardSAT (p<10⁻⁴), and CoT-512 (p=0.0027); 1.7B beats Direct and HardSAT (p≤0.0008) while matching CoT-512 2.42× faster. Matched n=60 slices (16..75): 3B TA 63.3% vs 75.0%, 1.7B MM 50.0% vs 63.3%, 3B MM 56.7% vs 53.3%. *FOLIO 3B: 95.6% True collapse (δ_AB=−2.32 nats).";
    }

    // Manifest & Parity
    const carts = bm.cartridges.cartridges;
    document.getElementById("totalCartBadge").textContent = `${carts.length} files · ${bm.cartridges.total_size_mb} MB FP16`;
    document.querySelector("#manifestTable tbody").innerHTML = carts.map((c) => {
      const p = bm.parity[c.id] || {};
      return `<tr>
        <td class="mono" style="font-size:11.5px;">${esc(c.filename)}</td>
        <td>${esc(c.role)}</td>
        <td class="mono">${c.size_mb.toFixed(3)}</td>
        <td class="mono">${p.max_abs_diff ? p.max_abs_diff.toExponential(2) : "—"}</td>
        <td class="mono">${esc(p.argmax || "—")}</td>
        <td class="mono" style="font-size:11px;">${esc(c.sha256.slice(0, 12))}…</td>
      </tr>`;
    }).join("");

    // Honest limitations
    const lims = LANG === "zh" ? [
      ["卡匣增益範圍（M3）", "學得 ~1.0 MB 卡匣相對特徵對齊的 No-Graph+Soft-IR 對照組，優勢明確集中於時序 OP（+22.4 pp）；MM 為打平，TA 則由 ChoiceMLP+Soft-IR 領先。"],
      ["古典小說記憶污染與局部事實審計", "將 Styles 全部人名地名匿名化後，MRR₂ 由 0.929 崩跌至 0.159（#1→#7）。附錄 Table 10 進一步證實：扣除 Name-Only 先驗使原版降至 0.381（#3）、匿名版救回 0.714（#2）；改用嚴格局部事實 Prompt（零共指）可恢復至 0.691（#3），再加先驗扣除達 0.857（#2，9/13 章 #1）。"],
      ["MM 與 CoT-1024 打平", "在 MuSR Murder Mysteries 上，SoftBus-Cal（60.3%）與 CoT-1024（56.8%）並無統計顯著差異（p_cl=0.383），核心貢獻在速度與結構唯一性。"],
    ] : [
      ["Cartridge Gain Scope (M3)", "Against feature-matched No-Graph+Soft-IR controls, learned ~1.0 MB cartridges excel specifically on temporal OP (+22.4 pp), while remaining at parity on MM and behind ChoiceMLP+Soft-IR on TA."],
      ["Novel Memorization & Local-Fact Audit", "Entity-anonymizing Styles collapses culprit MRR₂ from 0.929 (#1) to 0.159 (#7). Appendix Table 10 further shows zero-story name-prior centering drops Original to 0.381 (#3) and lifts Anonymized to 0.714 (#2); strict literal-fact prompting (zero coref.) recovers 0.691 (#3), and 0.857 (#2, 9/13 ch. at #1) with name-prior centering."],
      ["MM Parity vs. CoT-1024", "On MuSR Murder Mysteries, SoftBus-Cal (60.3%) matches CoT-1024 (56.8%, p_cl=0.383) without claiming statistical dominance; the main win is exact uniqueness and sub-ms online solve."],
    ];
    document.getElementById("limitationsGrid").innerHTML = lims.map((x) => `
      <div class="callout" style="margin:0;"><strong>${esc(x[0])}</strong><div style="font-size:12px;margin-top:4px;">${esc(x[1])}</div></div>`).join("");
  }

  function renderBarChartSvg(svg, groups, labels, colors) {
    const W = 560, H = 300, ml = 46, mr = 18, mt = 32, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    const yAt = (v) => mt + ph * (1 - v / 100);
    let s = "";
    [0, 25, 50, 75, 100].forEach((v) => {
      const y = yAt(v);
      s += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>`;
      s += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#6B7280">${v}%</text>`;
    });
    const gw = pw / groups.length;
    const bw = Math.min(26, (gw - 18) / labels.length);
    groups.forEach((g, gi) => {
      const gx = ml + gi * gw + (gw - bw * labels.length) / 2;
      g.vals.forEach((v, vi) => {
        const x = gx + vi * bw;
        const y = yAt(v);
        s += `<rect x="${x}" y="${y}" width="${bw - 3}" height="${Math.max(1, mt + ph - y)}" rx="2" fill="${colors[vi]}"/>`;
        if (vi === 3) {
          s += `<text x="${x + (bw - 3) / 2}" y="${y - 4}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${colors[vi]}">${v.toFixed(0)}%</text>`;
        }
      });
      s += `<text x="${ml + gi * gw + gw / 2}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#374151">${esc(g.label)}</text>`;
    });
    labels.forEach((lbl, i) => {
      const lx = ml + i * 112;
      s += `<rect x="${lx}" y="10" width="12" height="10" rx="2" fill="${colors[i]}"/>`;
      s += `<text x="${lx + 16}" y="19" font-size="11" fill="#374151">${esc(lbl)}</text>`;
    });
    svg.innerHTML = s;
  }

  function renderDeceptionSvg(svg, curve) {
    const W = 560, H = 300, ml = 48, mr = 20, mt = 32, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xAt = (i) => ml + (i / Math.max(curve.length - 1, 1)) * pw;
    const yAt = (v) => mt + ph * (1 - (v - 60) / 42);
    let s = "";
    [60, 70, 80, 90, 100].forEach((v) => {
      const y = yAt(v);
      s += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>`;
      s += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#6B7280">${v}%</text>`;
    });
    const series = [
      { key: "softbus_with_rs_acc", label: "SoftBus (with r_s)", color: "#0072B2" },
      { key: "softbus_no_lie_acc", label: "No-Lie (r_s=1)", color: "#E69F00" },
      { key: "hard_sat_acc", label: "Hard-SAT", color: "#D55E00" },
    ];
    series.forEach((sr, si) => {
      const pts = curve.map((c, i) => `${xAt(i)},${yAt(100 * c[sr.key])}`).join(" ");
      s += `<polyline fill="none" stroke="${sr.color}" stroke-width="2.8" points="${pts}"/>`;
      curve.forEach((c, i) => {
        s += `<circle cx="${xAt(i)}" cy="${yAt(100 * c[sr.key])}" r="4" fill="${sr.color}"/>`;
      });
      const lx = ml + si * 155;
      s += `<line x1="${lx}" y1="15" x2="${lx + 18}" y2="15" stroke="${sr.color}" stroke-width="2.8"/>`;
      s += `<text x="${lx + 23}" y="19" font-size="11" fill="#374151">${esc(sr.label)}</text>`;
    });
    curve.forEach((c, i) => {
      s += `<text x="${xAt(i)}" y="${H - 14}" text-anchor="middle" font-size="11" fill="#374151">p=${c.p_lie.toFixed(1)}</text>`;
    });
    svg.innerHTML = s;
  }

  // -------------------------------------------------------------------------
  // Wire events & load bundle
  // -------------------------------------------------------------------------
  function wireEvents() {
    document.querySelectorAll(".lang-btn").forEach((b) => b.addEventListener("click", () => {
      LANG = b.dataset.lang;
      applyLang();
    }));
    document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((x) => { x.classList.remove("active"); x.setAttribute("aria-selected", "false"); });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      b.classList.add("active");
      b.setAttribute("aria-selected", "true");
      document.getElementById(b.dataset.tab).classList.add("active");
    }));

    // Tab 1
    document.querySelectorAll("[data-ep-src]").forEach((b) => b.addEventListener("click", () => {
      epSrc = b.dataset.epSrc;
      epIdx = 0;
      epCorrupted = {};
      document.querySelectorAll("[data-ep-src]").forEach((x) => x.classList.toggle("active", x.dataset.epSrc === epSrc));
      populateEpSelect();
      renderEpistemic();
    }));
    document.getElementById("epSelect").addEventListener("change", (e) => { epIdx = parseInt(e.target.value, 10); epCorrupted = {}; renderEpistemic(); });
    document.getElementById("epResetBtn").addEventListener("click", () => { epCorrupted = {}; renderEpistemic(); });
    ["epLamPhys", "epLamInit", "epLamMove", "epLamObs"].forEach((id) => document.getElementById(id).addEventListener("input", renderEpistemic));
    document.getElementById("epPresetCal").addEventListener("click", () => {
      document.getElementById("epLamPhys").value = "3.0";
      document.getElementById("epLamInit").value = "0.5";
      document.getElementById("epLamMove").value = "0.2";
      document.getElementById("epLamObs").value = "0.2";
      epBias = -0.5;
      renderEpistemic();
    });
    document.getElementById("epPresetDef").addEventListener("click", () => {
      document.getElementById("epLamPhys").value = "1.5";
      document.getElementById("epLamInit").value = "1.5";
      document.getElementById("epLamMove").value = "0.2";
      document.getElementById("epLamObs").value = "0.2";
      epBias = 0.0;
      renderEpistemic();
    });

    // Tab 2
    document.querySelectorAll("[data-wh-mode]").forEach((b) => b.addEventListener("click", () => {
      whMode = b.dataset.whMode;
      populateWhSelect();
      renderWhodunit();
    }));
    document.getElementById("whSelect").addEventListener("change", (e) => {
      if (whMode === "novel") {
        nvKey = e.target.value;
        document.getElementById("nvChSlider").value = String(BUNDLE.novels[nvKey].chapters.length);
      } else {
        mmIdx = parseInt(e.target.value, 10);
        mmFlipped = {};
      }
      renderWhodunit();
    });
    ["nvChSlider", "nvLieSlider", "nvGammaSlider", "nvPairSlider"].forEach((id) => document.getElementById(id).addEventListener("input", renderNovelHotSwap));
    ["mmLieG", "mmLieI", "mmDisc"].forEach((id) => document.getElementById(id).addEventListener("input", renderMmPanel));
    document.getElementById("mmResetBtn").addEventListener("click", () => { mmFlipped = {}; renderMmPanel(); });

    // Tab 3
    document.getElementById("taSelect").addEventListener("change", (e) => {
      taIdx = parseInt(e.target.value, 10);
      taSkillFlipped = {};
      taPairFlipped = {};
      renderTeam();
    });
    document.getElementById("taResetBtn").addEventListener("click", () => { taSkillFlipped = {}; taPairFlipped = {}; renderTeam(); });
    ["taLamSkill", "taLamSyn", "taBoost"].forEach((id) => document.getElementById(id).addEventListener("input", renderTeam));
  }

  async function init() {
    wireEvents();
    applyLang();
    try {
      const resp = await fetch("data/demo_bundle.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      BUNDLE = await resp.json();
      document.getElementById("loadingBanner").style.display = "none";
      populateEpSelect();
      populateWhSelect();
      populateTaSelect();
      renderEpistemic();
      renderWhodunit();
      renderTeam();
      renderBenchmarks();
    } catch (err) {
      document.getElementById("loadingBanner").textContent = `Failed to load demo_bundle.json: ${err}`;
    }
  }

  init();
})();
