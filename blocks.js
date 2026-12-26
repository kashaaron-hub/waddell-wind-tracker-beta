/* Shared block renderers. ONE copy of each card's markup AND its render logic.
 *
 * Why (2026-12-21): `index.html` and `next.html` each re-implemented the cards, so four of the
 * five features shipped 2026-12-17..12-20 -- the nowcast panel, the track-record line and the
 * undecided-day watch block -- reached `index.html` only. That was drift, not a decision: there
 * was nowhere shared to put them. Adding views multiplies the problem; a shared renderer removes
 * it, and makes the view count cheap to change afterwards.
 *
 * Contract:
 *   WB.mount(root)       replaces every <div data-block="name"> under `root` with that card.
 *   WB.paint(s, ctx)     renders every card that is actually mounted. Missing ones are skipped,
 *                        so a view opts in simply by placing (or not placing) the placeholder.
 *   ctx = { m, models, sel, mode }   the page's selected model and mode.
 *
 * The markup and logic below are lifted VERBATIM from index.html, so that page must look
 * identical afterwards. That is the point: this change is a refactor, not a redesign, and it is
 * checked by screenshotting both views before and after.
 *
 * Numbers are never composed here. Every figure in the watch block comes from
 * waddell/watch_item.json via the backend, and the track record from accuracy.json -- the page
 * prints sentences it is handed. See model-scoreboard.md, "generated figures, never typed ones".
 */
const WB = (() => {
  const $ = id => document.getElementById(id);
  const KT2MPH = 1.15078;
  const f = (v, d = 1) => v == null ? "\u2014" : Number(v).toFixed(d);
  const mph = kt => kt == null ? null : kt * KT2MPH;
  /* Riders read mph; the backend stays in knots. Until 2026-12-21 only the classic page converted,
   * so when the new layout became the default it showed knots beside a "14 mph" target. */
  const m0 = v => Math.round(Number(v) * KT2MPH);
  function toMph(t) {
    if (!t || !/\d\+?\s*(kts?|knots)\b/.test(t)) return t;
    return t
      .replace(/(\d+(?:\.\d+)?)\s*kts?\s*\((\d+(?:\.\d+)?)\s*mph\)/g, (_, a, b) => `${Math.round(b)} mph`)
      .replace(/(\d+(?:\.\d+)?)\s*kts?\s*\((≥|≤|>=|<=)\s*(\d+(?:\.\d+)?)\)/g, (_, a, op, b) => `${m0(a)} mph (${op}${m0(b)})`)
      .replace(/(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*kts?\b/g, (_, a, b) => `${m0(a)}–${m0(b)} mph`)
      .replace(/(\d+(?:\.\d+)?)(\+?)\s*(?:kts?|knots)\b/g, (_, a, plus) => `${m0(a)}${plus} mph`);
  }
  function mphify(root) {
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) { const t = toMph(n.nodeValue); if (t !== n.nodeValue) n.nodeValue = t; }
    root.querySelectorAll("[title]").forEach(el => { el.title = toMph(el.title); });
  }
  const setNum = (el, val, unit) => {
    el.textContent = val;
    const s = document.createElement("span"); s.textContent = unit; el.append(s);
  };
  const ok = (el, good, text, bad) => {
    el.textContent = text; el.className = "ok " + (good ? "y" : bad ? "bad" : "n");
  };
  const li = t => { const e = document.createElement("li"); e.textContent = t; return e; };
  const PTS = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"];
  const pt = d => d == null ? "\u2014" : PTS[Math.round(d / 22.5) % 16];

  const CARDS = {
    nowcast: `<article class="card wide nowcard" id="nowCard" hidden><h3>Now at the Bluff <span id="nowZone" class="ok"></span></h3>
      <div class="nowrow"><div class="num big" id="nowVal"></div><div><div id="nowRange"></div><div id="nowKite" class="kite"></div></div></div>
      <div class="note" id="nowNote"></div></article>`,
    notes: `<article class="card wide notes" id="notesCard" hidden><h3>Forecaster's notes <span id="notesBy" class="ok n"></span></h3>
      <p><b id="notesHead"></b></p><p id="notesSum"></p><p class="note" id="notesCond"></p>
      <details id="notesHowBox"><summary>How this forecast works</summary><ul id="notesHow"></ul></details>
      <h4>What to watch</h4><ul id="notesWatch"></ul>
      <div class="rev" id="notesRevBox" hidden><h4 style="margin-top:0">Review: last forecast vs what happened</h4><p id="notesRev"></p></div>
    </article>`,
    tomorrow: `<article class="card wide tm" id="tmCard" hidden><h3><span id="tmTitle">Tomorrow</span> <span id="tmOk" class="ok"></span></h3>
      <div class="num" id="tmVal"></div><div class="note" id="tmNote"></div>
      <p><a id="tmNotify" class="notify" href="#" target="_blank" rel="noopener">\u{1F514} Notify me in the morning if it's a go</a></p>
      <div class="note" id="tmNotifyNote"></div></article>`,
    surftide: `<article class="card" id="surfCard" hidden><h3>Surf &amp; tide <span id="tideOk" class="ok"></span></h3>
      <div class="st2">
        <div class="stat"><div class="lbl">SURF</div><div class="big2" id="surfVal">\u2014</div><div class="sub" id="surfSize"></div></div>
        <div class="stat"><div class="lbl">TIDE</div><div class="big2" id="tideVal">\u2014</div><div class="sub" id="tideLvl"></div></div>
      </div>
      <div class="note" id="tideNote"></div><div class="note" id="surfNote"></div>
      <div id="swellRows" class="note"></div><div class="note" id="surfCall"></div></article>`,
    fog: `<article class="card" id="fogCard" hidden><h3>Marine layer \u00b7 satellite <span id="fogOk" class="ok"></span></h3>
      <div id="fogRows"></div><div class="note" id="fogNote"></div></article>`,
    estimate: `<article class="card" id="estCard"><h3>Estimated Bluff wind <span id="estOk" class="ok"></span></h3>
      <div class="num" id="estVal"></div><div class="bar"><i id="estBar"></i><b id="estMark"></b></div>
      <div class="note" id="estNote"></div></article>`,
    forecast: `<article class="card wide" id="fcCard"><h3><span id="fTitle">Today's model forecast</span> <span id="fOk" class="ok"></span></h3>
      <div class="num" id="fVal"></div>
      <div class="chart" id="fChart"></div><div class="hrs" id="fHrs"></div>
      <div class="note" id="fNote"></div></article>`,
    forecastNext: `<article class="card wide" id="tfcCard"><h3><span id="tfTitle">Tomorrow's hourly forecast</span> <span id="tfOk" class="ok"></span></h3>
      <div class="num" id="tfVal"></div>
      <div class="chart" id="tfChart"></div><div class="hrs" id="tfHrs"></div>
      <div class="note" id="tfNote"></div></article>`,
  };

  /* ONE chart renderer, drawn by both tabs (2026-12-21). `p` is the id prefix: "f" for today,
   * "tf" for tomorrow. Today and Tomorrow differ in the forecast they are handed and the title
   * above it -- nothing else -- so a second copy of this would be the drift blocks.js exists to
   * prevent. Lifted verbatim from the view's own renderer. */
  function drawChart(s, fc, p, title) {
    $(p + "cCard").hidden = !(fc && (fc.hours || []).length);
    if (!(fc && (fc.hours || []).length)) return;
    $(p + "Title").textContent = title;
    const w = fc.window, h12 = h => (h % 12 || 12) + (h < 12 ? "a" : "p");
    const thr = (s.buoy && s.buoy.threshold_kt) || 14.5;
    $(p + "Val").textContent = w ? `${h12(w.start_hour)}\u2013${h12(w.end_hour)}` : "No window";
    ok($(p + "Ok"), !!w, w ? "Rideable hours" : "Below " + f(thr) + " kt");
    const top = Math.max(25, ...fc.hours.map(h => h.wind_kt || 0)) * 1.15;
    $(p + "Chart").replaceChildren(...fc.hours.map(h => {
      const c = document.createElement("div"); c.className = "col";
      const v = document.createElement("span"); v.className = "v";
      v.textContent = h.wind_kt == null ? "" : m0(h.wind_kt);
      const bb = document.createElement("div"); bb.className = "b" + (h.rideable ? " r" : "");
      bb.style.height = ((h.wind_kt || 0) / top * 82) + "%";
      bb.title = `${h12(h.hour)}: ${f(h.wind_kt)} kt (gust ${f(h.gust_kt)}) ${pt(h.direction_deg)}`;
      c.append(v, bb); return c;
    }));
    const t = document.createElement("div"); t.className = "thr";
    t.style.bottom = (thr / top * 82) + "%"; $(p + "Chart").append(t);
    $(p + "Hrs").replaceChildren(...fc.hours.map(h => {
      const d = document.createElement("span"); d.textContent = h12(h.hour); return d;
    }));
    $(p + "Note").textContent = `Beach wind (mph), green = rideable direction and speed \u00b7 model ${fc.model}.`;
  }

  /* Which evening model is leading. WWF-NDF-2 (trained, 2026-12-22) takes the evening in season;
   * NDF-1 keeps its own card and leads in winter, where NDF-2 has no training. The backend says
   * which through `ndf_engine`, so the page never has to know the seasonal rule -- and nothing here
   * may hard-code one id, which is what made the Tomorrow card show NDF-1's number after NDF-2 took
   * over. isEve() is the matching test for "this is an evening next-day model, not a day call". */
  function isEve(id) { return /^WWF-NDF-/.test(id || ""); }

  function eveModel(s, models) {
    const ms = models || (s && s.models) || {};
    const lead = (s && s.ndf_engine === "ndf2" && ms["WWF-NDF-2"]) ? "WWF-NDF-2" : "WWF-NDF-1";
    return ms[lead] || ms["WWF-NDF-1"] || ms["WWF-NDF-2"] || null;
  }

  /* Tomorrow's forecast, whichever payload key is carrying it. `forecast` is the DISPLAY day --
   * today until sunset, tomorrow after -- and `forecast_next` holds tomorrow only while the two
   * differ. The leading evening model's forecast_date is the authority on which day tomorrow is,
   * because both NDF models always target tomorrow (2026-12-21). */
  function nextForecast(s, models) {
    const nd = eveModel(s, models);
    const want = nd && nd.forecast_date;
    if (!want) return null;
    return [s.forecast, s.forecast_next].find(fc => fc && fc.date === want) || null;
  }

  const R = {
    nowcast(s) {
      const nw = s.now;          // payload key is `now` (engine.py), the BLOCK is called nowcast
      $("nowCard").hidden = !nw;
      if (!nw) return;
      $("nowCard").className = "card wide nowcard " + (nw.status === "orange" ? "mid" : nw.status);
      $("nowVal").textContent = nw.headline;
      const tag = nw.too_close ? "too close to tell"
        : nw.status === "unknown" ? "offline" : `${nw.rideable_pct}% rideable`;
      ok($("nowZone"), nw.status === "green" && !nw.too_close, tag, nw.status === "red");
      // whole mph: the estimate's typical error is about 2 mph, so a decimal would be false precision
      const est = nw.est_mph == null ? "" : `Estimate ~${Math.round(nw.est_mph)} mph`;
      const zp = nw.zone_probs ? `Light ${nw.zone_probs.light}% \u00b7 Normal ${nw.zone_probs.normal}% \u00b7 Nuking ${nw.zone_probs.nuking}%` : "";
      $("nowRange").textContent = [est, zp].filter(Boolean).join(" \u00b7 ");
      $("nowKite").textContent = nw.too_close ? "" : (nw.kite_text || "");
      $("nowNote").textContent = [nw.band_note, nw.basis, nw.accuracy,
        nw.too_close ? null : "Kite guide assumes an 80 kg rider on a surfboard.", nw.caveat].filter(Boolean).join(" ");
    },

    notes(s, ctx) {
      // notes are written for the auto mode
      const n = (ctx.mode !== "auto" && ctx.mode !== s.mode) ? null : s.notes;
      $("notesCard").hidden = !n;
      if (!n) return;
      $("notesBy").textContent = n.author === "template" ? "auto-written" : "written by " + n.author;
      $("notesHead").textContent = n.headline || "";
      $("notesSum").textContent = n.summary || "";
      $("notesCond").textContent = n.conditions || "";
      $("notesHow").replaceChildren(...(n.how || []).map(li));
      $("notesHowBox").hidden = !(n.how || []).length;
      $("notesWatch").replaceChildren(...(n.watch || []).map(li));
      const rv = n.review || (s.review && s.review.text);
      $("notesRevBox").hidden = !rv; $("notesRev").textContent = rv || "";
    },

    tomorrow(s, ctx) {
      const nd = eveModel(s, ctx.models);
      $("tmCard").hidden = !(nd && (s.show_tomorrow || isEve(ctx.sel)));
      if (!nd) return;
      $("tmCard").className = "card wide tm " + nd.status;
      const fd = nd.forecast_date
        ? new Date(nd.forecast_date + "T12:00:00").toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" })
        : "";
      $("tmTitle").textContent = "Tomorrow \u00b7 " + fd;
      $("tmVal").textContent = nd.chance_pct != null ? nd.chance_pct + "% chance" : nd.headline.replace(/^Tomorrow: /, "");
      ok($("tmOk"), nd.status === "green", nd.name);
      $("tmNote").textContent = (nd.windows && nd.windows.length
        ? "By window: " + nd.windows.map(w => `${w.label} ${w.zone_label}${w.zone !== "none" ? " ~" + w.avg_mph + " mph" + (w.kite ? " \u00b7 " + w.kite.text : "") : ""}`).join(" \u00b7 ") + ". "
        : "") + nd.summary + (nd.timing ? " " + nd.timing : "") + (nd.if_condition ? " " + nd.if_condition : "") + (nd.untested ? " (" + nd.untested + ")" : "");
      const ch = s.alert_channel_url;
      $("tmNotify").hidden = !ch; if (ch) $("tmNotify").href = ch;
      $("tmNotifyNote").textContent = ch
        ? "Opens the Waddell alerts channel in Telegram. Join it to get the morning green light."
        : "Morning alerts: coming soon in the beta.";
    },

    surftide(s) {
      const tn = s.tide_now, sw = s.swell || [], se = s.surf_est;
      $("surfVal").innerHTML = se ? `${se.low_ft}\u2013${se.high_ft}<small>ft</small>` : "\u2014";
      $("surfSize").textContent = se ? se.size : "";
      $("surfNote").textContent = se ? se.note : "";
      $("surfCard").hidden = !(tn || sw.length);
      if (tn) {
        $("tideVal").innerHTML = `${tn.height_ft}<small>ft</small> ${tn.rising ? "\u25b2" : "\u25bc"}`;
        $("tideLvl").textContent = `${tn.level}, ${tn.rising ? "rising" : "falling"}`;
        ok($("tideOk"), tn.favorable, tn.favorable ? "good tide" : "poor tide");
        $("tideNote").textContent = `${tn.note} Next ${tn.next.type} ${tn.next.height_ft} ft at ${tn.next.time}.`;
      } else {
        $("tideVal").textContent = "\u2014"; $("tideLvl").textContent = ""; $("tideNote").textContent = "";
      }
      $("swellRows").replaceChildren(...sw.map(b => {
        const d = document.createElement("div");
        const tr = b.trend_3h_ft == null ? ""
          : (b.trend_3h_ft > 0.5 ? ` \u2191 ${b.trend_3h_ft} ft/3h` : b.trend_3h_ft < -0.5 ? ` \u2193 ${-b.trend_3h_ft} ft/3h` : " steady");
        const lead = b.id !== "46012" && b.lead_h != null ? ` \u00b7 reaches Waddell in ~${b.lead_h} h` : "";
        d.textContent = `${b.name} (${b.id}): ${b.height_ft} ft @ ${b.period_s ?? "\u2014"} s from ${b.direction_deg ?? "\u2014"}\u00b0${tr}${lead}`;
        return d;
      }));
      $("surfCall").textContent = s.surf_call || "";
    },

    fog(s) {
      const fg = s.fog;
      $("fogCard").hidden = !(fg && fg.state && fg.state !== "unknown");
      if (!(fg && fg.state)) return;
      const good = fg.state === "clearing";
      ok($("fogOk"), good,
        { clearing: "Clearing", clear: "Clear", eddy_fog: "Eddy fog", fogged_in: "Fogged in" }[fg.state] || fg.state,
        fg.state === "eddy_fog");
      const rows = [["A\u00f1o Nuevo \u2192 Waddell coast", fg.coast], ["Offshore fog bank", fg.offshore], ["N. Monterey Bay", fg.mbay]];
      $("fogRows").replaceChildren(...rows.map(([label, v]) => {
        const d = document.createElement("div"); d.className = "row";
        const a = document.createElement("span"); a.textContent = label;
        const b = document.createElement("span"); b.textContent = v == null ? "\u2014" : Math.round(v * 100) + "% cloud";
        d.append(a, b); return d;
      }));
      $("fogNote").textContent = fg.text + (fg.cleared_at ? ` Cleared at ${fg.cleared_at}.` : "") + ` (GOES-West, ${fg.as_of})`;
    },

    forecast(s) { drawChart(s, s.forecast, "f", "Today's model forecast"); },

    forecastNext(s, ctx) {
      drawChart(s, nextForecast(s, ctx.models), "tf", "Tomorrow's hourly forecast");
    },

    estimate(s) {
      const est = s.bluff_estimate;
      $("estCard").hidden = !est;
      if (!est) return;
      const goKt = 14.5, top = 30;
      setNum($("estVal"), "\u2248 " + f(est.mph ?? mph(est.kt), 0), "mph");
      ok($("estOk"), est.kt >= goKt, est.kt >= goKt ? "Go" : "Below");
      $("estBar").style.width = Math.min(100, est.kt / top * 100) + "%";
      $("estBar").style.background = est.kt >= goKt ? "var(--go)" : "var(--mid)";
      $("estMark").style.left = (goKt / top * 100) + "%";
      $("estNote").textContent = "\u00b1 ~3 mph \u00b7 from buoys + Half Moon Bay (calibrated on 2026 iKitesurf Bluff data)";
    },
  };

  /* Appended into whatever element a view uses for the checklist, so both views get them.
   * Undecided days: one instruction rather than a shrug (user, 2026-12-20). Every figure comes
   * from waddell/watch_item.json -- the backend sends the sentence, the page never composes a
   * number. Shown only when the call is actually undecided.
   *
   * The target is a TARGET, never a live reading: the Bluff has no free live feed and the app's
   * estimate is ~4 mph out, so the two are never shown side by side (user, 2026-12-20). There is
   * deliberately no red counterpart -- a low cut fitted to mark these days off delivered sessions
   * anyway, so watch.target() refuses to emit one.
   */
  function watch(m, target) {
    if (!target || !(m.watch || m.watch_odds)) return;
    const w = document.createElement("div"); w.className = "note watch";
    if (m.watch_odds) {
      const o = document.createElement("b"); o.textContent = m.watch_odds;
      w.append(o, document.createElement("br"));
    }
    if (m.watch) w.append(document.createTextNode(m.watch));
    if (m.watch_target) {
      const t = m.watch_target;
      const chip = document.createElement("div"); chip.className = "wtarget";
      const n = document.createElement("b"); n.textContent = t.mph + " mph";
      const c = document.createElement("span"); c.textContent = " \u2014 " + t.note;
      chip.append(n, c);
      w.append(chip);
    }
    if (m.watch_below) w.append(document.createTextNode(m.watch_below));
    if (m.watch_detail) {
      const d = document.createElement("span"); d.className = "d"; d.textContent = m.watch_detail;
      w.append(document.createElement("br"), d);
    }
    target.append(w);
  }

  /* m.accuracy is generated from the leave-one-season-out backtest for the day type in front of
   * the rider (training/accuracy_figures.py). The older backtest_2026_may_aug / calibration
   * strings are hand-written 2026-only constants and are labelled as such, so they are never
   * mistaken for the generated figure. */
  function trackRecord(m, target) {
    if (!target) return;
    if (m.accuracy) {
      const n = document.createElement("div"); n.className = "note acc";
      n.textContent = "Track record \u2014 " + m.accuracy;
      target.append(n);
    }
    if (m.backtest_2026_may_aug || m.calibration) {
      const n = document.createElement("div"); n.className = "note";
      n.textContent = "2026 test (May\u2013Aug), tuned on that season: " + (m.backtest_2026_may_aug || m.calibration);
      target.append(n);
    }
  }

  // the id each card can be found by once mounted
  const CARD_PROBE = {
    nowcast: "nowCard", notes: "notesCard", tomorrow: "tmCard",
    surftide: "surfCard", fog: "fogCard", estimate: "estCard",
    forecast: "fcCard", forecastNext: "tfcCard",
  };

  function mount(root) {
    (root || document).querySelectorAll("[data-block]").forEach(ph => {
      const name = ph.getAttribute("data-block");
      if (!CARDS[name]) { console.warn("WB: no such block", name); return; }
      ph.outerHTML = CARDS[name];
    });
  }

  function paint(s, ctx) {
    ctx = ctx || {};
    for (const [name, fn] of Object.entries(R)) {
      // a view opts in by placing the placeholder; skip anything it did not mount
      if (!document.querySelector(`#${CARD_PROBE[name]}`)) continue;
      try { fn(s, ctx); } catch (e) { console.error("WB block failed:", name, e); }
    }
  }

  return { mphify, mount, paint, watch, trackRecord, nextForecast, eveModel, isEve, CARDS, CARD_PROBE, helpers: { $, f, mph, setNum, ok, KT2MPH } };
})();
